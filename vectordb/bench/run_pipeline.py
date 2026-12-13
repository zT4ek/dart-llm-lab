"""모델만 바꿔가며 단계 A sweep을 반복 실행하는 진입점.

설계 결정
- LLM마다 별도 subprocess로 sweep.py를 실행한다. 같은 프로세스에서
  여러 LLM을 순차 로드하면 transformers/accelerate가 텐서를 충분히
  해제하지 못해 GPU 메모리가 누적되는 일이 자주 있다(bench/README.md §11).
  프로세스를 분리하면 OS가 GPU 메모리를 100% 회수해 준다.
- `--parallel N` 모드에서는 N개의 sweep을 동시에 띄우고 각각 다른 GPU에
  pin한다 (CUDA_VISIBLE_DEVICES). 추출 캐시·FAISS 인덱스 race를 막기 위해
  병렬 fan-out 직전에 `sweep.py --warmup-only` 로 공유 캐시를 한 번에 빌드한다.
- 모델은 사전에 huggingface_hub.snapshot_download로 한 번만 받아 두고
  실제 로드는 sweep.py가 from_pretrained로 캐시에서 읽도록 한다.
- LLM별 결과 CSV는 stage_a__<slug>.csv 로 분리 저장한다.

사용 예
    # 단일 LLM (직렬, 기존 동작)
    python bench/run_pipeline.py --llm Qwen/Qwen3-8B

    # 4개 LLM × 2 GPU 병렬 (2 wave)
    python bench/run_pipeline.py \\
        --llm google/gemma-4-31B-it \\
        --llm Qwen/Qwen3.5-27B \\
        --llm openai/gpt-oss-20b \\
        --llm LGAI-EXAONE/EXAONE-4.5-33B \\
        --parallel 2
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

_BENCH_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _BENCH_DIR.parent
_SWEEP_PATH = _BENCH_DIR / "sweep.py"


def _utf8_env() -> dict:
    """JVM/Python에 UTF-8 강제. 한글 PDF 파일명이 ASCII로 깨지는 문제 방지.

    원인: 컨테이너에 ko_KR.utf8 로케일 정의가 없어 LANG=ko_KR.utf8 이지만 실제로는
    POSIX/ASCII로 fallback. opendataloader-pdf가 호출하는 java가 file.encoding을
    플랫폼 기본값으로 설정하면 한글 파일명을 ?로 치환하고 jar가 'file not found'.
    """
    env = os.environ.copy()
    env["LANG"] = "C.UTF-8"
    env["LC_ALL"] = "C.UTF-8"
    env["PYTHONIOENCODING"] = "UTF-8"
    env_lib = str(Path(sys.executable).resolve().parent.parent / "lib")
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = (
        env_lib if not existing_ld else f"{env_lib}:{existing_ld}"
    )
    existing_jto = env.get("JAVA_TOOL_OPTIONS", "")
    jto = "-Dfile.encoding=UTF-8 -Dsun.jnu.encoding=UTF-8 -Dstdout.encoding=UTF-8"
    env["JAVA_TOOL_OPTIONS"] = (existing_jto + " " + jto).strip()
    return env


def _detect_gpus() -> list[str]:
    """사용 가능한 GPU 인덱스를 nvidia-smi로 수집. 실패 시 빈 리스트."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:  # noqa: BLE001
        return []


def _slug(model_id: str) -> str:
    """Qwen/Qwen3-8B -> Qwen__Qwen3-8B (파일명 안전 슬러그)."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)
    return s.strip("_") or "model"


def _ensure_downloaded(repo_id: str) -> None:
    from huggingface_hub import snapshot_download

    print(f"[다운로드] {repo_id} ...")
    p = snapshot_download(repo_id=repo_id)
    print(f"[다운로드] {repo_id} -> {p}")


def _build_sweep_cmd(
    *,
    llm_id: str,
    embedding_id: str,
    reranker_id: str,
    pdf_folder: str,
    dataset_path: str,
    output_csv: str,
    chunk_size: int,
    chunk_overlap: int,
    k: int,
    strategies: list[str] | None,
    hybrid: bool,
    use_dataset_company: bool = False,
    use_dataset_qtype: bool = False,
    use_year_filter: bool = False,
    retrieval_mode: str = "hybrid_hierarchical",
    trace_dir: str | None = None,
) -> list[str]:
    cmd = [
        sys.executable, str(_SWEEP_PATH),
        "--pdf-folder", pdf_folder,
        "--dataset-path", dataset_path,
        "--output-csv", output_csv,
        "--chunk-size", str(chunk_size),
        "--chunk-overlap", str(chunk_overlap),
        "--k", str(k),
        "--llm", llm_id,
        "--embedding", embedding_id,
        "--reranker", reranker_id,
        "--retrieval-mode", retrieval_mode,
    ]
    if strategies:
        cmd.append("--strategies")
        cmd.extend(strategies)
    if hybrid:
        cmd.append("--hybrid")
    if use_dataset_company:
        cmd.append("--use-dataset-company")
    if use_dataset_qtype:
        cmd.append("--use-dataset-qtype")
    if use_year_filter:
        cmd.append("--use-year-filter")
    if trace_dir:
        cmd.extend(["--trace-dir", trace_dir])
    return cmd


def _run_warmup(
    *,
    embedding_id: str,
    pdf_folder: str,
    chunk_size: int,
    chunk_overlap: int,
    strategies: list[str] | None,
    hybrid: bool,
) -> int:
    cmd = [
        sys.executable, str(_SWEEP_PATH),
        "--warmup-only",
        "--pdf-folder", pdf_folder,
        "--chunk-size", str(chunk_size),
        "--chunk-overlap", str(chunk_overlap),
        "--embedding", embedding_id,
    ]
    if strategies:
        cmd.append("--strategies")
        cmd.extend(strategies)
    if hybrid:
        cmd.append("--hybrid")
    print("\n" + "=" * 70)
    print("[warmup] 추출 + 전략별 FAISS 인덱스 사전 빌드")
    print("[command]", " ".join(cmd))
    print("=" * 70)
    return subprocess.call(cmd, cwd=str(_PROJECT_ROOT), env=_utf8_env())


def _trace_dir_for(base: str | None, llm_id: str) -> str | None:
    """LLM 별로 trace_dir 분기 — 다중 LLM 시 파일 충돌 방지."""
    if not base:
        return None
    return str(Path(base) / _slug(llm_id))


def _run_sequential(
    llms: list[str],
    *,
    output_dir: Path,
    args,
) -> list[tuple[str, int]]:
    """LLM 목록을 직렬로 실행."""
    failures: list[tuple[str, int]] = []
    for llm_id in llms:
        out_csv = output_dir / f"stage_a__{_slug(llm_id)}.csv"
        cmd = _build_sweep_cmd(
            llm_id=llm_id,
            embedding_id=args.embedding,
            reranker_id=args.reranker,
            pdf_folder=args.pdf_folder,
            dataset_path=args.dataset_path,
            output_csv=str(out_csv),
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            k=args.k,
            strategies=args.strategies,
            hybrid=args.hybrid,
            use_dataset_company=args.use_dataset_company,
            use_dataset_qtype=args.use_dataset_qtype,
            use_year_filter=args.use_year_filter,
            retrieval_mode=args.retrieval_mode,
            trace_dir=_trace_dir_for(args.trace_dir, llm_id),
        )
        print("\n" + "=" * 70)
        print(f"[sweep 실행] LLM={llm_id}")
        print("[command]", " ".join(cmd))
        print("=" * 70)
        rc = subprocess.call(cmd, cwd=str(_PROJECT_ROOT), env=_utf8_env())
        if rc != 0:
            print(f"[실패] {llm_id} → exit={rc}")
            failures.append((llm_id, rc))
    return failures


def _run_parallel(
    llms: list[str],
    *,
    output_dir: Path,
    gpus: list[str],
    args,
) -> list[tuple[str, int]]:
    """병렬 실행 — GPU 풀에서 1장씩 빼서 sweep을 띄우고, 끝나면 GPU 반납.

    LLM별 stdout/stderr는 results dir 의 .log 파일로 분리 저장한다 — 동시
    출력이 섞여서 디버깅 불가능해지는 걸 방지.
    """
    print(f"\n[병렬] {len(llms)}개 LLM × {len(gpus)}장 GPU 동시 실행")
    failures: list[tuple[str, int]] = []
    pending = list(llms)
    free_gpus = list(gpus)
    active: list[dict] = []  # {popen, gpu, llm_id, log}

    while pending or active:
        # 새 worker 띄우기
        while pending and free_gpus:
            llm_id = pending.pop(0)
            gpu = free_gpus.pop(0)
            slug = _slug(llm_id)
            out_csv = output_dir / f"stage_a__{slug}.csv"
            log_path = output_dir / f"stage_a__{slug}.log"

            cmd = _build_sweep_cmd(
                llm_id=llm_id,
                embedding_id=args.embedding,
                reranker_id=args.reranker,
                pdf_folder=args.pdf_folder,
                dataset_path=args.dataset_path,
                output_csv=str(out_csv),
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
                k=args.k,
                strategies=args.strategies,
                hybrid=args.hybrid,
                use_dataset_company=args.use_dataset_company,
                use_dataset_qtype=args.use_dataset_qtype,
                use_year_filter=args.use_year_filter,
                retrieval_mode=args.retrieval_mode,
                trace_dir=_trace_dir_for(args.trace_dir, llm_id),
            )
            env = _utf8_env()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            print(f"[병렬-시작] gpu={gpu} llm={llm_id} log={log_path}")
            log_f = open(log_path, "w", encoding="utf-8")
            log_f.write(f"# command: {' '.join(cmd)}\n# CUDA_VISIBLE_DEVICES={gpu}\n\n")
            log_f.flush()
            popen = subprocess.Popen(
                cmd,
                cwd=str(_PROJECT_ROOT),
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
            active.append({"popen": popen, "gpu": gpu, "llm_id": llm_id, "log": log_f})

        # 끝난 worker 회수
        time.sleep(2)
        still_active: list[dict] = []
        for w in active:
            rc = w["popen"].poll()
            if rc is None:
                still_active.append(w)
                continue
            w["log"].close()
            free_gpus.append(w["gpu"])
            if rc != 0:
                print(f"[병렬-실패] gpu={w['gpu']} llm={w['llm_id']} exit={rc}")
                failures.append((w["llm_id"], rc))
            else:
                print(f"[병렬-완료] gpu={w['gpu']} llm={w['llm_id']}")
        active = still_active

    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="LLM 스왑형 단계 A 파이프라인")
    parser.add_argument(
        "--llm",
        action="append",
        default=None,
        help="평가할 LLM repo id. 여러 번 지정 가능. 미지정 시 Qwen/Qwen3-8B 1개.",
    )
    parser.add_argument("--embedding", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--pdf-folder", default="./pdf")
    parser.add_argument("--dataset-path", default="bench/dataset.jsonl")
    parser.add_argument(
        "--output-dir",
        default="bench/results",
        help="LLM별 stage_a__<slug>.{csv,log} 가 저장될 디렉토리.",
    )
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--strategies",
        nargs="*",
        default=None,
        help="청킹 전략 목록. 미지정 시 5종 모두.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="HF snapshot_download 단계 건너뜀 (이미 받아 둔 경우).",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="opendataloader-pdf docling-fast 하이브리드 모드 (localhost:5002 서버 필요).",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="동시 실행할 sweep 수. >1이면 자동으로 warmup 후 GPU별로 fan-out.",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="사용할 GPU 인덱스 콤마 목록 (예: '0,1'). 미지정 시 nvidia-smi 결과 전체.",
    )
    parser.add_argument(
        "--skip-warmup",
        action="store_true",
        help="병렬 모드에서도 warmup을 건너뜀 (이미 추출/FAISS 캐시가 있는 경우).",
    )
    parser.add_argument(
        "--use-dataset-company",
        action="store_true",
        help="dataset entry의 'company'를 retrieval 필터로 강제 주입 "
             "(query_rewrite의 LLM 회사 추출 우회). Stage A 청킹 비교 용도.",
    )
    parser.add_argument(
        "--use-dataset-qtype",
        action="store_true",
        help="dataset entry의 'qtype'(numeric/compare/descriptive)을 retrieval/"
             "rerank 파라미터 결정에 사용 (query_rewrite 정규식 우회).",
    )
    parser.add_argument(
        "--use-year-filter",
        action="store_true",
        help="질문에서 4자리 연도를 추출, chunk metadata.years 와 교집합 매칭. "
             "Fin-RATE hierarchical retrieval 의 year 축.",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["flat", "bm25_hierarchical", "hybrid_hierarchical"],
        default="hybrid_hierarchical",
        help="검색 방식. 기본값은 dense+company/year bucket BM25 후보 병합 + reranker.",
    )
    parser.add_argument(
        "--trace-dir",
        default=None,
        help="LLM 입출력 + 검색결과 trace 저장 루트. 다중 LLM 시 "
             "{trace_dir}/{llm_slug}/{strategy}/{qid}.json 으로 분기 저장.",
    )
    args = parser.parse_args()

    llms = args.llm or ["Qwen/Qwen3-8B"]
    parallel = max(1, args.parallel)

    # 1) GPU 풀 결정.
    if args.gpus:
        gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    else:
        gpus = _detect_gpus()
    if parallel > 1:
        if not gpus:
            print("[오류] --parallel >1 이지만 GPU를 찾을 수 없습니다. nvidia-smi 확인 필요.")
            return 2
        if parallel > len(gpus):
            print(f"[조정] parallel={parallel} > 가용 GPU {len(gpus)}장 → {len(gpus)}로 클램프")
            parallel = len(gpus)
        gpus = gpus[:parallel]

    # 2) 사전 다운로드 — 임베딩/리랭커는 1회, LLM은 목록 전체.
    if not args.skip_download:
        for repo in [args.embedding, args.reranker, *llms]:
            try:
                _ensure_downloaded(repo)
            except Exception as e:  # noqa: BLE001
                print(f"[다운로드 실패] {repo}: {e}")
                return 2

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = _PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # 3) 병렬 모드면 공유 캐시 사전 빌드.
    if parallel > 1 and not args.skip_warmup:
        rc = _run_warmup(
            embedding_id=args.embedding,
            pdf_folder=args.pdf_folder,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            strategies=args.strategies,
            hybrid=args.hybrid,
        )
        if rc != 0:
            print(f"[warmup 실패] exit={rc}")
            return 3

    # 4) LLM 실행 — parallel >1 이면 GPU pin, 아니면 직렬.
    if parallel > 1:
        failures = _run_parallel(llms, output_dir=output_dir, gpus=gpus, args=args)
    else:
        failures = _run_sequential(llms, output_dir=output_dir, args=args)

    print("\n" + "=" * 70)
    if failures:
        print(f"[요약] {len(failures)}/{len(llms)} LLM에서 실패:")
        for llm, rc in failures:
            print(f"  - {llm}: exit={rc}")
        return 1
    print(f"[요약] {len(llms)}개 LLM 모두 성공. 결과: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
