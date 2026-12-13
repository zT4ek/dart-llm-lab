"""단계 A: 5종 청킹 × flat 검색 × 1 LLM 매트릭스 실행 + 인덱스 캐싱."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import traceback
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# 프로젝트 루트(상위 디렉토리)를 sys.path에 추가해 vectordb 모듈 임포트.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config  # noqa: E402
from pdf_extractor import extract_documents_from_folder  # noqa: E402
from vector_store import build_embeddings  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402

from bench.chunkers import CHUNKERS  # noqa: E402
from bench.runner import RETRIEVER_PROFILE_NAMES, HeadlessRagRunner, load_models  # noqa: E402
from bench.metrics import (  # noqa: E402
    recall_at_k,
    mrr,
    recall_after_rerank,
    content_recall_at_k,
    content_mrr,
    content_recall_after_rerank,
    answer_match,
)


_BENCH_DIR = Path(__file__).resolve().parent
_EXTRACTED_CACHE = _BENCH_DIR / "cache" / "extracted_docs.pkl"
_FAISS_CACHE_ROOT = _BENCH_DIR / "faiss_cache"


def _load_or_extract(pdf_folder: str, *, use_hybrid: bool = False) -> list:
    """추출 결과를 pickle 캐시한다 — 모든 청킹 전략이 같은 입력을 본다.

    use_hybrid=True 는 opendataloader-pdf 의 docling-fast 서버(localhost:5002)가
    살아 있을 때만 사용. 서버 없는 환경에서는 False로 두면 native 추출로
    fallback 한다. 5종 청킹 비교는 추출 결과만 동일하면 공정하므로 기본 False.
    """
    if _EXTRACTED_CACHE.exists():
        print(f"[추출 캐시] 로드: {_EXTRACTED_CACHE}")
        with open(_EXTRACTED_CACHE, "rb") as f:
            return pickle.load(f)

    print(f"[추출] {pdf_folder} 폴더에서 PDF 추출 시작 (use_hybrid={use_hybrid})")
    docs = extract_documents_from_folder(pdf_folder, use_hybrid=use_hybrid)
    _EXTRACTED_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(_EXTRACTED_CACHE, "wb") as f:
        pickle.dump(docs, f)
    print(f"[추출 캐시] 저장: {_EXTRACTED_CACHE} ({len(docs)} docs)")
    return docs


def _index_key(strategy: str, chunk_size: int, chunk_overlap: int, embedding_id: str) -> str:
    raw = f"{strategy}|{chunk_size}|{chunk_overlap}|{embedding_id}".encode()
    return hashlib.sha1(raw).hexdigest()[:12]


def _load_or_build_index(
    strategy: str,
    chunked_docs: list,
    chunk_size: int,
    chunk_overlap: int,
    embedding_id: str,
    embeddings,
) -> FAISS:
    """전략별 FAISS 인덱스를 로드하거나 빌드한다."""
    key = _index_key(strategy, chunk_size, chunk_overlap, embedding_id)
    persist_dir = _FAISS_CACHE_ROOT / key

    if (persist_dir / "index.faiss").exists():
        print(f"[FAISS 캐시] 로드: {persist_dir}")
        return FAISS.load_local(
            folder_path=str(persist_dir),
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
        )

    persist_dir.mkdir(parents=True, exist_ok=True)
    print(f"[FAISS 빌드] {strategy} → {persist_dir} ({len(chunked_docs)} chunks)")
    # vector_store.build_vector_store는 parent-child 분할이 강제되므로
    # 단계 A(child만, parent 매핑 비활성)에는 부적합 — 직접 임베딩한다.
    vector_store = FAISS.from_documents(documents=chunked_docs, embedding=embeddings)
    vector_store.save_local(str(persist_dir))
    return vector_store


def warmup(
    pdf_folder: str = "./pdf",
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    strategies: list[str] | None = None,
    embedding_id: str | None = None,
    use_hybrid: bool = False,
) -> None:
    """병렬 sweep 실행 전에 공유 캐시(추출 결과 + 전략별 FAISS 인덱스)를 미리 만든다.

    LLM/리랭커는 로드하지 않으므로 GPU 점유 없이 빠르게 끝난다. 이후
    `--parallel N` 으로 여러 LLM을 한꺼번에 돌려도 캐시 race 없이 안전.
    """
    if strategies is None:
        strategies = ["current", "section", "recursive", "fixed", "markdown"]
    embedding_id = embedding_id or config.DEFAULT_EMBEDDING_MODEL_ID

    extracted_docs = _load_or_extract(pdf_folder, use_hybrid=use_hybrid)
    print(f"[warmup] 추출 {len(extracted_docs)} Documents")

    embeddings = build_embeddings(embedding_id)

    for strategy in strategies:
        if strategy not in CHUNKERS:
            print(f"[warmup] 알 수 없는 전략 '{strategy}' — 건너뜀")
            continue
        try:
            chunked_docs = CHUNKERS[strategy](extracted_docs, chunk_size, chunk_overlap)
        except Exception as e:
            print(f"[warmup] 청킹 실패 ({strategy}): {e}")
            traceback.print_exc()
            continue
        print(f"[warmup] {strategy}: {len(chunked_docs)} chunks")
        try:
            _load_or_build_index(
                strategy=strategy,
                chunked_docs=chunked_docs,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                embedding_id=embedding_id,
                embeddings=embeddings,
            )
        except Exception as e:
            print(f"[warmup] 인덱스 빌드 실패 ({strategy}): {e}")
            traceback.print_exc()


def _read_dataset(dataset_path: str) -> list[dict]:
    path = Path(dataset_path)
    if not path.is_absolute():
        path = _PROJECT_ROOT / dataset_path
    entries: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def main(
    pdf_folder: str = "./pdf",
    dataset_path: str = "bench/dataset.jsonl",
    output_csv: str = "bench/results/stage_a.csv",
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    k: int = 5,
    strategies: list[str] | None = None,
    llm_id: str | None = None,
    embedding_id: str | None = None,
    reranker_id: str | None = None,
    use_hybrid: bool = False,
    use_dataset_company: bool = False,
    use_dataset_qtype: bool = False,
    use_year_filter: bool = False,
    retrieval_mode: str = "hybrid_hierarchical",
    retriever_profile: str = "stable",
    trace_dir: str | None = None,
):
    """단계 A 매트릭스 실행. 모델 ID는 기본값으로 config 값을 쓴다.

    retrieval_mode 기본값은 Fin-RATE LT-QA에 맞춘 계층형 BM25에 dense 후보를
    병합한 hybrid_hierarchical 이다.
    trace_dir 가 주어지면 LLM 입출력(query rewrite + answer)과 retrieved/reranked
    chunk 를 {trace_dir}/{strategy}/{qid}.json 에 저장한다 — 디버그/사후분석용.
    """
    valid_modes = {"flat", "parent_child", "bm25_hierarchical", "hybrid_hierarchical"}
    if retrieval_mode not in valid_modes:
        raise ValueError(f"retrieval_mode invalid: {retrieval_mode}")
    if retrieval_mode == "parent_child":
        raise ValueError("bench/sweep.py Stage A는 parent_map을 만들지 않으므로 parent_child 모드를 직접 실행할 수 없습니다.")
    if strategies is None:
        strategies = ["current", "section", "recursive", "fixed", "markdown"]
    llm_id = llm_id or config.DEFAULT_LLM_MODEL_ID
    embedding_id = embedding_id or config.DEFAULT_EMBEDDING_MODEL_ID
    reranker_id = reranker_id or config.DEFAULT_RERANKER_MODEL_ID

    output_path = Path(output_csv)
    if not output_path.is_absolute():
        output_path = _PROJECT_ROOT / output_csv
    output_path.parent.mkdir(parents=True, exist_ok=True)

    trace_root: Path | None = None
    if trace_dir:
        trace_root = Path(trace_dir)
        if not trace_root.is_absolute():
            trace_root = _PROJECT_ROOT / trace_dir
        trace_root.mkdir(parents=True, exist_ok=True)
        print(f"[trace] LLM 입출력 저장: {trace_root}")

    dataset = _read_dataset(dataset_path)
    print(f"[데이터셋] {len(dataset)} 질문 로드")

    # incremental save + resume: 같은 output_path에 이전 진행분이 있으면 그대로 이어 받는다.
    # OOM/외부 kill로 인한 진행 손실 방지. (strategy, qid) 쌍을 키로 사용.
    rows: list[dict] = []
    done_keys: set[tuple[str, str]] = set()
    if output_path.exists():
        try:
            prev = pd.read_csv(output_path)
            for r in prev.to_dict("records"):
                rows.append(r)
                done_keys.add((str(r.get("strategy", "")), str(r.get("qid", ""))))
            print(f"[resume] {output_path}에서 {len(rows)}개 row 복원 — 해당 (strategy, qid) skip")
        except Exception as e:  # noqa: BLE001
            print(f"[resume 경고] {output_path} 로드 실패: {e} — 새로 시작")
            rows = []
            done_keys = set()

    extracted_docs = _load_or_extract(pdf_folder, use_hybrid=use_hybrid)
    print(f"[추출 결과] {len(extracted_docs)} Documents")

    print(f"[모델 로드] LLM={llm_id}, EMB={embedding_id}, RR={reranker_id}, RETRIEVER_PROFILE={retriever_profile}")
    llm, embeddings, reranker = load_models(llm_id, embedding_id, reranker_id)

    for strategy in strategies:
        if strategy not in CHUNKERS:
            print(f"[경고] 알 수 없는 전략 '{strategy}' — 건너뜀")
            continue

        print(f"\n========== [전략] {strategy} 시작 ==========")
        try:
            chunked_docs = CHUNKERS[strategy](extracted_docs, chunk_size, chunk_overlap)
        except Exception as e:
            print(f"[오류] 청킹 실패 ({strategy}): {e}")
            traceback.print_exc()
            continue
        print(f"[청킹 완료] {strategy}: {len(chunked_docs)} chunks")

        try:
            vector_db = _load_or_build_index(
                strategy=strategy,
                chunked_docs=chunked_docs,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                embedding_id=embedding_id,
                embeddings=embeddings,
            )
        except Exception as e:
            print(f"[오류] 인덱스 빌드 실패 ({strategy}): {e}")
            traceback.print_exc()
            continue

        runner = HeadlessRagRunner(
            llm=llm,
            reranker=reranker,
            vector_db=vector_db,
            parent_map=None,
            retrieval_mode=retrieval_mode,
            retriever_profile=retriever_profile,
        )

        strat_trace_dir = (trace_root / strategy) if trace_root else None

        for entry in tqdm(dataset, desc=f"queries[{strategy}]"):
            qid = entry.get("qid", "?")
            if (strategy, str(qid)) in done_keys:
                continue
            gt = entry.get("ground_truth", "")
            row = {
                "strategy": strategy,
                "retrieval_mode": retrieval_mode,
                "retriever_profile": retriever_profile,
                "qid": qid,
                "qtype": entry.get("qtype"),
                "company": entry.get("company"),
                # page 기반 (expected_pages annotation 정확도에 좌우됨)
                "recall_at_k": float("nan"),
                "mrr": float("nan"),
                "recall_after_rerank": float("nan"),
                # content 기반 (GT가 retrieved chunk 안에 있는지 — annotation 영향 적음)
                "content_recall_at_k": float("nan"),
                "content_mrr": float("nan"),
                "content_recall_after_rerank": float("nan"),
                # end-to-end 답변 정확도
                "answer": "",
                "answer_match": float("nan"),
                "n_retrieved": 0,
                "n_reranked": 0,
            }
            try:
                co = entry.get("company") if use_dataset_company else None
                # dataset 의 qtype 이 config.RERANK_BY_TYPE 에 있으면 override.
                qo = entry.get("qtype") if use_dataset_qtype else None
                if qo not in (None, *config.RERANK_BY_TYPE.keys()):
                    qo = None
                trace_extra = None
                if strat_trace_dir is not None:
                    trace_extra = {
                        "strategy": strategy,
                        "retriever_profile": retriever_profile,
                        "qtype_dataset": entry.get("qtype"),
                        "qtype_override_used": qo,
                        "company_dataset": entry.get("company"),
                        "company_override_used": co,
                        "ground_truth": gt,
                        "expected_pages": entry.get("expected_pages", []),
                    }
                result = runner.run(
                    entry["question"],
                    company_override=co,
                    qtype_override=qo,
                    use_year_filter=use_year_filter,
                    trace_dir=strat_trace_dir,
                    trace_id=qid if strat_trace_dir else None,
                    trace_extra=trace_extra,
                )
                retrieved = result.get("retrieved_docs", []) or []
                reranked = result.get("reranked_docs", []) or []
                answer = (result.get("answer") or "").strip()
                expected_pages = entry.get("expected_pages", []) or []
                row["recall_at_k"] = recall_at_k(retrieved, expected_pages, k)
                row["mrr"] = mrr(retrieved, expected_pages)
                row["recall_after_rerank"] = recall_after_rerank(reranked, expected_pages)
                row["content_recall_at_k"] = content_recall_at_k(retrieved, gt, k)
                row["content_mrr"] = content_mrr(retrieved, gt)
                row["content_recall_after_rerank"] = content_recall_after_rerank(reranked, gt)
                row["answer"] = answer
                row["answer_match"] = float(answer_match(answer, gt)) if gt else float("nan")
                row["n_retrieved"] = len(retrieved)
                row["n_reranked"] = len(reranked)
            except Exception as e:
                print(f"[오류] {strategy}/{qid} 질의 실패: {e}")
                traceback.print_exc()

            rows.append(row)
            done_keys.add((strategy, str(qid)))
            # 매 질문마다 partial CSV 저장 — OOM/외부 kill로 인한 진행분 손실 방지.
            # IO 비용은 LLM inference 시간 대비 무시 가능.
            try:
                pd.DataFrame(rows).to_csv(output_path, index=False)
            except Exception as save_err:  # noqa: BLE001
                print(f"[partial save 실패] {save_err}")

        print(f"========== [전략] {strategy} 종료 ==========")

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"\n[결과 저장] {output_path} ({len(df)} rows)")
    return df


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="단계 A 청킹 sweep")
    p.add_argument("--pdf-folder", default="./pdf")
    p.add_argument("--dataset-path", default="bench/dataset.jsonl")
    p.add_argument("--output-csv", default="bench/results/stage_a.csv")
    p.add_argument("--chunk-size", type=int, default=800)
    p.add_argument("--chunk-overlap", type=int, default=100)
    p.add_argument("--k", type=int, default=5)
    p.add_argument(
        "--strategies",
        nargs="*",
        default=None,
        help="실행할 청킹 전략 목록. 미지정 시 5종 모두.",
    )
    p.add_argument("--llm", default=None, help="LLM repo id (default: config.DEFAULT_LLM_MODEL_ID)")
    p.add_argument("--embedding", default=None, help="임베딩 repo id (default: config 값)")
    p.add_argument("--reranker", default=None, help="reranker repo id (default: config 값)")
    p.add_argument(
        "--hybrid",
        action="store_true",
        help="opendataloader-pdf docling-fast 하이브리드 모드 (localhost:5002 서버 필요).",
    )
    p.add_argument(
        "--warmup-only",
        action="store_true",
        help="LLM 로드 없이 추출 캐시 + 전략별 FAISS 인덱스만 미리 빌드 (병렬 sweep 사전 단계).",
    )
    p.add_argument(
        "--use-dataset-company",
        action="store_true",
        help="평가 시 dataset entry의 'company' 를 retrieval 필터로 강제 주입 "
             "(query_rewrite의 LLM 회사 추출 우회 — Stage A 청킹 비교 등 변수 통제용).",
    )
    p.add_argument(
        "--use-dataset-qtype",
        action="store_true",
        help="평가 시 dataset entry의 'qtype'(numeric/compare/descriptive)을 "
             "retrieval/rerank 파라미터 결정에 사용 (query_rewrite 정규식 우회).",
    )
    p.add_argument(
        "--use-year-filter",
        action="store_true",
        help="질문에서 4자리 연도를 추출, chunk metadata.years 와 교집합이 있는 "
             "chunk 만 retrieval. Fin-RATE 의 (entity, year) hierarchy 의 year 축. "
             "사전에 bench/add_year_metadata.py 로 청크에 years 부착되어 있어야 함.",
    )
    p.add_argument(
        "--retrieval-mode",
        choices=["flat", "bm25_hierarchical", "hybrid_hierarchical"],
        default="hybrid_hierarchical",
        help="검색 방식. 기본값은 dense+company/year bucket BM25 후보 병합 + reranker.",
    )
    p.add_argument(
        "--retriever-profile",
        choices=RETRIEVER_PROFILE_NAMES,
        default="stable",
        help="검색 보정 profile. stable은 보수적 기본값, alias_page는 retriever8의 넓은 동의어/page sibling 실험값.",
    )
    p.add_argument(
        "--trace-dir",
        default=None,
        help="LLM 입출력 + 검색결과를 {trace_dir}/{strategy}/{qid}.json 으로 저장. "
             "미지정 시 trace 비활성. 디버그/사후분석용.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.warmup_only:
        warmup(
            pdf_folder=args.pdf_folder,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            strategies=args.strategies,
            embedding_id=args.embedding,
            use_hybrid=args.hybrid,
        )
    else:
        main(
            pdf_folder=args.pdf_folder,
            dataset_path=args.dataset_path,
            output_csv=args.output_csv,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            k=args.k,
            strategies=args.strategies,
            llm_id=args.llm,
            embedding_id=args.embedding,
            reranker_id=args.reranker,
            use_hybrid=args.hybrid,
            use_dataset_company=args.use_dataset_company,
            use_dataset_qtype=args.use_dataset_qtype,
            use_year_filter=args.use_year_filter,
            retrieval_mode=args.retrieval_mode,
            retriever_profile=args.retriever_profile,
            trace_dir=args.trace_dir,
        )
