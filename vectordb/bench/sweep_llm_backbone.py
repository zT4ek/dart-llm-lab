"""여러 LLM backbone에 대해 동일한 retriever/reranker 세팅으로 Stage A 평가.

설계
----
- LLM마다 별도 subprocess(sweep.py)를 실행한다. `@st.cache_resource`를 우회한
  uncached 로더를 쓰더라도 in-process 사이클은 잔여 메모리 누수 위험이 있어,
  완전 격리가 가장 안전하다 (README §11).
- 각 LLM 결과는 `bench/results/stage_a__<llm_slug>__qwen3_reranker.csv` 로 저장.
- 모든 LLM이 끝나면 `bench/results/stage_a_llm_compare.csv` 에 LLM별 요약 한 행씩.

용례
----
LD_LIBRARY_PATH=$BENCH_LIB python bench/sweep_llm_backbone.py \\
    --llm-models Qwen/Qwen3-8B Qwen/Qwen3-14B google/gemma-2-9b-it \\
    --dataset-path bench/dataset_qtyped.jsonl \\
    --strategies recursive \\
    --use-dataset-company --use-dataset-qtype \\
    --retrieval-mode hybrid_hierarchical --retriever-profile stable

기존에 같은 (LLM, output 경로) 결과가 있으면 건너뛴다 (`--overwrite` 로 강제 재실행).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_RESULTS_DIR = _PROJECT_ROOT / "bench" / "results"


def _slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_") or "model"


def _summary_row(csv_path: Path, llm_id: str) -> dict:
    """단일 LLM Stage A CSV에서 요약 한 행을 만든다."""
    df = pd.read_csv(csv_path)
    row: dict = {"llm": llm_id, "n_questions": len(df)}
    for col in (
        "content_recall_at_k",
        "content_mrr",
        "content_recall_after_rerank",
        "answer_match",
        "recall_at_k",
        "mrr",
        "recall_after_rerank",
    ):
        if col in df.columns:
            row[col] = df[col].mean(skipna=True)
    for qtype in ("numeric", "descriptive", "compare"):
        sub = df[df["qtype"] == qtype]
        row[f"{qtype}_n"] = len(sub)
        if "answer_match" in df.columns:
            row[f"{qtype}_answer_match"] = sub["answer_match"].mean(skipna=True)
        if "content_recall_after_rerank" in df.columns:
            row[f"{qtype}_content_recall_after_rerank"] = (
                sub["content_recall_after_rerank"].mean(skipna=True)
            )
    return row


def _transitions(
    csv_paths: dict[str, Path],
    *,
    metric_col: str = "answer_match",
) -> pd.DataFrame:
    """LLM 두 개 이상이 있을 때 qid별 metric transition을 분석한다.

    base = 첫 LLM, 그 외 LLM들과 hit/miss 변화를 표로 만든다.
    columns: qid, qtype, base, llm_X, transition (hit_hit / hit_miss / miss_hit / miss_miss)
    """
    if len(csv_paths) < 2:
        return pd.DataFrame()
    items = list(csv_paths.items())
    base_llm, base_path = items[0]
    base_df = pd.read_csv(base_path)[["qid", "qtype", metric_col]].rename(
        columns={metric_col: base_llm}
    )
    merged = base_df
    for llm_id, path in items[1:]:
        df = pd.read_csv(path)[["qid", metric_col]].rename(columns={metric_col: llm_id})
        merged = merged.merge(df, on="qid", how="outer")
    return merged


def _transition_summary(transitions: pd.DataFrame, base_llm: str) -> pd.DataFrame:
    """transition CSV에서 LLM별 hit→miss / miss→hit 건수 집계."""
    if transitions.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    base_col = transitions[base_llm]
    for col in transitions.columns:
        if col in ("qid", "qtype", base_llm):
            continue
        other = transitions[col]
        hit_to_miss = ((base_col == 1) & (other == 0)).sum()
        miss_to_hit = ((base_col == 0) & (other == 1)).sum()
        both_hit = ((base_col == 1) & (other == 1)).sum()
        both_miss = ((base_col == 0) & (other == 0)).sum()
        rows.append({
            "vs_llm": col,
            "base_llm": base_llm,
            "both_hit": both_hit,
            "miss_to_hit": miss_to_hit,
            "hit_to_miss": hit_to_miss,
            "both_miss": both_miss,
            "net_gain": miss_to_hit - hit_to_miss,
        })
    return pd.DataFrame(rows)


def main(
    llm_models: list[str],
    *,
    dataset_path: str,
    strategies: list[str],
    retrieval_mode: str,
    retriever_profile: str,
    use_dataset_company: bool,
    use_dataset_qtype: bool,
    use_year_filter: bool,
    output_dir: str,
    suffix: str,
    compare_csv: str,
    overwrite: bool,
):
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = _PROJECT_ROOT / output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    csv_paths: dict[str, Path] = {}
    for llm_id in llm_models:
        slug = _slug(llm_id)
        out_csv = out_dir / f"stage_a__{slug}__{suffix}.csv"
        log_path = out_dir / f"stage_a__{slug}__{suffix}.log"

        if out_csv.exists() and not overwrite:
            print(f"[skip] 이미 존재: {out_csv}")
        else:
            cmd = [
                sys.executable,
                "-u",
                str(_PROJECT_ROOT / "bench" / "sweep.py"),
                "--llm", llm_id,
                "--dataset-path", dataset_path,
                "--strategies", *strategies,
                "--retrieval-mode", retrieval_mode,
                "--retriever-profile", retriever_profile,
                "--output-csv", str(out_csv),
            ]
            if use_dataset_company:
                cmd.append("--use-dataset-company")
            if use_dataset_qtype:
                cmd.append("--use-dataset-qtype")
            if use_year_filter:
                cmd.append("--use-year-filter")

            print(f"\n[실행] LLM={llm_id}")
            print(f"  output: {out_csv}")
            print(f"  log:    {log_path}")
            # subprocess가 cwd 안에서 sweep.py를 실행 — 환경변수(LD_LIBRARY_PATH 등)는 상속.
            with open(log_path, "w", encoding="utf-8") as logfile:
                ret = subprocess.run(
                    cmd, cwd=str(_PROJECT_ROOT), stdout=logfile, stderr=subprocess.STDOUT
                )
            if ret.returncode != 0:
                print(f"  [실패] exit={ret.returncode} — log 참고 후 다음 LLM 진행")
                continue
            print(f"  [완료]")

        if out_csv.exists():
            try:
                results.append(_summary_row(out_csv, llm_id))
                csv_paths[llm_id] = out_csv
            except Exception as e:  # noqa: BLE001
                print(f"  [요약 실패] {llm_id}: {e}")

    if not results:
        print("\n[종료] 집계할 결과 없음")
        return

    compare_path = Path(compare_csv)
    if not compare_path.is_absolute():
        compare_path = _PROJECT_ROOT / compare_csv
    compare_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(compare_path, index=False)
    print(f"\n[비교 저장] {compare_path}")
    cols = [
        "llm",
        "answer_match",
        "content_recall_after_rerank",
        "content_recall_at_k",
        "numeric_answer_match",
        "descriptive_answer_match",
        "compare_answer_match",
    ]
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))

    # Per-qid transition analysis — LLM 둘 이상일 때
    if len(csv_paths) >= 2:
        trans_df = _transitions(csv_paths, metric_col="answer_match")
        trans_path = compare_path.with_name(compare_path.stem + "_transitions.csv")
        trans_df.to_csv(trans_path, index=False)
        print(f"\n[transition 저장] {trans_path}")

        base_llm = next(iter(csv_paths))
        summary_df = _transition_summary(trans_df, base_llm=base_llm)
        if not summary_df.empty:
            sum_path = compare_path.with_name(compare_path.stem + "_transitions_summary.csv")
            summary_df.to_csv(sum_path, index=False)
            print(f"[transition 요약 저장] {sum_path}")
            print(f"\n=== answer_match transition vs base={base_llm} ===")
            print(summary_df.to_string(index=False))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LLM backbone sweep (Stage A)")
    p.add_argument(
        "--llm-models",
        nargs="+",
        required=True,
        help="평가할 LLM repo id들. 예: Qwen/Qwen3-8B Qwen/Qwen3-14B google/gemma-2-9b-it",
    )
    p.add_argument("--dataset-path", default="bench/dataset_qtyped.jsonl")
    p.add_argument("--strategies", nargs="+", default=["recursive"])
    p.add_argument(
        "--retrieval-mode",
        choices=["flat", "bm25_hierarchical", "hybrid_hierarchical"],
        default="hybrid_hierarchical",
    )
    p.add_argument("--retriever-profile", default="stable")
    p.add_argument("--use-dataset-company", action="store_true", default=True)
    p.add_argument("--no-use-dataset-company", dest="use_dataset_company", action="store_false")
    p.add_argument("--use-dataset-qtype", action="store_true", default=True)
    p.add_argument("--no-use-dataset-qtype", dest="use_dataset_qtype", action="store_false")
    p.add_argument("--use-year-filter", action="store_true", default=False)
    p.add_argument("--output-dir", default="bench/results")
    p.add_argument(
        "--suffix",
        default="qwen3_reranker",
        help="결과 CSV 접미사. 예: 'qwen3_reranker' → stage_a__<llm>__qwen3_reranker.csv",
    )
    p.add_argument(
        "--compare-csv",
        default="bench/results/stage_a_llm_compare.csv",
        help="전체 LLM 요약 결과 저장 경로",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="기존 결과 CSV가 있어도 재실행",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        llm_models=args.llm_models,
        dataset_path=args.dataset_path,
        strategies=args.strategies,
        retrieval_mode=args.retrieval_mode,
        retriever_profile=args.retriever_profile,
        use_dataset_company=args.use_dataset_company,
        use_dataset_qtype=args.use_dataset_qtype,
        use_year_filter=args.use_year_filter,
        output_dir=args.output_dir,
        suffix=args.suffix,
        compare_csv=args.compare_csv,
        overwrite=args.overwrite,
    )
