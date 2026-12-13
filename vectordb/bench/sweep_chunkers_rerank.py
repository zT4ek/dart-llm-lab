"""Chunking 스크린 — retrieve+rerank만 적용해 chunking별 content_recall_after_rerank 비교.

LLM 호출 없음 → 7개 chunking을 비교적 빨리 돌릴 수 있다.

각 chunking:
1. 해당 FAISS 캐시 로드
2. 각 질문에 대해 retrieve_only (qtype별 fetch_k)
3. 같은 reranker(`config.DEFAULT_RERANKER_MODEL_ID`)로 rerank
4. metric: content_recall_at_k(retrieve), content_mrr, content_recall_after_rerank, page_recall, page_mrr

출력:
- {output_dir}/chunker_rerank_compare.csv (chunking × qid 전부 한 행씩)
- {output_dir}/chunker_rerank_summary.csv (chunking × 1행: 평균 metric + qtype별)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import torch
from langchain_community.vectorstores import FAISS
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config  # noqa: E402
from vector_store import build_embeddings  # noqa: E402
from data_processor import rerank_documents  # noqa: E402
from bench.runner import HeadlessRagRunner, _load_reranker_uncached  # noqa: E402
from bench.metrics import (  # noqa: E402
    content_recall_at_k,
    content_recall_after_rerank,
    content_mrr,
    recall_at_k,
    mrr,
    recall_after_rerank,
)


_BENCH_DIR = Path(__file__).resolve().parent
_FAISS_CACHE_ROOT = _BENCH_DIR / "faiss_cache"


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_") or "model"


def _index_key(strategy: str, chunk_size: int, chunk_overlap: int, embedding_id: str) -> str:
    return hashlib.sha1(f"{strategy}|{chunk_size}|{chunk_overlap}|{embedding_id}".encode()).hexdigest()[:12]


def _read_dataset(path: str) -> list[dict]:
    p = Path(path) if Path(path).is_absolute() else _PROJECT_ROOT / path
    out: list[dict] = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _gpu_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def main(
    strategies: list[str],
    *,
    dataset_path: str,
    embedding_id: str,
    reranker_id: str,
    chunk_size: int,
    chunk_overlap: int,
    retrieval_mode: str,
    retriever_profile: str,
    use_company_filter: bool,
    use_dataset_qtype: bool,
    output_dir: str,
):
    dataset = _read_dataset(dataset_path)
    print(f"[데이터셋] {len(dataset)} 질문")
    print(f"[reranker] {reranker_id}")

    embeddings = build_embeddings(embedding_id)
    reranker = _load_reranker_uncached(reranker_id)

    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = _PROJECT_ROOT / output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for strategy in strategies:
        key = _index_key(strategy, chunk_size, chunk_overlap, embedding_id)
        persist = _FAISS_CACHE_ROOT / key
        if not (persist / "index.faiss").exists():
            print(f"[skip] {strategy}: FAISS 캐시 없음 ({persist})")
            continue
        print(f"\n[로드] {strategy} → {persist}")
        db = FAISS.load_local(
            folder_path=str(persist),
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
        )
        runner = HeadlessRagRunner(
            llm=None,
            reranker=None,  # rerank를 우리가 직접 호출
            vector_db=db,
            parent_map=None,
            retrieval_mode=retrieval_mode,
            retriever_profile=retriever_profile,
        )

        for entry in tqdm(dataset, desc=f"q[{strategy}]"):
            qid = entry["qid"]
            question = entry["question"]
            gt = entry.get("ground_truth", "")
            expected_pages = entry.get("expected_pages", []) or []
            company = entry.get("company", "")
            qtype = entry.get("qtype") if use_dataset_qtype else None
            params = config.RERANK_BY_TYPE.get(qtype, config.RERANK_BY_TYPE["descriptive"])

            try:
                docs = runner.retrieve_only(
                    question,
                    k=params["k"],
                    fetch_k=params["fetch_k"],
                    company_filter=company if use_company_filter else None,
                    question_type=qtype,
                    use_year_filter=False,
                )
            except Exception as e:  # noqa: BLE001
                print(f"[오류] retrieve {strategy}/{qid}: {e}")
                docs = []

            try:
                ranked = rerank_documents(
                    question,
                    docs,
                    reranker,
                    score_threshold=params["score_threshold"],
                    min_keep=params["min_keep"],
                    max_keep=params["max_keep"],
                    return_scores=True,
                )
            except Exception as e:  # noqa: BLE001
                print(f"[오류] rerank {strategy}/{qid}: {e}")
                ranked = []

            rows.append({
                "strategy": strategy,
                "qid": qid,
                "qtype": entry.get("qtype"),
                "company": company,
                "k": params["k"],
                "fetch_k": params["fetch_k"],
                "n_retrieved": len(docs),
                "n_reranked": len(ranked),
                # 1차 retrieval-only (params["k"] 컷)
                "content_recall_at_k": content_recall_at_k(docs, gt, params["k"]),
                "content_mrr": content_mrr(docs, gt),
                "page_recall_at_k": recall_at_k(docs, expected_pages, params["k"]),
                "page_mrr": mrr(docs, expected_pages),
                # 2차 reranker 통과 후 (ranked는 [(score, doc), ...] 형식)
                "content_recall_after_rerank": content_recall_after_rerank(ranked, gt),
                "page_recall_after_rerank": recall_after_rerank(ranked, expected_pages),
            })

    df = pd.DataFrame(rows)
    detail_path = out_dir / "chunker_rerank_compare.csv"
    df.to_csv(detail_path, index=False)
    print(f"\n[저장] {detail_path} ({len(df)} rows)")

    # Summary: chunking × 1행
    summary_rows: list[dict] = []
    for strategy, sub in df.groupby("strategy"):
        row: dict = {"strategy": strategy, "n": len(sub)}
        for col in (
            "content_recall_at_k",
            "content_mrr",
            "content_recall_after_rerank",
            "page_recall_at_k",
            "page_mrr",
            "page_recall_after_rerank",
        ):
            row[col] = sub[col].mean()
        for qt in ("numeric", "descriptive", "compare"):
            qsub = sub[sub["qtype"] == qt]
            row[f"{qt}_n"] = len(qsub)
            row[f"{qt}_content_recall_after_rerank"] = (
                qsub["content_recall_after_rerank"].mean() if len(qsub) else float("nan")
            )
            row[f"{qt}_content_recall_at_k"] = (
                qsub["content_recall_at_k"].mean() if len(qsub) else float("nan")
            )
        summary_rows.append(row)
    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values("content_recall_after_rerank", ascending=False)
        .reset_index(drop=True)
    )
    summary_path = out_dir / "chunker_rerank_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"[저장] {summary_path}\n")

    cols = [
        "strategy",
        "content_recall_after_rerank",
        "content_recall_at_k",
        "content_mrr",
        "numeric_content_recall_after_rerank",
        "descriptive_content_recall_after_rerank",
        "compare_content_recall_after_rerank",
    ]
    print("=== chunking 순위 (content_recall_after_rerank 내림차순) ===")
    print(summary_df[[c for c in cols if c in summary_df.columns]].to_string(index=False))

    del reranker
    _gpu_cleanup()
    return summary_df


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chunking screen (retrieve+rerank only)")
    p.add_argument(
        "--strategies",
        nargs="+",
        default=[
            "current",
            "section",
            "recursive",
            "recursive_context",
            "recursive_table_context",
            "fixed",
            "markdown",
        ],
    )
    p.add_argument("--dataset-path", default="bench/dataset_qtyped.jsonl")
    p.add_argument("--embedding", default=config.DEFAULT_EMBEDDING_MODEL_ID)
    p.add_argument("--reranker", default=config.DEFAULT_RERANKER_MODEL_ID)
    p.add_argument("--chunk-size", type=int, default=800)
    p.add_argument("--chunk-overlap", type=int, default=100)
    p.add_argument(
        "--retrieval-mode",
        choices=["flat", "bm25_hierarchical", "hybrid_hierarchical"],
        default="hybrid_hierarchical",
    )
    p.add_argument("--retriever-profile", default="stable")
    p.add_argument("--no-company-filter", action="store_true")
    p.add_argument("--use-dataset-qtype", action="store_true", default=True)
    p.add_argument("--no-use-dataset-qtype", dest="use_dataset_qtype", action="store_false")
    p.add_argument("--output-dir", default="bench/results_retrieval_profile_ablation")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        strategies=args.strategies,
        dataset_path=args.dataset_path,
        embedding_id=args.embedding,
        reranker_id=args.reranker,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        retrieval_mode=args.retrieval_mode,
        retriever_profile=args.retriever_profile,
        use_company_filter=not args.no_company_filter,
        use_dataset_qtype=args.use_dataset_qtype,
        output_dir=args.output_dir,
    )
