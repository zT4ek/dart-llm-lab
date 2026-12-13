"""기존 FAISS 캐시로 retrieval-only 재평가 + content-based recall 측정.

Stage A 평가가 page 기반 recall이라 골든셋 expected_pages annotation 오류에
취약했다. 이 스크립트는 LLM 호출 없이 (query rewrite/rerank 생략) retrieval만
다시 돌려 content-based recall(=ground_truth가 retrieved chunk 안에 등장)을 측정한다.

빠르고(임베딩만 필요, ~분 단위) 청킹/임베딩/retriever profile의 진짜 retrieval
quality를 본다.

출력: bench/results/content_recall__<embedding_slug>.csv
컬럼: strategy, retrieval_mode, retriever_profile, qid, qtype, company, k, fetch_k, expected_pages, ground_truth,
      page_recall_at_k, page_mrr, content_recall_at_k, content_mrr,
      n_retrieved
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
from langchain_community.vectorstores import FAISS
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config  # noqa: E402
from vector_store import build_embeddings  # noqa: E402
from bench.runner import RETRIEVER_PROFILE_NAMES, HeadlessRagRunner  # noqa: E402
from bench.metrics import (  # noqa: E402
    recall_at_k,
    mrr,
    content_recall_at_k,
    content_mrr,
)


_BENCH_DIR = Path(__file__).resolve().parent
_FAISS_CACHE_ROOT = _BENCH_DIR / "faiss_cache"


def _slug(model_id: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)
    return s.strip("_") or "model"


def _index_key(strategy: str, chunk_size: int, chunk_overlap: int, embedding_id: str) -> str:
    return hashlib.sha1(f"{strategy}|{chunk_size}|{chunk_overlap}|{embedding_id}".encode()).hexdigest()[:12]


def _read_dataset(path: str) -> list[dict]:
    p = Path(path)
    if not p.is_absolute():
        p = _PROJECT_ROOT / path
    out: list[dict] = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main(
    embedding_id: str = "Qwen/Qwen3-Embedding-0.6B",
    dataset_path: str = "bench/dataset.jsonl",
    output_csv: str | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    strategies: list[str] | None = None,
    k: int = 5,
    fetch_k: int = 15,
    use_company_filter: bool = True,
    use_dataset_qtype: bool = False,
    use_year_filter: bool = False,
    retrieval_mode: str = "hybrid_hierarchical",
    retriever_profile: str = "stable",
):
    if strategies is None:
        strategies = ["current", "section", "recursive", "fixed", "markdown"]

    if output_csv is None:
        output_csv = f"bench/results/content_recall__{_slug(embedding_id)}__{retrieval_mode}__{retriever_profile}.csv"
    out_path = Path(output_csv)
    if not out_path.is_absolute():
        out_path = _PROJECT_ROOT / output_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = _read_dataset(dataset_path)
    print(f"[데이터셋] {len(dataset)} 질문")

    embeddings = build_embeddings(embedding_id)

    rows: list[dict] = []
    for strategy in strategies:
        key = _index_key(strategy, chunk_size, chunk_overlap, embedding_id)
        persist = _FAISS_CACHE_ROOT / key
        if not (persist / "index.faiss").exists():
            print(f"[skip] {strategy}: FAISS 캐시 없음 ({persist})")
            continue
        print(f"[로드] {strategy} -> {persist}")
        db = FAISS.load_local(
            folder_path=str(persist),
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
        )
        runner = HeadlessRagRunner(
            llm=None,
            reranker=None,
            vector_db=db,
            parent_map=None,
            retrieval_mode=retrieval_mode,
            retriever_profile=retriever_profile,
        )

        for entry in tqdm(dataset, desc=f"queries[{strategy}]"):
            qid = entry.get("qid", "?")
            question = entry["question"]
            gt = entry.get("ground_truth", "")
            expected_pages = entry.get("expected_pages", []) or []
            company = entry.get("company", "")
            qtype = entry.get("qtype") if use_dataset_qtype else None
            query_k = k
            query_fetch_k = fetch_k
            if qtype in config.RERANK_BY_TYPE:
                params = config.RERANK_BY_TYPE[qtype]
                query_k = params["k"]
                query_fetch_k = params["fetch_k"]

            try:
                docs = runner.retrieve_only(
                    question,
                    k=query_k,
                    fetch_k=query_fetch_k,
                    company_filter=company if use_company_filter else None,
                    question_type=qtype,
                    use_year_filter=use_year_filter,
                )
            except Exception as e:  # noqa: BLE001
                print(f"[오류] {strategy}/{qid}: {e}")
                docs = []

            row = {
                "strategy": strategy,
                "retrieval_mode": retrieval_mode,
                "retriever_profile": retriever_profile,
                "qid": qid,
                "qtype": entry.get("qtype"),
                "company": company,
                "k": query_k,
                "fetch_k": query_fetch_k,
                "expected_pages": ";".join(map(str, expected_pages)),
                "ground_truth": gt,
                "page_recall_at_k": recall_at_k(docs, expected_pages, query_k),
                "page_mrr": mrr(docs, expected_pages),
                "content_recall_at_k": content_recall_at_k(docs, gt, query_k),
                "content_mrr": content_mrr(docs, gt),
                "n_retrieved": len(docs),
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"\n[저장] {out_path} ({len(df)} rows)")
    return df


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="content-based recall 재평가")
    p.add_argument("--embedding", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--dataset-path", default="bench/dataset.jsonl")
    p.add_argument("--output-csv", default=None)
    p.add_argument("--chunk-size", type=int, default=800)
    p.add_argument("--chunk-overlap", type=int, default=100)
    p.add_argument("--strategies", nargs="*", default=None)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--fetch-k", type=int, default=15)
    p.add_argument("--no-company-filter", action="store_true")
    p.add_argument("--use-dataset-qtype", action="store_true")
    p.add_argument("--use-year-filter", action="store_true")
    p.add_argument(
        "--retrieval-mode",
        choices=["flat", "bm25_hierarchical", "hybrid_hierarchical"],
        default="hybrid_hierarchical",
    )
    p.add_argument(
        "--retriever-profile",
        choices=RETRIEVER_PROFILE_NAMES,
        default="stable",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        embedding_id=args.embedding,
        dataset_path=args.dataset_path,
        output_csv=args.output_csv,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        strategies=args.strategies,
        k=args.k,
        fetch_k=args.fetch_k,
        use_company_filter=not args.no_company_filter,
        use_dataset_qtype=args.use_dataset_qtype,
        use_year_filter=args.use_year_filter,
        retrieval_mode=args.retrieval_mode,
        retriever_profile=args.retriever_profile,
    )
