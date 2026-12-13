"""Reranker ablation — 같은 retrieval 후보군에 두 reranker를 차례로 적용해 비교한다.

Pass 1: retrieve_only로 후보군을 모아 메모리에 캐시
Pass 2: reranker A 로드 → 채점 → content_recall_after_rerank
Pass 3: GPU cleanup → reranker B 로드 → 같은 측정

retrieve_only 결과는 단 한 번만 계산하므로 retriever profile 차이는 비교에서 빠지고
순수 reranker 효과만 본다.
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
from bench.metrics import content_recall_after_rerank  # noqa: E402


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
    rerankers: list[str],
    dataset_path: str,
    embedding_id: str = "Qwen/Qwen3-Embedding-0.6B",
    strategy: str = "recursive",
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    retrieval_mode: str = "hybrid_hierarchical",
    retriever_profile: str = "stable",
    output_csv: str = "bench/results_retrieval_profile_ablation/reranker_compare.csv",
):
    dataset = _read_dataset(dataset_path)
    print(f"[데이터셋] {len(dataset)} 질문")

    embeddings = build_embeddings(embedding_id)
    key = _index_key(strategy, chunk_size, chunk_overlap, embedding_id)
    persist = _FAISS_CACHE_ROOT / key
    print(f"[로드] {strategy} -> {persist}")
    db = FAISS.load_local(str(persist), embeddings=embeddings, allow_dangerous_deserialization=True)

    runner = HeadlessRagRunner(
        llm=None,
        reranker=None,
        vector_db=db,
        parent_map=None,
        retrieval_mode=retrieval_mode,
        retriever_profile=retriever_profile,
    )

    # Pass 1: retrieve candidates once per query (reranker가 잘라낼 큰 후보군)
    print("[pass 1] retrieve_only 후보군 수집 중...")
    candidates: list[dict] = []
    for entry in tqdm(dataset, desc="retrieve"):
        qid = entry["qid"]
        question = entry["question"]
        gt = entry.get("ground_truth", "")
        company = entry.get("company", "")
        qtype = entry.get("qtype")
        params = config.RERANK_BY_TYPE.get(qtype, config.RERANK_BY_TYPE["descriptive"])
        try:
            docs = runner.retrieve_only(
                question,
                k=params["k"],
                fetch_k=params["fetch_k"],
                company_filter=company,
                question_type=qtype,
                use_year_filter=False,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[오류] retrieve {qid}: {e}")
            docs = []
        candidates.append({
            "qid": qid,
            "qtype": qtype,
            "company": company,
            "question": question,
            "ground_truth": gt,
            "params": params,
            "docs": docs,
        })

    out_rows: list[dict] = []
    for reranker_id in rerankers:
        print(f"\n[pass] reranker = {reranker_id}")
        reranker = _load_reranker_uncached(reranker_id)
        for c in tqdm(candidates, desc=f"rerank[{_slug(reranker_id)[:20]}]"):
            params = c["params"]
            try:
                ranked = rerank_documents(
                    c["question"],
                    c["docs"],
                    reranker,
                    score_threshold=params["score_threshold"],
                    min_keep=params["min_keep"],
                    max_keep=params["max_keep"],
                    return_scores=True,
                )
            except Exception as e:  # noqa: BLE001
                print(f"[오류] rerank {c['qid']}/{reranker_id}: {e}")
                ranked = []
            out_rows.append({
                "reranker": reranker_id,
                "qid": c["qid"],
                "qtype": c["qtype"],
                "company": c["company"],
                "ground_truth": c["ground_truth"],
                "n_candidates": len(c["docs"]),
                "n_kept": len(ranked),
                "content_recall_after_rerank": content_recall_after_rerank(ranked, c["ground_truth"]),
            })
        # release reranker before loading the next one
        del reranker
        _gpu_cleanup()

    out_path = (
        Path(output_csv) if Path(output_csv).is_absolute() else _PROJECT_ROOT / output_csv
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(out_rows)
    df.to_csv(out_path, index=False)
    print(f"\n[저장] {out_path} ({len(df)} rows)")

    # Summary
    print("\n=== Summary ===")
    for reranker_id in rerankers:
        sub = df[df["reranker"] == reranker_id]
        n = sub[sub["qtype"] == "numeric"]
        d = sub[sub["qtype"] == "descriptive"]
        c = sub[sub["qtype"] == "compare"]
        print(f"\n[{reranker_id}]")
        print(f"  content_recall_after_rerank:        {sub['content_recall_after_rerank'].mean():.6f}")
        print(f"  numeric  :                          {n['content_recall_after_rerank'].mean():.6f} (n={len(n)})")
        print(f"  descriptive:                        {d['content_recall_after_rerank'].mean():.6f} (n={len(d)})")
        print(f"  compare :                           {c['content_recall_after_rerank'].mean():.6f} (n={len(c)})")
        print(f"  avg kept (after dynamic top-p):     {sub['n_kept'].mean():.2f}")
    return df


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reranker ablation")
    p.add_argument(
        "--rerankers",
        nargs="+",
        default=["BAAI/bge-reranker-v2-m3", "Qwen/Qwen3-Reranker-0.6B"],
    )
    p.add_argument("--dataset-path", default="bench/dataset_qtyped_sample50.jsonl")
    p.add_argument("--embedding", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--strategy", default="recursive")
    p.add_argument("--retrieval-mode", default="hybrid_hierarchical")
    p.add_argument("--retriever-profile", default="stable")
    p.add_argument("--output-csv", default="bench/results_retrieval_profile_ablation/reranker_compare.csv")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        rerankers=args.rerankers,
        dataset_path=args.dataset_path,
        embedding_id=args.embedding,
        strategy=args.strategy,
        retrieval_mode=args.retrieval_mode,
        retriever_profile=args.retriever_profile,
        output_csv=args.output_csv,
    )
