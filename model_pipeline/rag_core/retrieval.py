from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .ingest import ensure_vectordb_path
from .prompts import QUERY_REWRITE_PROMPT
from .settings import RagSettings, resolve_embedding_model
from .vllm_client import VllmChatClient


def _classify_question(question: str) -> str:
    compare = re.compile(r"비교|차이|변화|추이|대비|증가|감소|왜|이유|원인|리스크|분석")
    numeric = re.compile(
        r"매출|영업이익|당기순이익|순이익|자산|부채|자본|현금|%|증감|전년|얼마|몇|수익|비용|금액|규모"
        r"|주당이익|주당순이익|EPS|주당|배당|발행주식|주식수|주식총수|총수|총주식"
    )
    if compare.search(question):
        return "compare"
    if numeric.search(question):
        return "numeric"
    return "descriptive"


RERANK_BY_TYPE = {
    "numeric": {"k": 5, "fetch_k": 15, "score_threshold": 0.7, "min_keep": 2, "max_keep": 6},
    "compare": {"k": 7, "fetch_k": 20, "score_threshold": 0.4, "min_keep": 4, "max_keep": 10},
    "descriptive": {"k": 5, "fetch_k": 15, "score_threshold": 0.5, "min_keep": 3, "max_keep": 8},
}


def _parse_rewrite(raw: str, question: str) -> tuple[str, str]:
    if not raw:
        return question, ""
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if not match:
        return question, ""
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return question, ""
    rewritten = str(parsed.get("query") or "").strip() or question
    company = str(parsed.get("company") or "").strip()
    return rewritten, company


class RagRetriever:
    def __init__(self, settings: RagSettings, chat_client: VllmChatClient):
        self.settings = settings
        self.chat_client = chat_client
        self._vector_db = None
        self._parent_map = None
        self._runner = None
        self._reranker = None
        self._reranker_failed = False

    def _load_vector_store(self):
        if self._vector_db is not None:
            return self._vector_db, self._parent_map or {}
        index_files = (self.settings.faiss_dir / "index.faiss", self.settings.faiss_dir / "index.pkl")
        if not all(path.exists() for path in index_files):
            raise FileNotFoundError(str(self.settings.faiss_dir))

        ensure_vectordb_path()
        from vector_store import load_parent_docs, load_vector_store

        embedding_model = resolve_embedding_model(self.settings)
        self._vector_db = load_vector_store(self.settings.faiss_dir, embedding_model=embedding_model)
        self._parent_map = load_parent_docs(self.settings.faiss_dir)
        return self._vector_db, self._parent_map or {}

    def _load_runner(self):
        if self._runner is not None:
            return self._runner
        vector_db, parent_map = self._load_vector_store()

        ensure_vectordb_path()
        from bench.runner import HeadlessRagRunner
        self._runner = HeadlessRagRunner(
            llm=None,
            reranker=None,
            vector_db=vector_db,
            parent_map=parent_map,
            retrieval_mode=self.settings.retrieval_mode,
            retriever_profile=self.settings.retriever_profile,
        )
        return self._runner

    def _rewrite(self, question: str) -> dict[str, Any]:
        qtype = _classify_question(question)
        params = dict(RERANK_BY_TYPE.get(qtype) or RERANK_BY_TYPE["descriptive"])
        rewritten_query = question
        company_filter = ""
        try:
            raw = self.chat_client.complete_prompt(
                QUERY_REWRITE_PROMPT.format(question=question),
                system="JSON만 출력하는 검색 질의 재작성기입니다.",
                temperature=0.0,
                top_p=1.0,
                max_tokens=256,
            )
            rewritten_query, company_filter = _parse_rewrite(raw, question)
        except Exception:
            pass

        parent_map = self._parent_map or {}
        if company_filter and parent_map:
            known = {
                str((doc.metadata or {}).get("company", "")).strip().lower()
                for doc in parent_map.values()
                if str((doc.metadata or {}).get("company", "")).strip()
            }
            cf = company_filter.lower()
            if cf not in known:
                matched = next((c for c in sorted(known, key=len, reverse=True) if cf in c or c in cf), "")
                company_filter = matched or company_filter

        return {
            **params,
            "question_type": qtype,
            "rewritten_query": rewritten_query,
            "company_filter": company_filter,
            "original_question": question,
        }

    def _load_reranker(self):
        if self._reranker is not None:
            return self._reranker
        if self._reranker_failed:
            return None
        try:
            ensure_vectordb_path()
            from bench.runner import _load_reranker_uncached

            self._reranker = _load_reranker_uncached(self.settings.reranker_model)
            return self._reranker
        except Exception:
            self._reranker_failed = True
            return None

    def retrieve(self, question: str) -> tuple[list[Any], dict[str, Any]]:
        runner = self._load_runner()
        rw = self._rewrite(question)
        try:
            docs = runner.retrieve_only(
                question,
                k=rw["k"],
                fetch_k=rw["fetch_k"],
                company_filter=rw["company_filter"],
                question_type=rw["question_type"],
                use_year_filter=True,
            )
            if rw["rewritten_query"] and rw["rewritten_query"] != question:
                rewritten_docs = runner.retrieve_only(
                    rw["rewritten_query"],
                    k=rw["k"],
                    fetch_k=rw["fetch_k"],
                    company_filter=rw["company_filter"],
                    question_type=rw["question_type"],
                    use_year_filter=True,
                )
                docs = runner._merge_docs(docs, rewritten_docs)
        except Exception:
            docs = []

        if not docs:
            return [], rw

        # BM25 relaxes empty buckets. Do not cite known mismatches after merging.
        from bench.runner import _detect_years, _metadata_year_match
        from vector_store import _matches_company

        current = question.rsplit("\n현재 질문: ", 1)[-1]
        years = _detect_years(current) or _detect_years(question)
        candidates = []
        for doc in docs:
            meta = dict(doc.metadata or {})
            if rw["company_filter"] and not _matches_company(meta, rw["company_filter"]):
                continue
            if years and not meta.get("years"):
                meta["years"] = _detect_years(doc.page_content or "")
            if _metadata_year_match(meta, years):
                candidates.append(doc)
        docs = candidates
        if not docs:
            return [], rw

        reranker = self._load_reranker()
        if reranker is None:
            return docs[: rw["max_keep"]], rw

        try:
            from data_processor import rerank_documents

            ranked = rerank_documents(
                question,
                docs,
                reranker,
                score_threshold=rw["score_threshold"],
                min_keep=rw["min_keep"],
                max_keep=rw["max_keep"],
                return_scores=True,
            )
            preserved = runner._preserve_retriever_heads(ranked, docs[: rw["min_keep"]], keep=rw["min_keep"])
            return [doc for _, doc in preserved[: rw["max_keep"]]], rw
        except Exception:
            return docs[: rw["max_keep"]], rw


def format_sources(docs: list[Any], limit: int = 6) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for doc in docs[:limit]:
        meta = doc.metadata or {}
        source = meta.get("file_name") or Path(str(meta.get("source", "unknown"))).name
        sources.append(
            {
                "file": str(source),
                "page": meta.get("page", "?"),
                "content": (doc.page_content or "").strip()[:700],
            }
        )
    return sources
