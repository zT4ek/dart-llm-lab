from __future__ import annotations

from rag_core import RagService


_SERVICE: RagService | None = None


def _get_service() -> RagService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = RagService()
    return _SERVICE


def process_and_embed_pdfs(uploaded_files) -> bool:
    """Extract uploaded PDFs, dedupe by SHA256, and persist them into FAISS."""
    return _get_service().process_and_embed_pdfs(uploaded_files)


def is_database_ready() -> bool:
    """Return True when a persisted FAISS DB is available for queries."""
    return _get_service().is_database_ready()


def query_rag_chain(query: str, chat_history: list[dict]) -> dict:
    """Run retrieval + vLLM generation and keep the Streamlit-facing schema stable."""
    return _get_service().query(query, chat_history)
