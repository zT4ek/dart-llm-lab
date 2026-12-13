from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
# Vendored copy of the vectordb engine modules (vector_store, pdf_extractor,
# data_processor, bench.runner, ...). Keeps this package self-contained.
VENDOR_ROOT = PACKAGE_ROOT / "_vendor"
# Optional local model cache. Falls back to downloading from HF when absent,
# so it is not required for the code to run independently.
VECTORDB_ROOT = Path(os.getenv("VECTORDB_ROOT", str(VENDOR_ROOT))).resolve()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _default_faiss_dir() -> Path:
    return PROJECT_ROOT / "faiss_db_store"


@dataclass(frozen=True)
class RagSettings:
    vllm_base_url: str = os.getenv("VLLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    vllm_model: str = os.getenv("VLLM_MODEL", "qwen3.5:27b")
    vllm_api_key: str = os.getenv("VLLM_API_KEY", "EMPTY")
    request_timeout: float = _env_float("VLLM_TIMEOUT", 120.0)

    embedding_model: str = os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    reranker_model: str = os.getenv("RERANKER_MODEL", "Qwen/Qwen3-Reranker-4B")
    faiss_dir: Path = Path(os.getenv("RAG_FAISS_DIR", str(_default_faiss_dir()))).resolve()
    ingest_tmp_dir: Path = Path(os.getenv("RAG_INGEST_TMP_DIR", str(PROJECT_ROOT / ".rag_tmp"))).resolve()
    pdf_output_dir: Path = Path(os.getenv("RAG_PDF_OUTPUT_DIR", str(PROJECT_ROOT / "pdf_output"))).resolve()

    max_tokens: int = _env_int("RAG_MAX_TOKENS", 8192)
    temperature: float = _env_float("RAG_TEMPERATURE", 0.1)
    top_p: float = _env_float("RAG_TOP_P", 0.9)
    repetition_penalty: float = _env_float("RAG_REPETITION_PENALTY", 1.1)

    chunk_size: int = _env_int("RAG_CHUNK_SIZE", 800)
    chunk_overlap: int = _env_int("RAG_CHUNK_OVERLAP", 100)
    retrieval_mode: str = os.getenv("RAG_RETRIEVAL_MODE", "hybrid_hierarchical")
    retriever_profile: str = os.getenv("RAG_RETRIEVER_PROFILE", "stable")
    use_hybrid_pdf: bool = os.getenv("RAG_USE_HYBRID_PDF", "0").strip().lower() not in {"0", "false", "no"}


def load_settings() -> RagSettings:
    return RagSettings()


def resolve_embedding_model(settings: RagSettings) -> str:
    """Prefer the local vectordb model cache when the default Qwen id is requested."""
    requested = settings.embedding_model
    if requested == "Qwen/Qwen3-Embedding-0.6B":
        local = VECTORDB_ROOT / "models" / "Qwen3-Embedding-0.6B"
        if (local / "config.json").exists():
            return str(local)
    return requested
