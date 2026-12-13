"""
추출된 Document를 청킹 → 임베딩 → FAISS 저장
재무제표 표(table)는 분할하지 않고 그대로 보존합니다.
"""

import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from huggingface_hub import snapshot_download
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from chunking_config import ChunkingConfig, default_config


# ---------------------------------------------------------------------------
# 1. 임베딩 모델
# ---------------------------------------------------------------------------

QWEN_EMBEDDING_REPO_ID = "Qwen/Qwen3-Embedding-0.6B"
QWEN_EMBEDDING_LOCAL_DIR = Path("models") / "Qwen3-Embedding-0.6B"
DEFAULT_EMBEDDING_MODEL = str(QWEN_EMBEDDING_LOCAL_DIR)
PARENT_DOCS_FILE = "parent_docs.json"

# Optional cross-language aliases. Generic legal suffix handling is kept in
# _normalize_company_key so the matcher also works for unseen companies.
_COMPANY_ALIASES = {
    "samsung": {
        "samsung",
        "samsung electronics",
        "samsung electronics co ltd",
        "삼성전자",
        "삼성전자주식회사",
    },
    "삼성전자": {
        "samsung",
        "samsung electronics",
        "samsung electronics co ltd",
        "삼성전자",
        "삼성전자주식회사",
    },
    "sk하이닉스": {
        "sk하이닉스",
        "에스케이하이닉스",
        "sk hynix",
        "skhynix",
    },
    "현대자동차": {
        "현대자동차",
        "현대자동차주식회사",
        "hyundai",
        "hyundai motor",
        "hyundai motor company",
    },
    "한화에어로스페이스": {
        "한화에어로스페이스",
        "한화에어로스페이스주식회사",
        "hanwha aerospace",
        "hanwha aerospace co ltd",
    },
}

_COMPANY_LEGAL_WORD_RE = re.compile(
    r"\b(?:co|corp|corporation|company|inc|ltd|limited|holdings?)\b\.?",
    re.IGNORECASE,
)


def _normalize_company_key(text: str) -> str:
    value = unicodedata.normalize("NFC", text or "").strip().lower()
    value = value.replace("㈜", "주식회사")
    for marker in ("(주)", "（주）", "주식회사"):
        value = value.replace(marker, "")
    value = _COMPANY_LEGAL_WORD_RE.sub("", value)
    return re.sub(r"[^0-9a-z가-힣]+", "", value)


def _company_name_variants(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFC", text or "").strip().lower()
    compact = _normalize_company_key(normalized)
    variants = {normalized}
    if compact:
        variants.update(
            {
                compact,
                f"{compact}주식회사",
                f"{compact} 주식회사",
                f"{compact} co ltd",
                f"{compact} co., ltd.",
            }
        )
    return {v for v in variants if v}


def _company_alias_candidates(company_filter: str) -> set[str]:
    """회사 필터 하나에서 source/company 매칭과 query stopword에 쓸 alias 집합을 만든다."""
    cf = unicodedata.normalize("NFC", company_filter or "").strip().lower()
    if not cf:
        return set()

    aliases = _company_name_variants(cf)
    cf_key = _normalize_company_key(cf)
    for key, values in _COMPANY_ALIASES.items():
        known = {_normalize_company_key(key), *(_normalize_company_key(v) for v in values)}
        if cf_key in known or any(cf_key in item or item in cf_key for item in known):
            for value in values:
                aliases.update(_company_name_variants(value))
    return {unicodedata.normalize("NFC", alias).strip().lower() for alias in aliases if alias}


def _resolve_torch_device() -> str:
    """현재 환경에서 사용 가능한 최적 디바이스(cuda/mps/cpu)를 선택합니다."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _is_cuda_oom_error(exc: Exception) -> bool:
    """예외 메시지 기반으로 CUDA OOM 여부를 판별합니다."""
    msg = str(exc).lower()
    return (
        "cuda out of memory" in msg
        or "outofmemoryerror" in msg
        or "cublas_status_alloc_failed" in msg
    )


def _clear_torch_cuda_cache() -> None:
    """CUDA 캐시를 정리해 메모리 단편화 영향을 줄입니다."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _matches_company(metadata: dict, company_filter: str) -> bool:
    """
    metadata의 `company`를 우선 매칭하고, 태그가 없는 기존 인덱스는
    `source` 경로 substring으로 폴백합니다.

    한글 NFC/NFD 정규화 일치: pdf_extractor가 출력하는 `source` 경로는
    파일시스템에서 읽어온 NFD(자모 분리) 형태고, 골든셋의 `company`는
    NFC(완성형). 정규화 없이 substring 비교하면 한글이 100% 빗나가서
    Stage A 회사별 retrieval recall이 0으로 깎인다.
    `company` 메타가 placeholder('?', '', 'unknown')일 때도 source fallback
    을 타도록 한다 — 현 extractor가 회사 태그를 채우지 않는 케이스 대비.
    """
    if not company_filter:
        return True
    aliases = _company_alias_candidates(company_filter)
    if not aliases:
        return True
    alias_keys = {_normalize_company_key(alias) for alias in aliases}
    alias_keys.discard("")
    company_value = metadata.get("company")
    company_raw = "" if company_value is None else str(company_value)
    company = unicodedata.normalize("NFC", company_raw).strip().lower()
    if company and company not in {"?", "unknown", "none", "null"}:
        company_key = _normalize_company_key(company)
        if company_key:
            return any(
                company_key == alias_key
                or (len(alias_key) >= 3 and (company_key in alias_key or alias_key in company_key))
                for alias_key in alias_keys
            )
    src = unicodedata.normalize("NFC", str(metadata.get("source", ""))).lower()
    src_key = _normalize_company_key(src)
    for alias in aliases:
        alias_key = _normalize_company_key(alias)
        if alias in src or (alias_key and alias_key in src_key):
            return True
    return False


def ensure_qwen_embedding_model(local_dir: Path = QWEN_EMBEDDING_LOCAL_DIR) -> Path:
    """Qwen 임베딩 모델이 로컬에 없으면 현재 프로젝트 폴더 아래에 다운로드합니다."""
    if (local_dir / "config.json").exists():
        return local_dir

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[임베딩] 모델 다운로드: {QWEN_EMBEDDING_REPO_ID} -> {local_dir}")
    snapshot_download(repo_id=QWEN_EMBEDDING_REPO_ID, local_dir=str(local_dir))
    return local_dir


def build_embeddings(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str | None = None,
    batch_size: int | None = None,
):
    """
    기본값은 로컬 Qwen 임베딩 모델을 사용하며, 없으면 자동 다운로드합니다.
    model_name에 Hugging Face repo id를 넣으면 해당 모델 이름을 그대로 사용합니다.
    """
    if model_name == DEFAULT_EMBEDDING_MODEL:
        model_name = str(ensure_qwen_embedding_model())

    configured_device = device or os.getenv("EMBEDDING_DEVICE", "").strip().lower() or _resolve_torch_device()
    if batch_size is None:
        env_batch = os.getenv("EMBEDDING_BATCH_SIZE", "").strip()
        if env_batch.isdigit():
            batch_size = max(1, int(env_batch))
        else:
            batch_size = 8 if configured_device == "cuda" else 32

    encode_kwargs: dict[str, Any] = {"normalize_embeddings": True, "batch_size": batch_size}

    print(f"[임베딩] device={configured_device}, batch_size={batch_size}")

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": configured_device},
        encode_kwargs=encode_kwargs,
    )


# ---------------------------------------------------------------------------
# 2. 청킹 전략
# ---------------------------------------------------------------------------

def split_documents(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    *,
    config: ChunkingConfig | None = None,
) -> list[Document]:
    """
    표(table) 청크는 분할하지 않고 보존합니다.
    나머지 텍스트 청크는 RecursiveCharacterTextSplitter로 분할합니다.
    """
    cfg = config if config is not None else default_config()
    table_docs = [d for d in documents if d.metadata.get("element_type") == "table"]
    text_docs  = [d for d in documents if d.metadata.get("element_type") != "table"]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )
    split_text = splitter.split_documents(text_docs)

    # 매우 긴 표는 임베딩 메모리 폭주를 막기 위해 안전 분할합니다.
    max_table_chars = cfg.table_max_chars
    safe_table_docs: list[Document] = []
    for table in table_docs:
        if len(table.page_content) <= max_table_chars:
            safe_table_docs.append(table)
            continue

        table_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_table_chars,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""],
        )
        parts = table_splitter.split_documents([table])
        for idx, part in enumerate(parts, 1):
            part.metadata = dict(part.metadata)
            part.metadata["table_part"] = idx
            part.metadata["table_parts"] = len(parts)
        safe_table_docs.extend(parts)

    all_chunks = split_text + safe_table_docs
    print(
        f"[청킹] 텍스트 {len(text_docs)}개 → {len(split_text)}청크 | "
        f"표 {len(table_docs)}개(안전 분할 후 {len(safe_table_docs)}개) | 합계 {len(all_chunks)}개"
    )
    return all_chunks


def _build_parent_child_documents(
    documents: list[Document],
    parent_chunk_size: int = 1600,
    parent_chunk_overlap: int = 200,
    child_chunk_size: int = 500,
    child_chunk_overlap: int = 80,
    *,
    config: ChunkingConfig | None = None,
) -> tuple[list[Document], list[Document]]:
    """문서를 parent/child 계층으로 분할해 반환합니다."""
    # cfg는 향후 토글(예: text_splitter == "flat") 분기 자리 확보용으로 받아둠.
    # 이번 PR에서는 분기를 추가하지 않으므로 직접 참조하지 않는다.
    _ = config if config is not None else default_config()
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=parent_chunk_overlap,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=child_chunk_overlap,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )

    parent_docs: list[Document] = []
    child_docs: list[Document] = []

    # 텍스트는 페이지/섹션 단위로 먼저 묶어 parent 문맥을 키웁니다.
    grouped_text: dict[tuple[str, Any, str, str], dict[str, Any]] = {}
    table_docs: list[Document] = []

    for src_doc in documents:
        meta = dict(src_doc.metadata or {})
        if meta.get("element_type") == "table":
            table_docs.append(src_doc)
            continue

        key = (
            str(meta.get("source", "")),
            meta.get("page"),
            str(meta.get("section", "")),
            str(meta.get("heading_path", "")),
        )
        bucket = grouped_text.get(key)
        if bucket is None:
            grouped_text[key] = {
                "metadata": meta,
                "contents": [src_doc.page_content],
            }
        else:
            bucket["contents"].append(src_doc.page_content)

    parent_sources: list[Document] = []
    for item in grouped_text.values():
        merged = "\n\n".join(item["contents"])
        parent_sources.append(
            Document(page_content=merged, metadata=dict(item["metadata"]))
        )
    parent_sources.extend(table_docs)

    for src_doc in parent_sources:
        element_type = (src_doc.metadata or {}).get("element_type")
        parent_parts = [src_doc] if element_type == "table" else parent_splitter.split_documents([src_doc])

        for p_idx, parent_part in enumerate(parent_parts, 1):
            _src = (src_doc.metadata or {}).get("source", "")
            _page = (src_doc.metadata or {}).get("page", "")
            _seed = f"{_src}:{_page}:{p_idx}".encode()
            parent_id = f"parent-{hashlib.sha256(_seed).hexdigest()[:24]}"

            parent_meta = dict(parent_part.metadata or {})
            parent_meta["parent_id"] = parent_id
            parent_meta["parent_idx"] = p_idx
            parent_doc = Document(page_content=parent_part.page_content, metadata=parent_meta)
            parent_docs.append(parent_doc)

            if element_type == "table":
                child_parts = [parent_part]
            else:
                child_parts = child_splitter.split_documents([parent_part])

            for c_idx, child_part in enumerate(child_parts, 1):
                child_meta = dict(child_part.metadata or {})
                child_meta["parent_id"] = parent_id
                child_meta["child_idx"] = c_idx
                child_doc = Document(page_content=child_part.page_content, metadata=child_meta)
                child_docs.append(child_doc)

    return parent_docs, child_docs


def _save_parent_docs(
    parent_docs: list[Document],
    persist_dir: Path,
) -> None:
    serialized = [
        {
            "page_content": doc.page_content,
            "metadata": doc.metadata or {},
        }
        for doc in parent_docs
    ]
    (persist_dir / PARENT_DOCS_FILE).write_text(
        json.dumps(serialized, ensure_ascii=False),
        encoding="utf-8",
    )


def load_parent_docs(
    persist_dir: str | Path,
) -> dict[str, Document]:
    """저장된 parent 문서를 로드해 parent_id -> Document 매핑으로 반환합니다."""
    persist_dir = Path(persist_dir)
    parent_path = persist_dir / PARENT_DOCS_FILE
    if not parent_path.exists():
        return {}

    raw = json.loads(parent_path.read_text(encoding="utf-8"))
    parent_docs_map: dict[str, Document] = {}
    for item in raw:
        doc = Document(
            page_content=item.get("page_content", ""),
            metadata=item.get("metadata", {}) or {},
        )
        parent_id = doc.metadata.get("parent_id")
        if parent_id:
            parent_docs_map[parent_id] = doc
    return parent_docs_map


def retrieve_parent_documents(
    vector_store: FAISS,
    parent_docs_map: dict[str, Document],
    query: str,
    k: int,
    fetch_k: int,
    lambda_mult: float = 0.7,
    filter: Any = None,
    *,
    config: ChunkingConfig | None = None,
) -> list[Document]:
    """
    child 청크로 검색한 뒤 parent 문맥으로 확장해 반환합니다.
    parent 매핑이 비어 있으면 child 검색 결과를 그대로 반환합니다.

    filter : FAISS MMR 검색의 metadata 필터(callable 또는 dict).
    """
    # cfg는 향후 토글(use_parent_expansion 등) 분기 자리 확보용으로 받아둠.
    _ = config if config is not None else default_config()
    mmr_kwargs: dict[str, Any] = {
        "k": k,
        "fetch_k": fetch_k,
        "lambda_mult": lambda_mult,
    }
    if filter is not None:
        mmr_kwargs["filter"] = filter

    child_hits = vector_store.max_marginal_relevance_search(query, **mmr_kwargs)

    if not parent_docs_map:
        return child_hits

    results: list[Document] = []
    seen_keys: set = set()
    for child in child_hits:
        meta = child.metadata or {}
        parent_id = meta.get("parent_id")
        if parent_id:
            if parent_id in seen_keys:
                continue
            seen_keys.add(parent_id)
            parent_doc = parent_docs_map.get(parent_id)
            results.append(parent_doc if parent_doc is not None else child)
            continue

        # parent_id가 없는 (구) 인덱스 호환: (source, page, child_idx) 튜플로 dedup
        key = (
            meta.get("source", ""),
            meta.get("page"),
            meta.get("child_idx") or meta.get("table_chunk_index") or 0,
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        results.append(child)

    return results


# ---------------------------------------------------------------------------
# 3. FAISS 저장 / 로드
# ---------------------------------------------------------------------------

def build_vector_store(
    documents: list[Document],
    persist_dir: str | Path = "faiss_db",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    *,
    config: ChunkingConfig | None = None,
) -> FAISS:
    """
    Document 리스트를 받아 청킹 후 FAISS에 저장합니다.

    Parameters
    ----------
    documents       : dart_pdf_extractor로 추출한 Document 리스트
    persist_dir     : FAISS 저장 경로 (재실행 시 재사용)
    embedding_model : 로컬 경로 또는 HuggingFace 임베딩 모델 이름
    chunk_size      : 텍스트 청크 최대 글자 수
    chunk_overlap   : 청크 간 중복 글자 수
    config          : 청킹 토글. None이면 default_config() 사용 (기존 동작 동일)

    Returns
    -------
    검색 가능한 FAISS 인스턴스
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap({chunk_overlap}) >= chunk_size({chunk_size}). "
            "splitter가 무한 루프에 빠질 수 있어 빌드를 중단합니다."
        )

    cfg = config if config is not None else default_config()
    persist_dir = Path(persist_dir)

    parent_docs, child_docs = _build_parent_child_documents(
        documents,
        parent_chunk_size=max(chunk_size * 2, 1200),
        parent_chunk_overlap=max(chunk_overlap * 2, 120),
        child_chunk_size=chunk_size,
        child_chunk_overlap=chunk_overlap,
        config=cfg,
    )
    preferred_device = os.getenv("EMBEDDING_DEVICE", "").strip().lower() or _resolve_torch_device()
    embeddings = build_embeddings(embedding_model, device=preferred_device)

    try:
        vector_store = FAISS.from_documents(
            documents=child_docs,
            embedding=embeddings,
        )
    except Exception as e:
        if preferred_device == "cuda" and _is_cuda_oom_error(e):
            print("[경고] 임베딩 중 CUDA OOM 발생. CPU 임베딩으로 자동 재시도합니다.")
            _clear_torch_cuda_cache()
            embeddings = build_embeddings(embedding_model, device="cpu", batch_size=16)
            vector_store = FAISS.from_documents(
                documents=child_docs,
                embedding=embeddings,
            )
        else:
            raise

    persist_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(persist_dir))
    _save_parent_docs(parent_docs, persist_dir)
    print(
        f"[저장 완료] FAISS: {persist_dir} "
        f"(parent {len(parent_docs)}개 / child {len(child_docs)}개)"
    )
    return vector_store


def load_vector_store(
    persist_dir: str | Path = "faiss_db",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    device: str | None = None,
) -> FAISS:
    """기존 FAISS 인덱스를 로드합니다."""
    persist_dir = Path(persist_dir)
    if not persist_dir.exists():
        raise FileNotFoundError(f"FAISS 경로가 없습니다: {persist_dir}")

    embeddings = build_embeddings(embedding_model, device=device)
    return FAISS.load_local(
        folder_path=str(persist_dir),
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )


def add_documents_to_store(
    vector_store: FAISS,
    documents: list[Document],
    persist_dir: str | Path,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    *,
    config: ChunkingConfig | None = None,
) -> tuple[FAISS, dict[str, Document]]:
    """기존 parent-child 벡터 스토어에 문서를 추가하고 parent 매핑을 갱신합니다."""
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap({chunk_overlap}) >= chunk_size({chunk_size}). "
            "splitter가 무한 루프에 빠질 수 있어 추가를 중단합니다."
        )

    cfg = config if config is not None else default_config()
    persist_dir = Path(persist_dir)
    existing_parent_map = load_parent_docs(persist_dir)

    parent_docs, child_docs = _build_parent_child_documents(
        documents,
        parent_chunk_size=max(chunk_size * 2, 1200),
        parent_chunk_overlap=max(chunk_overlap * 2, 120),
        child_chunk_size=chunk_size,
        child_chunk_overlap=chunk_overlap,
        config=cfg,
    )
    # 성공적으로 임베딩된 child만 추적해 parent_map과 동기화한다.
    # 부분 실패 시 인덱스와 parent_map이 어긋나면 다음 검색이 오염되므로
    # 성공 분량까지만 디스크에 영구화한다.
    try:
        vector_store.add_documents(child_docs)
        added_children = list(child_docs)
    except Exception as e:
        if not _is_cuda_oom_error(e):
            raise
        print("[경고] 추가 임베딩 중 CUDA OOM 발생. 디스크에서 재로드 후 CPU 배치 재시도합니다.")
        _clear_torch_cuda_cache()
        vector_store = load_vector_store(
            persist_dir=persist_dir,
            embedding_model=embedding_model,
            device="cpu",
        )
        batch_size = 32
        added_children = []
        for i in range(0, len(child_docs), batch_size):
            batch = child_docs[i : i + batch_size]
            try:
                vector_store.add_documents(batch)
                added_children.extend(batch)
            except Exception as batch_e:
                print(f"[경고] 배치 {i // batch_size + 1} 추가 실패: {batch_e}")
                if not added_children:
                    raise
                print(f"[경고] 성공한 {len(added_children)}개 청크까지만 보존하고 중단합니다.")
                break

    if not added_children:
        return vector_store, existing_parent_map

    vector_store.save_local(str(persist_dir))

    added_parent_ids = {
        (c.metadata or {}).get("parent_id") for c in added_children
    }
    added_parent_ids.discard(None)

    for doc in parent_docs:
        parent_id = (doc.metadata or {}).get("parent_id")
        if parent_id and parent_id in added_parent_ids:
            existing_parent_map[parent_id] = doc

    _save_parent_docs(list(existing_parent_map.values()), persist_dir)
    return vector_store, existing_parent_map


# ---------------------------------------------------------------------------
# 4. 검색 유틸
# ---------------------------------------------------------------------------

SearchMode = Literal["similarity", "mmr"]


def search(
    vector_store: FAISS,
    query: str,
    k: int = 5,
    mode: SearchMode = "mmr",
    filter_table_only: bool = False,
    company_filter: str = "",
    *,
    config: ChunkingConfig | None = None,
) -> list[Document]:
    """
    벡터 스토어에서 관련 청크를 검색합니다.

    Parameters
    ----------
    query            : 사용자 질문
    k                : 반환 청크 수
    mode             : "similarity" 또는 "mmr" (다양성 보장)
    filter_table_only: True면 재무제표 표만 검색
    company_filter   : 특정 문서를 걸러낼 필터 텍스트 (예: nexon)
    """
    # cfg는 향후 토글(retrieval, mmr_lambda) 분기 자리 확보용으로 받아둠.
    _ = config if config is not None else default_config()
    search_kwargs: dict = {"k": k}

    # 두 가지 필터를 Callable 하나로 통합
    def _complex_filter(metadata: dict) -> bool:
        if filter_table_only and metadata.get("element_type") != "table":
            return False
        if company_filter and not _matches_company(metadata, company_filter):
            return False
        return True

    if filter_table_only or company_filter:
        search_kwargs["filter"] = _complex_filter

    if mode == "mmr":
        return vector_store.max_marginal_relevance_search(
            query,
            fetch_k=k * 3,
            **search_kwargs,
        )
    return vector_store.similarity_search(query, **search_kwargs)

def enrich_with_page_tables(
    vector_store: FAISS,
    docs: list[Document],
    max_tables_per_page: int = 2,
    company_filter: str = "",
    *,
    config: ChunkingConfig | None = None,
) -> list[Document]:
    """
    검색 결과에 헤딩/텍스트 청크가 포함된 경우, 같은 페이지의 표 청크를 추가로 가져옵니다.
    """
    # cfg는 향후 토글(use_page_table_enrich) 분기 자리 확보용으로 받아둠.
    _ = config if config is not None else default_config()
    # 이미 포함된 페이지(표)와 헤딩/텍스트만 있는 페이지를 분리. None은 제외.
    existing_pages_with_tables: set[tuple[str, Any]] = set()
    for d in docs:
        if d.metadata.get("element_type") != "table":
            continue
        page = d.metadata.get("page")
        source = str(d.metadata.get("source", ""))
        if page is not None:
            existing_pages_with_tables.add((source, page))

    heading_pages: set[tuple[str, Any]] = set()
    for d in docs:
        if d.metadata.get("element_type") == "table":
            continue
        page = d.metadata.get("page")
        source = str(d.metadata.get("source", ""))
        key = (source, page)
        if page is None or key in existing_pages_with_tables:
            continue
        heading_pages.add(key)

    if not heading_pages:
        return docs

    docstore_dict: dict[str, Any] = getattr(getattr(vector_store, "docstore", None), "_dict", {})
    if not docstore_dict:
        return docs

    extra: list[Document] = []
    for source, page in heading_pages:
        found = 0
        for candidate in docstore_dict.values():
            if not isinstance(candidate, Document):
                continue
            meta = candidate.metadata or {}

            if company_filter and not _matches_company(meta, company_filter):
                continue

            if (
                str(meta.get("source", "")) == source
                and meta.get("page") == page
                and meta.get("element_type") == "table"
            ):
                extra.append(candidate)
                found += 1
                if found >= max_tables_per_page:
                    break

    return docs + extra


def format_sources(docs: list[Document]) -> str:
    """검색된 청크의 출처 정보를 포맷합니다."""
    lines = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata
        source = Path(meta.get("source", "unknown")).name
        page   = meta.get("page", "?")
        section = meta.get("section", "")
        elem_type = meta.get("element_type", "")
        tag = "[표]" if elem_type == "table" else ""
        lines.append(f"[{i}] {source} | p.{page} | {section} {tag}")
    return "\n".join(lines)
