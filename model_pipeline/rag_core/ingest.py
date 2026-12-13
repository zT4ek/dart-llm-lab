from __future__ import annotations

import hashlib
import json
import re
from tempfile import TemporaryDirectory
import sys
import unicodedata
from pathlib import Path
from typing import Any

from .settings import VENDOR_ROOT, RagSettings, resolve_embedding_model


INGESTED_FILES = "ingested_files.json"


def ensure_vectordb_path() -> None:
    """Put the vendored vectordb engine modules on sys.path for import."""
    root = str(VENDOR_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _safe_filename(name: str) -> str:
    value = unicodedata.normalize("NFC", Path(name or "uploaded.pdf").name)
    value = re.sub(r"[^0-9A-Za-z가-힣._() -]+", "_", value).strip()
    return value or "uploaded.pdf"


def _company_from_filename(filename: str) -> str:
    stem = Path(unicodedata.normalize("NFC", filename)).stem
    for marker in ("사업보고서", "분기보고서", "반기보고서", "감사보고서"):
        if marker in stem:
            stem = stem.split(marker, 1)[0]
    stem = re.sub(r"[_\-\s]*(20\d{2}|\(\d{4}\.\d{2}\.\d{2}\)).*$", "", stem)
    return stem.strip("_- ()") or Path(filename).stem


def _read_upload(uploaded: Any) -> bytes:
    if hasattr(uploaded, "getvalue"):
        return uploaded.getvalue()
    if hasattr(uploaded, "read"):
        pos = None
        try:
            pos = uploaded.tell()
        except Exception:
            pos = None
        data = uploaded.read()
        if pos is not None:
            try:
                uploaded.seek(pos)
            except Exception:
                pass
        return data
    if isinstance(uploaded, (bytes, bytearray)):
        return bytes(uploaded)
    raise TypeError(f"지원하지 않는 업로드 객체입니다: {type(uploaded)!r}")


def _registry_sha(item: dict[str, Any], fallback: str = "") -> str:
    return str(
        item.get("sha256")
        or item.get("source_file_sha256")
        or item.get("file_hash")
        or fallback
        or ""
    ).strip()


def _load_registry_payload(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _load_ingested(settings: RagSettings) -> dict[str, dict[str, Any]]:
    path = settings.faiss_dir / INGESTED_FILES
    if not path.exists():
        return {}

    raw = _load_registry_payload(path)
    records: dict[str, dict[str, Any]] = {}

    if isinstance(raw, dict) and isinstance(raw.get("items"), list):
        for item in raw["items"]:
            if not isinstance(item, dict):
                continue
            digest = _registry_sha(item)
            if digest:
                records[digest] = dict(item)
        return records

    if isinstance(raw, dict):
        for key, value in raw.items():
            if not isinstance(value, dict):
                continue
            item = dict(value)
            digest = _registry_sha(item, fallback=str(key))
            if digest:
                item.setdefault("sha256", digest)
                records[digest] = item
        return records

    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            digest = _registry_sha(item)
            if digest:
                records[digest] = dict(item)
    return records


def _save_ingested(settings: RagSettings, records: dict[str, dict[str, Any]]) -> None:
    settings.faiss_dir.mkdir(parents=True, exist_ok=True)
    path = settings.faiss_dir / INGESTED_FILES

    existing = _load_registry_payload(path) if path.exists() else None
    payload: dict[str, Any] = dict(existing) if isinstance(existing, dict) and isinstance(existing.get("items"), list) else {"items": []}

    merged: dict[str, dict[str, Any]] = {}
    for item in payload.get("items", []):
        if not isinstance(item, dict):
            continue
        digest = _registry_sha(item)
        if digest:
            merged[digest] = dict(item)

    for digest, record in records.items():
        item = dict(record)
        item.setdefault("sha256", digest)
        merged[digest] = item

    payload["items"] = list(merged.values())
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _has_faiss_index(settings: RagSettings) -> bool:
    return (settings.faiss_dir / "index.faiss").exists() and (settings.faiss_dir / "index.pkl").exists()


def process_uploads(uploaded_files: list[Any], settings: RagSettings) -> bool:
    ensure_vectordb_path()
    from bench.runner import _detect_years
    from pdf_extractor import extract_documents_from_pdf
    from vector_store import add_documents_to_store, build_vector_store, load_vector_store

    files = list(uploaded_files or [])
    if not files:
        return False

    settings.ingest_tmp_dir.mkdir(parents=True, exist_ok=True)
    settings.pdf_output_dir.mkdir(parents=True, exist_ok=True)
    settings.faiss_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=settings.ingest_tmp_dir) as workdir:
        ingested = _load_ingested(settings)
        docs = []
        pending_records: dict[str, dict[str, Any]] = {}

        for uploaded in files:
            original_name = _safe_filename(getattr(uploaded, "name", "uploaded.pdf"))
            data = _read_upload(uploaded)
            if not data:
                continue
            digest = hashlib.sha256(data).hexdigest()
            if digest in ingested or digest in pending_records:
                continue

            pdf_path = Path(workdir) / f"{digest[:16]}_{original_name}"
            pdf_path.write_bytes(data)
            file_docs = extract_documents_from_pdf(
                pdf_path,
                output_dir=settings.pdf_output_dir,
                use_hybrid=settings.use_hybrid_pdf,
            )
            if not file_docs:
                continue
            company = _company_from_filename(original_name)
            for doc in file_docs:
                meta = dict(doc.metadata or {})
                meta["source"] = str(pdf_path)
                meta["file_name"] = original_name
                meta.setdefault("company", company)
                meta.setdefault("years", _detect_years(doc.page_content))
                meta["sha256"] = digest
                doc.metadata = meta
            docs.extend(file_docs)
            pending_records[digest] = {
                "sha256": digest,
                "source": original_name,
                "file": original_name,
                "company": company,
                "doc_count": len(file_docs),
            }

        if not docs:
            return _has_faiss_index(settings)

        embedding_model = resolve_embedding_model(settings)
        if _has_faiss_index(settings):
            vector_db = load_vector_store(settings.faiss_dir, embedding_model=embedding_model)
            add_documents_to_store(
                vector_db,
                docs,
                settings.faiss_dir,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                embedding_model=embedding_model,
            )
        else:
            build_vector_store(
                docs,
                persist_dir=settings.faiss_dir,
                embedding_model=embedding_model,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )

        ingested.update(pending_records)
        _save_ingested(settings, ingested)
        return _has_faiss_index(settings)
