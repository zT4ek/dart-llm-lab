"""
관리자용 PDF ingest 페이지.

업로드된 PDF를 lico의 parent-child 파이프라인으로 처리해 FAISS에 추가/생성한다.
SHA256 dedup, 회사 자동 추론, parent_docs.json 갱신을 모두 포함.
"""

import gc
import hashlib
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path

import config
import streamlit as st
import torch
from pdf_extractor import extract_documents_from_pdf
from vector_store import (
    add_documents_to_store,
    build_vector_store,
    load_vector_store,
)

st.set_page_config(page_title="관리자용 DB 빌더")

INGESTED_FILES_REGISTRY = "ingested_files.json"


def _free_gpu_memory():
    for key in list(st.session_state.keys()):
        if key in ["rag_runnable", "rag_ready", "init_error"]:
            del st.session_state[key]

    st.cache_resource.clear()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _compute_file_sha256(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def _load_registry(persist_dir: Path) -> dict:
    path = persist_dir / INGESTED_FILES_REGISTRY
    if not path.exists():
        return {"items": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            return data
    except Exception:
        pass
    return {"items": []}


def _save_registry(persist_dir: Path, registry: dict) -> None:
    persist_dir.mkdir(parents=True, exist_ok=True)
    path = persist_dir / INGESTED_FILES_REGISTRY
    path.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _is_already_ingested(registry: dict, file_hash: str) -> bool:
    return any(item.get("sha256") == file_hash for item in registry.get("items", []))


def _infer_company_from_filename(filename: str) -> str:
    """파일명 앞 토큰을 회사 식별자로 사용."""
    stem = Path(filename).stem.strip().lower()
    if not stem:
        return ""
    token = re.split(r"[_\-\s]+", stem)[0].strip()
    return token


def _tag_documents(docs, *, company: str, file_hash: str) -> None:
    for doc in docs:
        meta = dict(doc.metadata or {})
        meta["company"] = company
        meta["source_file_sha256"] = file_hash
        doc.metadata = meta


if "rag_runnable" in st.session_state:
    _free_gpu_memory()

st.title("관리자용 문서 DB 빌더 (Parent-Child)")
st.info(f"임베딩 모델: {config.DEFAULT_EMBEDDING_MODEL_ID}")
st.info(f"DB 저장 경로: {config.FAISS_INDEX_PATH}")
st.caption(
    "PDF만 지원합니다. opendataloader-pdf로 추출 → parent/child 청킹 → FAISS에 추가합니다. "
    "SHA256 기반 중복 제거가 자동으로 적용됩니다."
)

uploaded_files = st.file_uploader(
    "PDF 파일을 업로드하세요",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files and st.button("문서 처리 및 DB에 추가"):
    persist_dir = Path(config.FAISS_INDEX_PATH)
    pdf_output_dir = Path(config.PDF_OUTPUT_DIR)
    pdf_output_dir.mkdir(parents=True, exist_ok=True)

    registry = _load_registry(persist_dir)

    with st.spinner("PDF 추출 → 청킹 → 임베딩 → FAISS 저장 (시간이 걸립니다)..."):
        all_docs = []
        ingested_meta = []

        for uploaded_file in uploaded_files:
            file_bytes = uploaded_file.getbuffer().tobytes()
            file_hash = _compute_file_sha256(file_bytes)

            if _is_already_ingested(registry, file_hash):
                st.warning(f"⏭️ 중복 감지 — 건너뜀: {uploaded_file.name}")
                continue

            company = _infer_company_from_filename(uploaded_file.name)

            # 임시 파일로 저장 (파일명을 보존하여 opendataloader 출력 JSON명도 보존)
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_pdf = Path(tmpdir) / uploaded_file.name
                tmp_pdf.write_bytes(file_bytes)

                try:
                    docs = extract_documents_from_pdf(
                        tmp_pdf,
                        output_dir=pdf_output_dir,
                        use_hybrid=True,
                    )
                except Exception as e:
                    st.error(f"❌ {uploaded_file.name} 추출 실패: {e}")
                    continue

            _tag_documents(docs, company=company, file_hash=file_hash)
            all_docs.extend(docs)
            ingested_meta.append(
                {
                    "sha256": file_hash,
                    "source": uploaded_file.name,
                    "company": company,
                    "year": "",
                    "report_type": "",
                    "ingested_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
            st.write(f"✅ {uploaded_file.name}: {len(docs)}개 청크 추출 (회사: {company})")

        if not all_docs:
            st.warning("처리할 새 문서가 없습니다.")
            st.stop()

        st.write(f"전체 추출 청크: {len(all_docs)}개. FAISS 빌드/추가 중...")

        existing_index = (persist_dir / "index.faiss").exists()
        if existing_index:
            vs = load_vector_store(
                persist_dir=persist_dir,
                embedding_model=config.DEFAULT_EMBEDDING_MODEL_ID,
            )
            add_documents_to_store(
                vs,
                all_docs,
                persist_dir=persist_dir,
                embedding_model=config.DEFAULT_EMBEDDING_MODEL_ID,
            )
        else:
            build_vector_store(
                all_docs,
                persist_dir=persist_dir,
                embedding_model=config.DEFAULT_EMBEDDING_MODEL_ID,
            )

        registry["items"].extend(ingested_meta)
        _save_registry(persist_dir, registry)

        st.success(
            f"DB 갱신 완료. 새로 추가된 PDF {len(ingested_meta)}개, 청크 {len(all_docs)}개."
        )
        st.write("이제 메인 채팅 페이지로 돌아가 시스템을 다시 불러오세요.")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

st.divider()
st.subheader("현재 DB 상태")
persist_dir = Path(config.FAISS_INDEX_PATH)
files = list(persist_dir.iterdir()) if persist_dir.exists() else []
if files:
    st.success("구축된 DB 데이터가 존재합니다.")
    st.json([f.name for f in files])

    registry = _load_registry(persist_dir)
    items = registry.get("items", [])
    if items:
        st.markdown(f"**Ingest된 PDF: {len(items)}개**")
        st.json(items[-10:])  # 최근 10개만 표시
else:
    st.warning("구축된 DB 데이터가 없습니다. 먼저 PDF를 업로드해주세요.")
