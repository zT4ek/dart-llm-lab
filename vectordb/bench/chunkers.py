"""
벤치마크용 청킹 함수 (통일 인터페이스).

모든 함수 시그니처는 동일하다:
    def chunk_*(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]

공통 규칙 (bench/README.md §4)
- 표(metadata.element_type == "table")는 모든 전략에서 분할하지 않고 그대로 통과시킨다.
- 입력 메타데이터(page/source/section/heading_path/company 등)는 보존한다.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

# vector_store / pdf_extractor를 import 하기 위해 프로젝트 루트를 path에 추가.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from vector_store import _build_parent_child_documents  # noqa: E402


# ---------------------------------------------------------------------------
# 헬퍼: 표 분리/병합 (5함수 공유)
# ---------------------------------------------------------------------------

def _split_tables(docs: list[Document]) -> tuple[list[Document], list[Document]]:
    """입력을 (텍스트, 표)로 분리한다. 표는 어떤 청커도 분할하지 않는다."""
    text_docs = [d for d in docs if d.metadata.get("element_type") != "table"]
    table_docs = [d for d in docs if d.metadata.get("element_type") == "table"]
    return text_docs, table_docs


def _pack_elements(
    text_docs: list[Document],
    target_size: int,
    *,
    group_keys: tuple[str, ...] = ("source", "page"),
) -> list[Document]:
    """추출된 element-단위 문서들을 target_size 까지 합쳐 더 큰 청크로 패킹.

    pdf_extractor 가 element 단위로 출력하면 heading/짧은 paragraph 같은 의미
    없는 짧은 문서가 다수 발생한다. RecursiveCharacterTextSplitter / 직접 슬라이싱
    chunker 들은 input 이 chunk_size 보다 작으면 그대로 통과시키므로 짧은 청크가
    그대로 임베딩 corpus 로 들어간다 (실측: median 80 자, 52% 가 100 자 이하).

    이 헬퍼는:
      - 같은 group_keys (source/page/heading_path) 의 인접 element 를 누적
      - target_size 초과 직전이면 flush, 다음 element 부터 새 청크 시작
      - group_keys 가 바뀌면 강제 flush (섹션/페이지 경계 보존)
      - 단일 element 가 target_size 보다 크면 그대로 둠 — 후속 split 은 caller 책임

    metadata 는 누적 청크의 *첫* element 것 사용.

    이 단계 이후에 RCTS / 슬라이싱을 적용하면 chunker 별 차이가 비로소 발휘된다.
    """
    out: list[Document] = []
    if not text_docs:
        return out

    cur_parts: list[str] = []
    cur_len = 0
    cur_meta: dict | None = None
    cur_key: tuple | None = None
    sep = "\n\n"

    def _flush():
        nonlocal cur_parts, cur_len, cur_meta, cur_key
        if cur_parts:
            out.append(Document(page_content=sep.join(cur_parts), metadata=dict(cur_meta or {})))
        cur_parts = []
        cur_len = 0
        cur_meta = None
        cur_key = None

    for d in text_docs:
        meta = d.metadata or {}
        text = (d.page_content or "").strip()
        if not text:
            continue
        key = tuple(meta.get(k) for k in group_keys)

        # 그룹 경계 변경 → flush
        if cur_key is not None and key != cur_key:
            _flush()

        # 추가 시 target_size 초과? (단, 빈 cur 에 첫 추가일 때는 항상 허용)
        added_len = len(text) + (len(sep) if cur_parts else 0)
        if cur_parts and cur_len + added_len > target_size:
            _flush()

        if cur_parts:
            cur_len += len(sep) + len(text)
        else:
            cur_len = len(text)
        cur_parts.append(text)
        if cur_meta is None:
            cur_meta = meta
        cur_key = key

    _flush()
    return out


# ---------------------------------------------------------------------------
# 1. chunk_current — parent-child 분할 후 child만 반환 (Stage A: 매핑 비활성)
# ---------------------------------------------------------------------------

def chunk_current(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """현재 메인 파이프라인 baseline. _build_parent_child_documents 호출 후 child만 반환."""
    # vector_store._build_parent_child_documents를 그대로 사용한다.
    # parent 크기는 vector_store.build_vector_store(L405-408)와 동일 규칙으로 child에서 유도.
    _, child_docs = _build_parent_child_documents(
        docs,
        parent_chunk_size=max(chunk_size * 2, 1200),
        parent_chunk_overlap=max(chunk_overlap * 2, 120),
        child_chunk_size=chunk_size,
        child_chunk_overlap=chunk_overlap,
    )
    return child_docs


# ---------------------------------------------------------------------------
# 2. chunk_section — heading_path 그룹화 + hard-cap (RCTS 없음)
# ---------------------------------------------------------------------------

def _hard_split(text: str, chunk_size: int) -> list[str]:
    """단순 슬라이싱. overlap 없음."""
    if len(text) <= chunk_size:
        return [text]
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def chunk_section(
    docs: list[Document], chunk_size: int, chunk_overlap: int  # noqa: ARG001
) -> list[Document]:
    """heading_path로 그룹화한 뒤 chunk_size 초과 시 hard split (overlap 무시)."""
    text_docs, table_docs = _split_tables(docs)

    # heading_path > section 순으로 fallback 키. 둘 다 비면 (source, page)로 분리해
    # 비섹션 텍스트가 한 청크에 뭉치지 않도록 한다.
    grouped: dict[tuple, list[Document]] = defaultdict(list)
    for d in text_docs:
        meta = d.metadata or {}
        key = (
            meta.get("heading_path") or meta.get("section") or "",
            meta.get("source", ""),
        )
        if not key[0]:
            # 섹션 정보 없음 → 페이지로 분리
            key = ("", meta.get("source", ""), meta.get("page"))
        grouped[key].append(d)

    result: list[Document] = []
    for group_docs in grouped.values():
        merged = "\n\n".join(d.page_content for d in group_docs)
        # 그룹의 첫 doc 메타를 base로 사용 (page/source/section/heading_path 등 보존).
        base_meta = dict(group_docs[0].metadata or {})
        for piece in _hard_split(merged, chunk_size):
            result.append(Document(page_content=piece, metadata=dict(base_meta)))

    result.extend(table_docs)
    return result


# ---------------------------------------------------------------------------
# 3. chunk_recursive — 순수 RCTS, 섹션 정보 무시
# ---------------------------------------------------------------------------

def chunk_recursive(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """element 단위 doc 을 chunk_size 까지 packing 후 RCTS 로 분할.

    RCTS 단독으로는 input doc 이 chunk_size 보다 짧으면 그대로 통과해 짧은
    paragraph/heading 이 임베딩 corpus 에 그대로 들어간다. _pack_elements 가
    인접 element 를 합쳐 의미 단위 청크를 만든 뒤, RCTS 가 chunk_size 초과분만
    구분자 우선순위로 추가 분할한다.
    """
    text_docs, table_docs = _split_tables(docs)
    packed = _pack_elements(text_docs, target_size=chunk_size)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(packed) + table_docs


def _context_header(meta: dict) -> str:
    """Dense embedding에 보탤 짧은 문맥 헤더.

    recall metric 오염을 피하려고 page/report_year 같은 숫자 metadata는 넣지 않는다.
    금융 문서는 같은 숫자/표현이 여러 섹션에 반복되므로 회사와 섹션명만 보강한다.
    """
    parts: list[str] = []
    company = str(meta.get("company") or "").strip()
    heading = str(meta.get("heading_path") or meta.get("section") or "").strip()
    if company and company not in {"?", "unknown", "None"}:
        parts.append(f"회사: {company}")
    if heading:
        parts.append(f"섹션: {heading}")
    return " | ".join(parts)


def _add_context_headers(docs: list[Document], *, table_only: bool = False) -> list[Document]:
    out: list[Document] = []
    for doc in docs:
        meta = dict(doc.metadata or {})
        if table_only and meta.get("element_type") != "table":
            out.append(doc)
            continue
        header = _context_header(meta)
        if not header:
            out.append(doc)
            continue
        meta["context_header"] = header
        out.append(Document(page_content=f"{header}\n\n{doc.page_content}", metadata=meta))
    return out


def chunk_recursive_context(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """recursive 청킹 결과에 짧은 금융 문맥 헤더를 붙인 dense-retrieval 실험."""
    return _add_context_headers(chunk_recursive(docs, chunk_size, chunk_overlap))


def chunk_recursive_table_context(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """표 청크에만 금융 문맥 헤더를 붙여 descriptive 회귀 위험을 줄인다."""
    return _add_context_headers(
        chunk_recursive(docs, chunk_size, chunk_overlap),
        table_only=True,
    )


# ---------------------------------------------------------------------------
# 4. chunk_fixed — 단순 고정 크기 슬라이싱 + overlap
# ---------------------------------------------------------------------------

def chunk_fixed(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """element packing 후 고정 크기 슬라이싱 + overlap (구분자 무시).

    packing 으로 의미 단위 청크를 만든 뒤, chunk_size 초과분만 글자 단위로
    잘라 overlap 적용. recursive 와 같은 packing 위에서 분할 방식만 다르므로
    실제로 두 chunker 가 다른 결과를 내게 된다 (이전엔 packing 부재로 동일했음).
    """
    text_docs, table_docs = _split_tables(docs)
    packed = _pack_elements(text_docs, target_size=chunk_size)
    step = max(1, chunk_size - chunk_overlap)
    result: list[Document] = []
    for d in packed:
        text = d.page_content
        if len(text) <= chunk_size:
            result.append(Document(page_content=text, metadata=dict(d.metadata or {})))
            continue
        for i in range(0, len(text), step):
            piece = text[i : i + chunk_size]
            if not piece:
                break
            result.append(Document(page_content=piece, metadata=dict(d.metadata or {})))
            if i + chunk_size >= len(text):
                break
    return result + table_docs


# ---------------------------------------------------------------------------
# 5. chunk_markdown — MarkdownHeaderTextSplitter (extractor 미선행 → fallback)
# ---------------------------------------------------------------------------

def chunk_markdown(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """element packing 후 markdown 헤더 prefix + MarkdownHeaderTextSplitter.

    [fallback] extractor에 markdown serializer가 없으므로 heading_path/heading_level
    메타로 page_content 앞에 '#'/'##'을 prepend한 뒤 MarkdownHeaderTextSplitter 적용.
    그 후 chunk_size 초과분은 RCTS로 추가 분할한다.

    packing 단계가 추가되어 같은 heading_path 의 인접 elements 가 먼저 합쳐지므로
    한 chunk 가 충분한 컨텍스트를 갖는다 (이전엔 element 단위로 짧게 처리됐음).
    """
    text_docs, table_docs = _split_tables(docs)
    packed = _pack_elements(text_docs, target_size=chunk_size)

    headers_to_split_on = [("#", "h1"), ("##", "h2"), ("###", "h3")]
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    rcts = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    result: list[Document] = []
    for d in packed:
        meta = d.metadata or {}
        # heading 자체인 청크는 '# heading' 형태로, 그 외에는 heading_path를 prefix로 단다.
        if meta.get("element_type") == "heading":
            level = max(1, min(int(meta.get("heading_level", 1) or 1), 3))
            md_text = f"{'#' * level} {d.page_content}"
        else:
            heading_path = str(meta.get("heading_path") or "").strip()
            if heading_path:
                # 'A > B > C' → '# A\n## B\n### C\n<content>'
                parts = [p.strip() for p in heading_path.split(">") if p.strip()][:3]
                prefix = "\n".join(
                    f"{'#' * (i + 1)} {p}" for i, p in enumerate(parts)
                )
                md_text = f"{prefix}\n\n{d.page_content}" if prefix else d.page_content
            else:
                md_text = d.page_content

        try:
            md_chunks = md_splitter.split_text(md_text)
        except Exception:
            md_chunks = [Document(page_content=md_text, metadata={})]

        for mc in md_chunks:
            new_meta = dict(meta)
            # MarkdownHeaderTextSplitter가 추출한 h1/h2/h3은 보조 정보로만 추가.
            for k, v in (mc.metadata or {}).items():
                new_meta.setdefault(k, v)
            doc = Document(page_content=mc.page_content, metadata=new_meta)
            # chunk_size 초과 시 RCTS로 추가 분할.
            if len(doc.page_content) > chunk_size:
                result.extend(rcts.split_documents([doc]))
            else:
                result.append(doc)

    return result + table_docs


# ---------------------------------------------------------------------------
# 디스패치 테이블
# ---------------------------------------------------------------------------

CHUNKERS = {
    "current": chunk_current,
    "section": chunk_section,
    "recursive": chunk_recursive,
    "recursive_context": chunk_recursive_context,
    "recursive_table_context": chunk_recursive_table_context,
    "fixed": chunk_fixed,
    "markdown": chunk_markdown,
}
