"""
DART PDF 추출기 (opendataloader-pdf 기반)

https://github.com/opendataloader-project/opendataloader-pdf
opendataloader-pdf의 JSON 출력을 활용해 텍스트/표를 구조화된 형태로 추출
표는 Markdown 형식으로 변환하여
모든 청크에 페이지 번호·섹션·바운딩박스 메타데이터를 표시하여 근거 인용

설치:
    pip install -U "opendataloader-pdf[hybrid]" langchain-opendataloader-pdf
"""

import json
import re
from pathlib import Path
from typing import Any

import opendataloader_pdf
from langchain_core.documents import Document

from chunking_config import ChunkingConfig, default_config


# ---------------------------------------------------------------------------
# 0. 상수 / 설정
# ---------------------------------------------------------------------------

# 섹션으로 인식할 헤딩 레벨 상한 (이 값 이하의 레벨은 무조건 섹션 교체)
# 양식에 따라 h3까지 주요 섹션으로 쓰는 문서가 있으므로 3으로 설정
# NOTE: ChunkingConfig.section_heading_max_level의 기본값과 동일. 다음 PR에서 정리.
_SECTION_HEADING_MAX_LEVEL: int = 3

# 이 글자 수 미만 paragraph/list는 노이즈로 간주해 건너뜁니다
# NOTE: ChunkingConfig.min_content_length의 기본값과 동일. 다음 PR에서 정리.
_MIN_CONTENT_LENGTH: int = 7

# 표를 행 단위로 분할할 때 청크당 최대 행 수 (헤더 제외)
# 헤더 행은 항상 각 청크에 포함됩니다
# NOTE: ChunkingConfig.table_split_rows의 기본값과 동일. 다음 PR에서 정리.
_TABLE_SPLIT_ROWS: int = 25

# 재무 컨텍스트 태그 추출 패턴 (표 메타데이터 보강용)
_UNIT_RE = re.compile(r"(백만\s*원|억\s*원|천\s*원|만\s*원)")
_PERIOD_RE = re.compile(r"(20\d{2})\s*[년/]")
_CONSOL_RE = re.compile(r"(연결|별도|개별)")


# ---------------------------------------------------------------------------
# 1. JSON 요소 → Document 변환
# ---------------------------------------------------------------------------

def _extract_cell_text(cell: dict[str, Any]) -> str:
    """table cell의 kids에서 텍스트 내용을 추출합니다."""
    parts: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            content = str(node.get("content", "")).strip()
            if content:
                parts.append(content)
            for child in node.get("kids", []):
                _walk(child)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(cell)
    return " ".join(parts)


def _flatten_json_elements(raw: Any) -> list[dict[str, Any]]:
    """
    opendataloader-pdf JSON에서 요소 노드(heading/paragraph/table/list)를 재귀적으로 수집합니다.

    JSON이 최상위 배열이든, dict + kids 트리 구조든 모두 대응합니다.
    """
    elements: list[dict[str, Any]] = []
    target_types = {"heading", "paragraph", "list", "table"}

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            node_type = str(node.get("type", "")).strip()
            if node_type in target_types:
                elements.append(node)
            for child in node.get("kids", []):
                _walk(child)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(raw)
    return elements


def _table_rows_to_markdown_chunks(
    rows: list[dict[str, Any]],
    chunk_rows: int = _TABLE_SPLIT_ROWS,
) -> list[str]:
    """
    큰 표를 헤더 행을 유지하면서 chunk_rows 단위로 분할해 Markdown 문자열 리스트로 반환합니다.
    """
    if not rows:
        return []

    matrix: list[list[str]] = []
    for row in rows:
        cells = row.get("cells", [])
        matrix.append([_extract_cell_text(c) for c in cells])

    if not matrix or not matrix[0]:
        return []

    max_cols = max(len(r) for r in matrix)
    for row in matrix:
        row += [""] * (max_cols - len(row))

    header = matrix[0]
    separator = ["---"] * max_cols
    body = matrix[1:]

    def _to_md(data_rows: list[list[str]]) -> str:
        lines = (
            ["| " + " | ".join(header) + " |"]
            + ["| " + " | ".join(separator) + " |"]
            + ["| " + " | ".join(r) + " |" for r in data_rows]
        )
        return "\n".join(lines)

    if len(body) <= chunk_rows:
        return [_to_md(body)]

    return [_to_md(body[i : i + chunk_rows]) for i in range(0, len(body), chunk_rows)]


def _make_table_metadata(
    element: dict[str, Any],
    source_path: str,
    section_context: str,
    heading_path: list[str] | None,
    is_financial: bool,
) -> dict[str, Any]:
    """표 Document에 공통으로 붙는 메타데이터를 생성합니다."""
    return {
        "source": source_path,
        "page": element.get("page number", 0),
        "element_type": "table",
        "section": section_context,
        "heading_path": " > ".join(heading_path) if heading_path else "",
        "bounding_box": element.get("bounding box", []),
        "is_financial_table": is_financial,
    }


def _table_element_to_documents(
    element: dict[str, Any],
    source_path: str,
    section_context: str,
    nearest_heading: str = "",
    heading_path: list[str] | None = None,
    *,
    config: ChunkingConfig | None = None,
) -> list[Document]:
    """
    표 요소를 Document 리스트로 변환합니다.
    행 수가 cfg.table_split_rows를 초과하면 헤더 행을 유지하면서 청크 단위로 분할합니다.
    """
    cfg = config if config is not None else default_config()
    content = element.get("content", "")
    rows = element.get("rows", [])
    heading_prefix = (
        f"[{nearest_heading}] " if nearest_heading and nearest_heading != section_context else ""
    )
    prefix = f"[표 - {section_context}] {heading_prefix}\n"

    if not rows:
        text = content.strip()
        if not text:
            return []
        meta = _make_table_metadata(
            element,
            source_path,
            section_context,
            heading_path,
            _is_financial_table(text),
        )
        _add_financial_context_tags(meta, text)
        return [Document(page_content=prefix + text, metadata=meta)]

    md_chunks = _table_rows_to_markdown_chunks(rows, chunk_rows=cfg.table_split_rows)
    if not md_chunks:
        return []

    is_financial = _is_financial_table(md_chunks[0])
    meta_base = _make_table_metadata(element, source_path, section_context, heading_path, is_financial)
    # 단위·기간·연결별도를 첫 번째 청크 텍스트에서 추출해 메타에 추가
    _add_financial_context_tags(meta_base, md_chunks[0])

    docs: list[Document] = []
    for idx, md in enumerate(md_chunks):
        meta = dict(meta_base)
        if len(md_chunks) > 1:
            meta["table_chunk_index"] = idx
            meta["table_chunk_total"] = len(md_chunks)
        docs.append(Document(page_content=prefix + md, metadata=meta))
    return docs


def _element_to_document(
    element: dict[str, Any],
    source_path: str,
    section_context: str,
    heading_path: list[str] | None = None,
    *,
    config: ChunkingConfig | None = None,
) -> Document | None:
    """
    지원 타입: heading, paragraph, list (표는 _table_element_to_documents로 처리)
    반환값이 None이면 해당 요소를 건너뜁니다.
    """
    cfg = config if config is not None else default_config()
    elem_type = element.get("type", "")
    page = element.get("page number", 0)
    bbox = element.get("bounding box", [])
    content = element.get("content", "").strip()

    if not content:
        return None

    metadata = {
        "source": source_path,
        "page": page,
        "element_type": elem_type,
        "section": section_context,
        "heading_path": " > ".join(heading_path) if heading_path else "",
        "bounding_box": bbox,
    }

    if elem_type == "heading":
        metadata["heading_level"] = element.get("heading level", 1)
        return Document(page_content=content, metadata=metadata)

    if elem_type in ("paragraph", "list"):
        if len(content) < cfg.min_content_length:
            return None
        return Document(page_content=content, metadata=metadata)

    return None  # image, formula, table 등은 여기서 처리하지 않음


def _is_financial_table(text: str) -> bool:
    """재무제표 표 여부를 간단히 판별합니다."""
    keywords = ["자산", "부채", "자본", "매출", "영업이익", "당기순이익", "현금흐름", "원", "억"]
    return any(kw in text for kw in keywords)


def _add_financial_context_tags(meta: dict[str, Any], text: str) -> None:
    """
    표 텍스트에서 단위·기간·연결별도를 추출해 메타데이터에 인플레이스로 추가합니다.

    추출 예시
    ---------
    unit          : "백만원" | "억원" | "천원" | "만원"
    period        : "2023" | "2022,2023" (최대 2개 연도)
    consolidation : "연결" | "별도" | "개별"

    model_pipeline 호환 메모
    ------------------------
    data_processor.py 의 _enrich_financial_metadata() 와 동일한 로직.
    Document 단위로 적용하려면:
        _add_financial_context_tags(doc.metadata, doc.page_content)
    """
    unit_m = _UNIT_RE.search(text)
    if unit_m:
        meta["unit"] = unit_m.group(1).replace(" ", "")

    years = list(dict.fromkeys(_PERIOD_RE.findall(text)))
    if years:
        meta["period"] = ",".join(years[:2])

    consol_m = _CONSOL_RE.search(text)
    if consol_m:
        meta["consolidation"] = consol_m.group(1)


# ---------------------------------------------------------------------------
# 2. 섹션 추적
# ---------------------------------------------------------------------------

DART_FINANCIAL_SECTIONS = re.compile(
    r"(연결|별도|개별)?\s*"
    r"(재무에\s*관한\s*사항"
    r"|재무상태표"
    r"|손익계산서"
    r"|포괄손익계산서"
    r"|현금흐름표"
    r"|자본변동표"
    r"|이익잉여금처분계산서"
    r"|결손금처리계산서"
    r"|주석"
    r"|감사보고서"
    r"|내부회계관리제도"
    r")"
)


def _update_heading_path(
    heading_path: list[str],
    element: dict[str, Any],
) -> list[str]:
    """헤딩 계층 경로(breadcrumb)를 갱신합니다."""
    if element.get("type") != "heading":
        return heading_path

    content = element.get("content", "").strip()
    if not content:
        return heading_path

    raw_level = element.get("heading level", None)
    try:
        level = max(1, int(raw_level)) if raw_level is not None else 1
    except (TypeError, ValueError):
        level = 1

    return heading_path[: level - 1] + [content]


def _update_section(
    current_section: str,
    element: dict[str, Any],
    max_level: int = _SECTION_HEADING_MAX_LEVEL,
) -> str:
    """헤딩 요소를 만날 때마다 현재 섹션명을 갱신합니다."""
    if element.get("type") != "heading":
        return current_section

    content = element.get("content", "").strip()
    if not content:
        return current_section

    if DART_FINANCIAL_SECTIONS.search(content):
        return content

    raw_level = element.get("heading level", None)
    try:
        level = int(raw_level) if raw_level is not None else 1
    except (TypeError, ValueError):
        return content

    if level <= max_level:
        return content

    return current_section


# ---------------------------------------------------------------------------
# 3. 단일 PDF 처리
# ---------------------------------------------------------------------------

def _documents_from_json_payload(
    raw: Any,
    source_path: str,
    config: ChunkingConfig | None = None,
) -> list[Document]:
    """
    이미 로드된 opendataloader-pdf JSON 페이로드를 Document 리스트로 변환합니다.

    extract_documents_from_pdf의 후단(JSON → Document) 로직을 분리해
    PDF 변환 없이도 동일성 검증이 가능하도록 한 헬퍼입니다.
    """
    cfg = config if config is not None else default_config()
    elements = _flatten_json_elements(raw)

    documents: list[Document] = []
    current_section = "서두"
    nearest_heading = ""
    heading_path: list[str] = []

    for element in elements:
        current_section = _update_section(
            current_section, element, max_level=cfg.section_heading_max_level
        )
        heading_path = _update_heading_path(heading_path, element)
        if element.get("type") == "heading" and element.get("content", "").strip():
            nearest_heading = element["content"].strip()

        if element.get("type") == "table":
            table_docs = _table_element_to_documents(
                element,
                source_path,
                current_section,
                nearest_heading,
                heading_path,
                config=cfg,
            )
            documents.extend(table_docs)
        else:
            doc = _element_to_document(
                element, source_path, current_section, heading_path, config=cfg
            )
            if doc:
                documents.append(doc)

    return documents


def extract_documents_from_pdf(
    pdf_path: str | Path,
    output_dir: str | Path = "output",
    use_hybrid: bool = True,
    ocr: bool = False,
    ocr_lang: str = "ko,en",
    *,
    config: ChunkingConfig | None = None,
) -> list[Document]:
    """
    DART PDF 한 개를 파싱해 LangChain Document 리스트로 반환합니다.

    Parameters
    ----------
    pdf_path    : 처리할 PDF 경로
    output_dir  : opendataloader-pdf JSON 중간 결과 저장 경로
    use_hybrid  : True면 docling-fast 하이브리드 모드 사용 (표 정확도↑)
    ocr         : 스캔 PDF 여부. True면 hybrid 서버에 --force-ocr 옵션 필요
    ocr_lang    : OCR 언어 코드
    config      : 청킹/변환 토글. None이면 default_config() 사용 (기존 동작 동일)

    Returns
    -------
    메타데이터가 부착된 Document 리스트
    """
    cfg = config if config is not None else default_config()
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- opendataloader-pdf 변환 ---
    convert_kwargs: dict[str, Any] = {
        "input_path": [str(pdf_path)],
        "output_dir": str(output_dir),
        "format": "json",
    }
    if use_hybrid:
        convert_kwargs["hybrid"] = "docling-fast"

    opendataloader_pdf.convert(**convert_kwargs)

    # --- JSON 로드 ---
    json_path = output_dir / (pdf_path.stem + ".json")
    if not json_path.exists():
        raise FileNotFoundError(f"변환된 JSON 파일을 찾을 수 없습니다: {json_path}")

    with json_path.open(encoding="utf-8") as f:
        raw = json.load(f)

    # opendataloader-pdf JSON은 최상위 dict + kids 트리 형태일 수 있으므로 재귀 수집
    documents = _documents_from_json_payload(raw, str(pdf_path), config=cfg)

    print(
        f"[추출 완료] {pdf_path.name}: "
        f"총 {len(documents)}개 청크 "
        f"(표: {sum(1 for d in documents if d.metadata.get('element_type') == 'table')}개)"
    )
    return documents


# ---------------------------------------------------------------------------
# 4. 복수 PDF 배치 처리
# ---------------------------------------------------------------------------

def extract_documents_from_folder(
    folder_path: str | Path,
    output_dir: str | Path = "output",
    use_hybrid: bool = True,
    *,
    config: ChunkingConfig | None = None,
) -> list[Document]:
    """폴더 내 모든 PDF를 일괄 처리합니다."""
    folder_path = Path(folder_path)
    pdf_files = list(folder_path.glob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"PDF 파일이 없습니다: {folder_path}")

    all_docs: list[Document] = []
    for pdf in pdf_files:
        docs = extract_documents_from_pdf(
            pdf, output_dir=output_dir, use_hybrid=use_hybrid, config=config
        )
        all_docs.extend(docs)

    print(f"\n[배치 완료] 총 {len(pdf_files)}개 PDF → {len(all_docs)}개 청크")
    return all_docs


# ---------------------------------------------------------------------------
# 5. 섹션 경계 보존 청킹 (공개 유틸)
# ---------------------------------------------------------------------------

def split_documents_by_section(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    *,
    config: ChunkingConfig | None = None,
) -> list[Document]:
    """
    섹션(heading_path) 경계를 보존하면서 텍스트 Document를 청킹합니다.

    동작
    ----
    1. heading_path 또는 section 메타데이터가 같은 Document끼리 그룹화
    2. 각 그룹을 독립적으로 split → 다른 섹션 내용이 하나의 청크에 섞이지 않음
    3. 청크 content 앞에 '[섹션 경로]' 프리픽스 추가 → 임베딩 품질 향상
    4. 섹션 메타데이터가 없는 Document(PyPDFLoader 등)는 기존 방식으로 분할

    model_pipeline 호환 메모
    ------------------------
    data_processor.py 의 process_uploaded_file() 말미에서 아래처럼 교체 가능:

        # 기존
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, ...)
        splits = text_splitter.split_documents(documents)

        # 교체 후 (dart_pdf_extractor 임포트 필요)
        from dart_pdf_extractor import split_documents_by_section
        splits = split_documents_by_section(documents, chunk_size=1000, chunk_overlap=200)

    Parameters
    ----------
    documents     : extract_documents_from_pdf() 또는 PyPDFLoader 결과
    chunk_size    : 청크 최대 글자 수
    chunk_overlap : 청크 간 중복 글자 수
    """
    from collections import defaultdict
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )

    sectioned: dict[str, list[Document]] = defaultdict(list)
    unsectioned: list[Document] = []

    for doc in documents:
        key = doc.metadata.get("heading_path") or doc.metadata.get("section") or ""
        if key:
            sectioned[key].append(doc)
        else:
            unsectioned.append(doc)

    result: list[Document] = []

    for section_key, docs in sectioned.items():
        prefixed = [
            Document(
                page_content=f"[{section_key}]\n{d.page_content}",
                metadata=d.metadata,
            )
            for d in docs
        ]
        result.extend(splitter.split_documents(prefixed))

    result.extend(splitter.split_documents(unsectioned))

    table_count = sum(1 for d in result if d.metadata.get("element_type") == "table")
    print(
        f"[섹션 청킹] {len(sectioned)}개 섹션 + 비섹션 {len(unsectioned)}개 → "
        f"총 {len(result)}청크 (표 {table_count}개 포함)"
    )
    return result
