"""
ChunkingConfig — 청킹/검색 기법 토글의 단일 진입점.

목적
----
PDF 청킹 파이프라인(추출 → 변환 → 분할 → 검색)에 흩어져 있던 매직넘버와
on/off 분기를 한 객체로 모아, A/B 비교 실험을 가능하게 한다.

이 모듈은 Step 1 PR의 일부로, **현재 코드 동작을 바꾸지 않는다.**
모든 기본값은 기존 하드코딩 값과 동일하다. 실제 토글 분기
(예: ``if not cfg.use_parent_expansion: ...``)는 다음 PR에서 추가한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ExtractorKind = Literal["opendataloader_hybrid", "opendataloader_basic", "pypdf_baseline"]
TableStrategy = Literal["preserve", "row_split", "char_split"]
TextSplitter = Literal["flat", "section_grouped", "parent_child"]
RetrievalMode = Literal["similarity", "mmr"]


@dataclass(frozen=True)
class ChunkingConfig:
    # --- 추출 (dart_pdf_extractor) ---
    extractor: ExtractorKind = "opendataloader_hybrid"
    ocr: bool = False
    ocr_lang: str = "ko,en"
    section_heading_max_level: int = 3
    min_content_length: int = 7

    # --- element 변환 ---
    use_section_prefix: bool = True
    use_heading_prefix: bool = True
    use_financial_tags: bool = True
    use_financial_table_flag: bool = True

    # --- 표 분할 ---
    table_strategy: TableStrategy = "row_split"
    table_split_rows: int = 25
    table_max_chars: int = 4000

    # --- 텍스트 분할 (dart_vector_store) ---
    text_splitter: TextSplitter = "parent_child"
    chunk_size: int = 800
    chunk_overlap: int = 100
    parent_chunk_size: int = 1600
    parent_chunk_overlap: int = 200

    # --- 검색 ---
    retrieval: RetrievalMode = "mmr"
    mmr_lambda: float = 0.7
    use_parent_expansion: bool = True
    use_page_table_enrich: bool = True
    use_query_rewrite: bool = False


def default_config() -> ChunkingConfig:
    return ChunkingConfig()
