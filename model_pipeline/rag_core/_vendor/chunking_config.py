"""
ChunkingConfig — 청킹/추출 토글의 단일 진입점.

현재 코드 경로에서 실제로 읽히는 필드만 남겨두고 있다.
새 토글이 필요해지면 사용처와 함께 추가할 것.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkingConfig:
    # pdf_extractor에서 헤딩 → 섹션 교체 상한 레벨로 사용
    section_heading_max_level: int = 3
    # pdf_extractor에서 노이즈 paragraph 컷오프 글자 수
    min_content_length: int = 7
    # pdf_extractor에서 표를 행 단위로 분할할 때 청크당 최대 행 수 (헤더 제외)
    table_split_rows: int = 25
    # vector_store에서 표 청크가 이 글자 수를 초과하면 안전 분할
    table_max_chars: int = 4000


def default_config() -> ChunkingConfig:
    return ChunkingConfig()
