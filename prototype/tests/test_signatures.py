"""
A2. 시그니처 회귀 방지 테스트.

이번 PR(Step 1: ChunkingConfig 도입)이 외부 호출자(ingest.py, llm_test.py 등)를
깨지 않는지 검사한다. 핵심 함수들이 기존 위치/이름의 파라미터를 그대로 가진 상태로
keyword-only `config` 인자를 추가했는지 확인.

실행 (서버에서, 의존성 설치된 환경):
    python -m tests.test_signatures
또는:
    pytest tests/test_signatures.py
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

# 프로젝트 루트를 import path에 추가
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _param_names(func) -> list[str]:
    return list(inspect.signature(func).parameters.keys())


def _has_keyword_only_config(func) -> bool:
    sig = inspect.signature(func)
    p = sig.parameters.get("config")
    return p is not None and p.kind == inspect.Parameter.KEYWORD_ONLY


def test_extractor_signatures() -> None:
    from dart_pdf_extractor import (
        extract_documents_from_pdf,
        extract_documents_from_folder,
        split_documents_by_section,
    )

    expected = {
        extract_documents_from_pdf: ["pdf_path", "output_dir", "use_hybrid", "ocr", "ocr_lang", "config"],
        extract_documents_from_folder: ["folder_path", "output_dir", "use_hybrid", "config"],
        split_documents_by_section: ["documents", "chunk_size", "chunk_overlap", "config"],
    }
    for fn, names in expected.items():
        assert _param_names(fn) == names, f"{fn.__name__}: {_param_names(fn)} != {names}"
        assert _has_keyword_only_config(fn), f"{fn.__name__}.config는 keyword-only여야 함"


def test_vector_store_signatures() -> None:
    from dart_vector_store import (
        split_documents,
        build_vector_store,
        add_documents_to_store,
        search,
        retrieve_parent_documents,
        enrich_with_page_tables,
    )

    expected = {
        split_documents: ["documents", "chunk_size", "chunk_overlap", "config"],
        build_vector_store: ["documents", "persist_dir", "embedding_model", "chunk_size", "chunk_overlap", "config"],
        add_documents_to_store: ["vector_store", "documents", "persist_dir", "chunk_size", "chunk_overlap", "embedding_model", "config"],
        search: ["vector_store", "query", "k", "mode", "filter_table_only", "company_filter", "config"],
        retrieve_parent_documents: ["vector_store", "parent_docs_map", "query", "k", "fetch_k", "lambda_mult", "filter", "config"],
        enrich_with_page_tables: ["vector_store", "docs", "max_tables_per_page", "company_filter", "config"],
    }
    for fn, names in expected.items():
        assert _param_names(fn) == names, f"{fn.__name__}: {_param_names(fn)} != {names}"
        assert _has_keyword_only_config(fn), f"{fn.__name__}.config는 keyword-only여야 함"


def test_pipeline_signature() -> None:
    from dart_rag_pipeline import DartRagPipeline

    expected = [
        "self", "model_path", "persist_dir", "embedding_model",
        "max_new_tokens", "temperature", "use_hybrid",
        "max_context_chars_per_doc", "config",
    ]
    assert _param_names(DartRagPipeline.__init__) == expected
    assert _has_keyword_only_config(DartRagPipeline.__init__)


def test_chunking_config_defaults() -> None:
    from chunking_config import ChunkingConfig, default_config

    cfg = default_config()
    # 기존 하드코딩 값과 일치 확인
    assert cfg.section_heading_max_level == 3
    assert cfg.min_content_length == 7
    assert cfg.table_split_rows == 25
    assert cfg.table_max_chars == 4000
    assert cfg.chunk_size == 800
    assert cfg.chunk_overlap == 100
    assert cfg.parent_chunk_size == 1600
    assert cfg.parent_chunk_overlap == 200
    assert cfg.mmr_lambda == 0.7
    assert cfg.use_parent_expansion is True
    assert cfg.use_page_table_enrich is True
    # frozen 검증
    try:
        cfg.chunk_size = 999  # type: ignore[misc]
    except Exception:
        pass
    else:
        raise AssertionError("ChunkingConfig는 frozen이어야 함")
    # frozen이라서 `cfg.chunk_size = 999`는 FrozenInstanceError를 발생시킴
    assert isinstance(cfg, ChunkingConfig)


if __name__ == "__main__":
    test_extractor_signatures()
    test_vector_store_signatures()
    test_pipeline_signature()
    test_chunking_config_defaults()
    print("OK: 모든 시그니처 테스트 통과")
