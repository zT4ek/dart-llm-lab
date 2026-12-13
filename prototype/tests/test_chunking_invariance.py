"""
A3. 순수함수 청킹 동일성 테스트.

split_documents 와 _build_parent_child_documents 는 임베딩이 필요 없으므로
모델 로딩 없이 결과를 검증할 수 있다. 합성 Document 입력에 대한
PR 전/후 출력이 일치하는지 (또는 같은 입력으로 두 가지 호출 방식—
config 미지정 vs default_config() 명시—이 동일한지) 확인한다.

실행 (서버 또는 의존성 설치된 환경):
    python -m tests.test_chunking_invariance
또는:
    pytest tests/test_chunking_invariance.py

이번 PR은 동작 무변경이 목표이므로, "config 명시 vs 미지정 결과 동일"
한 가지만으로도 회귀 방지에 충분하다. PR 전/후 비교가 필요하면
pre-PR 시점에 한 번 실행해 결과를 저장하고 post-PR과 비교한다.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _make_synthetic_docs():
    from langchain_core.documents import Document

    docs = []
    # 긴 텍스트 1개 (chunk_size=800 초과 → 분할 발생)
    docs.append(Document(
        page_content="가" * 1500,
        metadata={
            "source": "x.pdf", "page": 1, "section": "S1",
            "heading_path": "A > B", "element_type": "paragraph",
        },
    ))
    # 짧은 텍스트 2개 (분할 안 됨, 그룹화만)
    docs.append(Document(
        page_content="짧은 단락 하나입니다." * 5,
        metadata={
            "source": "x.pdf", "page": 1, "section": "S1",
            "heading_path": "A > B", "element_type": "paragraph",
        },
    ))
    docs.append(Document(
        page_content="다른 섹션의 짧은 글." * 4,
        metadata={
            "source": "x.pdf", "page": 2, "section": "S2",
            "heading_path": "A > C", "element_type": "list",
        },
    ))
    # 작은 표 (4000자 미만 — 안전 분할 X)
    docs.append(Document(
        page_content="| h1 | h2 |\n| --- | --- |\n| a | b |",
        metadata={
            "source": "x.pdf", "page": 3, "section": "재무상태표",
            "heading_path": "재무 > 재무상태표", "element_type": "table",
            "is_financial_table": True,
        },
    ))
    # 큰 표 (4000자 초과 — 안전 분할 발생)
    docs.append(Document(
        page_content=("| h1 | h2 |\n| --- | --- |\n" + ("| 데이터 | 1234 |\n" * 400)),
        metadata={
            "source": "x.pdf", "page": 4, "section": "손익계산서",
            "heading_path": "재무 > 손익계산서", "element_type": "table",
            "is_financial_table": True,
        },
    ))
    return docs


def test_split_documents_config_invariance() -> None:
    """config 미지정 vs default_config() 명시 결과가 동일해야 한다."""
    from chunking_config import ChunkingConfig
    from dart_vector_store import split_documents

    docs = _make_synthetic_docs()

    a = split_documents(docs)
    b = split_documents(docs, config=ChunkingConfig())

    assert len(a) == len(b), f"길이 불일치: {len(a)} vs {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        assert x.page_content == y.page_content, f"청크 {i} 본문 불일치"
        assert x.metadata == y.metadata, f"청크 {i} 메타 불일치"


def test_parent_child_config_invariance() -> None:
    """config 미지정 vs default_config() 명시 결과가 동일해야 한다."""
    from chunking_config import ChunkingConfig
    from dart_vector_store import _build_parent_child_documents

    docs = _make_synthetic_docs()

    pa, ca = _build_parent_child_documents(docs)
    pb, cb = _build_parent_child_documents(docs, config=ChunkingConfig())

    assert len(pa) == len(pb)
    assert len(ca) == len(cb)
    # parent_id는 hash 기반이므로 동일 입력에 대해 결정적
    for x, y in zip(pa, pb):
        assert x.page_content == y.page_content
        assert x.metadata == y.metadata
    for x, y in zip(ca, cb):
        assert x.page_content == y.page_content
        assert x.metadata == y.metadata


def test_pre_post_pr_snapshot() -> None:
    """
    옵션: PR 전/후 결과 비교용. pre-PR 시점에 expected.json을 생성한 뒤
    post-PR에서 같은 합성 입력으로 재실행해 일치하는지 확인.

    파일이 없으면 자동 생성하고 통과 (pre-PR 베이스라인).
    파일이 있으면 비교해 다르면 실패 (post-PR 회귀).
    """
    import json
    from dart_vector_store import split_documents, _build_parent_child_documents

    docs = _make_synthetic_docs()
    chunks = split_documents(docs)
    parents, children = _build_parent_child_documents(docs)

    snapshot = {
        "split_documents": {
            "n": len(chunks),
            "texts": [c.page_content for c in chunks],
        },
        "parent_child": {
            "n_parents": len(parents),
            "n_children": len(children),
            "parent_texts": [p.page_content for p in parents],
            "child_texts": [c.page_content for c in children],
        },
    }

    snap_path = Path(__file__).parent / "expected_chunking_snapshot.json"
    if not snap_path.exists():
        snap_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[베이스라인 생성] {snap_path}")
        return

    expected = json.loads(snap_path.read_text(encoding="utf-8"))
    assert expected == snapshot, "pre-PR 스냅샷과 post-PR 결과 불일치"


if __name__ == "__main__":
    test_split_documents_config_invariance()
    test_parent_child_config_invariance()
    test_pre_post_pr_snapshot()
    print("OK: 청킹 동일성 테스트 통과")
