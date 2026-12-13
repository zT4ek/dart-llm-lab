"""기존 FAISS 캐시 + extracted_docs 캐시의 청크 metadata 에 'years' 필드 추가.

motivation
----------
Fin-RATE (arXiv:2602.07294) 가 보여준 hierarchical retrieval 의 핵심 축은
(entity, year) 버킷 분할이다. entity (회사) 는 이미 source 경로 substring 으로
잡히지만 year 는 chunk 본문에 들어가 있을 뿐 metadata 에 추출돼 있지 않아
filter 에 쓰기 어렵다. 이 스크립트는 chunk 본문에서 4자리 연도를 정규식으로
추출해 metadata['years'] = [int, ...] 형태로 박는다.

처리 대상
---------
- bench/cache/extracted_docs.pkl (재청킹 시 사용)
- bench/faiss_cache/<sha1>/index.pkl 안의 docstore (각 strategy 의 retrieval 시
  바로 사용)

FAISS index.faiss 자체는 임베딩 벡터라 변경 불필요. docstore (langchain Document
객체 dict) 의 metadata 만 수정 후 save_local 로 다시 저장한다 — 재임베딩 X.
"""

from __future__ import annotations

import argparse
import pickle
import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# 1900~2099 범위, 양 옆이 숫자/콤마가 아닌 경우만 (천단위 콤마 안의 부분 매칭 방지).
# 예) "2024년" → ok / "1,969,000" 안의 "1969" → reject (앞이 ',') /
#     "1969년 12월" → ok (양옆이 ',' 가 아니므로 통과)
_YEAR_RE = re.compile(r"(?<![\d,])(?:19|20)\d{2}(?![\d,])")


def detect_years(text: str) -> list[int]:
    """텍스트에서 4자리 연도(1900~2099) 를 추출. 정렬된 unique list."""
    if not text:
        return []
    return sorted({int(m.group(0)) for m in _YEAR_RE.finditer(text)})


def _patch_extracted_pkl(pkl_path: Path, dry_run: bool = False) -> None:
    if not pkl_path.exists():
        print(f"[skip] extracted cache 없음: {pkl_path}")
        return
    print(f"[로드] {pkl_path}")
    with open(pkl_path, "rb") as f:
        docs = pickle.load(f)

    n_with = 0
    for d in docs:
        years = detect_years(d.page_content or "")
        if d.metadata is None:
            d.metadata = {}
        d.metadata["years"] = years
        if years:
            n_with += 1
    print(f"  → {n_with}/{len(docs)} chunks have years")

    if not dry_run:
        with open(pkl_path, "wb") as f:
            pickle.dump(docs, f)
        print(f"[저장] {pkl_path}")


def _patch_faiss_caches(faiss_root: Path, dry_run: bool = False) -> None:
    """각 strategy FAISS docstore.metadata 에 years 추가 후 save_local."""
    from langchain_community.vectorstores import FAISS
    from vector_store import build_embeddings

    embeddings = build_embeddings("Qwen/Qwen3-Embedding-0.6B")

    for sub in sorted(faiss_root.iterdir()):
        if not (sub / "index.faiss").exists():
            continue
        print(f"\n[FAISS] {sub.name}")
        db = FAISS.load_local(
            folder_path=str(sub),
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
        )
        n_total = 0
        n_with = 0
        for _id, doc in db.docstore._dict.items():  # type: ignore[attr-defined]
            n_total += 1
            years = detect_years(doc.page_content or "")
            if doc.metadata is None:
                doc.metadata = {}
            doc.metadata["years"] = years
            if years:
                n_with += 1
        print(f"  → {n_with}/{n_total} chunks have years")

        if not dry_run:
            db.save_local(str(sub))
            print(f"  [저장] {sub}")


def main(
    extracted_cache: str = "bench/cache/extracted_docs.pkl",
    faiss_root: str = "bench/faiss_cache",
    dry_run: bool = False,
):
    ext_p = Path(extracted_cache)
    faiss_p = Path(faiss_root)
    if not ext_p.is_absolute():
        ext_p = _PROJECT_ROOT / extracted_cache
    if not faiss_p.is_absolute():
        faiss_p = _PROJECT_ROOT / faiss_root

    _patch_extracted_pkl(ext_p, dry_run=dry_run)
    if faiss_p.exists():
        _patch_faiss_caches(faiss_p, dry_run=dry_run)
    else:
        print(f"[skip] FAISS cache 없음: {faiss_p}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="청크 metadata 에 years 부착")
    p.add_argument("--extracted-cache", default="bench/cache/extracted_docs.pkl")
    p.add_argument("--faiss-root", default="bench/faiss_cache")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        extracted_cache=args.extracted_cache,
        faiss_root=args.faiss_root,
        dry_run=args.dry_run,
    )
