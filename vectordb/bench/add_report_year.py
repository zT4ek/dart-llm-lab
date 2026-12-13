"""각 PDF source 의 보고 기준연도(report_year) 를 추출해 모든 청크 metadata 에 부착.

motivation
----------
[bench/add_year_metadata.py] 가 chunk 본문에서 추출한 4자리 연도는 13~18% 청크
만 가짐 → year filter 가 작동 안 함. 한 보고서 PDF 전체가 같은 fiscal year
이라는 점을 활용, 모든 청크에 source-level report_year 를 박아 100% 커버리지
달성.

추출 로직 (우선순위)
-------------------
1. 파일명에 (YYYY.MM.DD) 발행일 → 한국 사업보고서 컨벤션 따라 발행연도-1 = 기준연도
   (3월 발행이 일반적이라 1~4월이면 -1, 그 외엔 그대로 — 반기/분기 보고서 대비)
2. 파일명에서 추정 실패 시 매핑 테이블 (DEFAULT_MAP) 적용
3. 매핑에도 없으면 fallback default (전체 dataset 의 fiscal year)

후처리
-----
- chunk.metadata['report_year'] = int  (단일 값)
- chunk.metadata['years'] 가 비어 있으면 [report_year] 로 채움
  (있으면 union — chunk 본문에 다른 연도 있으면 그것도 포함)

이렇게 하면 _year_match 의 fallback 도 정상 작동: 모든 청크에 최소 1개 연도.
"""

from __future__ import annotations

import argparse
import pickle
import re
import sys
import unicodedata
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# 파일명 발행일 우선순위 — "회사_사업보고서(YYYY.MM.DD).pdf" 같은 한국 표준형식
_FNAME_DATE_RE = re.compile(r"(20\d{2})[.\-/](\d{2})[.\-/](\d{2})")

# 파일명에서 못 잡히는 PDF 의 명시적 매핑.
# 우리 dataset 은 모두 2025 fiscal year 이라 default 2025.
DEFAULT_MAP = {
    "samsung.pdf": 2025,
    "nexon.pdf": 2025,  # dataset에 nexon 질문은 없으니 영향 미미
}
DEFAULT_FALLBACK = 2025


def _detect_report_year(source_path: str) -> int:
    """source 경로(NFC normalize 권장)에서 report_year 추출."""
    name = Path(source_path).name
    m = _FNAME_DATE_RE.search(name)
    if m:
        y, mn = int(m.group(1)), int(m.group(2))
        # 한국 사업보고서: 1~4월 발행이면 직전 fiscal year
        return y - 1 if mn <= 4 else y
    if name in DEFAULT_MAP:
        return DEFAULT_MAP[name]
    print(f"  [warn] {name}: 발행일 없음 + 매핑 없음 → default {DEFAULT_FALLBACK} 사용")
    return DEFAULT_FALLBACK


def _patch_doc(doc, year: int) -> tuple[bool, bool]:
    """단일 doc.metadata 에 report_year 박고 years 에 union. 변경 여부 반환."""
    if doc.metadata is None:
        doc.metadata = {}
    changed_year = False
    if doc.metadata.get("report_year") != year:
        doc.metadata["report_year"] = year
        changed_year = True

    years = list(doc.metadata.get("years") or [])
    if year not in years:
        years.append(year)
        years.sort()
        doc.metadata["years"] = years
        return changed_year, True
    return changed_year, False


def patch_extracted_pkl(pkl_path: Path, dry_run: bool = False) -> None:
    if not pkl_path.exists():
        print(f"[skip] extracted cache 없음: {pkl_path}")
        return
    print(f"[로드] {pkl_path}")
    with open(pkl_path, "rb") as f:
        docs = pickle.load(f)

    src_year_cache: dict[str, int] = {}
    n_year = n_yr_added = 0
    for d in docs:
        src = unicodedata.normalize("NFC", str((d.metadata or {}).get("source", "")))
        if src not in src_year_cache:
            src_year_cache[src] = _detect_report_year(src)
        ry = src_year_cache[src]
        c1, c2 = _patch_doc(d, ry)
        if c1: n_year += 1
        if c2: n_yr_added += 1

    print(f"  → {n_year} chunks got report_year, {n_yr_added} years extended")
    print(f"  source → report_year:")
    for s, y in src_year_cache.items():
        print(f"    {Path(s).name}: {y}")

    if not dry_run:
        with open(pkl_path, "wb") as f:
            pickle.dump(docs, f)
        print(f"[저장] {pkl_path}")


def patch_faiss_caches(faiss_root: Path, dry_run: bool = False) -> None:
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
        src_year_cache: dict[str, int] = {}
        n_total = n_with_year = 0
        for _id, doc in db.docstore._dict.items():  # type: ignore[attr-defined]
            n_total += 1
            src = unicodedata.normalize("NFC", str((doc.metadata or {}).get("source", "")))
            if src not in src_year_cache:
                src_year_cache[src] = _detect_report_year(src)
            ry = src_year_cache[src]
            _patch_doc(doc, ry)
            if doc.metadata.get("years"):
                n_with_year += 1
        coverage = n_with_year / n_total if n_total else 0
        print(f"  → {n_with_year}/{n_total} chunks have years ({coverage:.1%})")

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

    patch_extracted_pkl(ext_p, dry_run=dry_run)
    if faiss_p.exists():
        patch_faiss_caches(faiss_p, dry_run=dry_run)
    else:
        print(f"[skip] FAISS cache 없음: {faiss_p}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="청크 metadata 에 report_year 부착")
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
