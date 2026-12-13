"""골든셋 expected_pages를 ground_truth 가 실제 등장하는 페이지로 자동 보정.

원래 dataset.jsonl 의 expected_pages는 annotator가 손으로 매긴 값이라 PDF
물리 페이지(extractor의 metadata.page)와 어긋난 항목이 다수 있음 — 특히 한국어
PDF 회사들. 이 스크립트는 추출된 청크 텍스트를 기준으로:

  - GT 정규화 substring 일치 (string answer)
  - GT 수치가 모두 등장 (numeric answer; bench/metrics.numbers_match 동일 규칙)

위 둘 중 하나라도 만족하는 페이지를 모아 expected_pages_auto 로 기록한다.

출력 dataset 형태(JSONL):
  - 기존 필드 보존
  - expected_pages: 자동 검출 결과로 *교체* (검출 실패 시 원본 유지)
  - expected_pages_orig: 원본 보관용
  - expected_pages_auto_status: "found"/"keep_original"/"empty_after_search"

원본 파일은 건드리지 않고 새 파일을 출력한다.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from bench.metrics import normalize_answer, numbers_match  # noqa: E402


_BENCH_DIR = Path(__file__).resolve().parent
_DEFAULT_CACHE = _BENCH_DIR / "cache" / "extracted_docs.pkl"


# 골든셋 company 값 → source 파일명(prefix) 매핑.
# extractor 가 channel 별로 다른 normalization을 출력하지만 회사 식별 키는 source path.
COMPANY_TO_SOURCE_HINT = {
    "현대자동차": "현대자동차",
    "한화에어로스페이스": "한화에어로스페이스",
    "sk하이닉스": "sk하이닉스",
    "samsung": "samsung",
}


def _build_company_pages(docs: list) -> dict[str, dict[int, str]]:
    """company → page → 해당 페이지의 모든 청크를 합친 텍스트.

    company 식별은 metadata.source 경로의 NFC 정규화 + lower-case 기준
    substring. extractor가 metadata.company 를 채우지 않는 현 상태 회피.
    """
    by_company_page: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for d in docs:
        meta = d.metadata or {}
        src = unicodedata.normalize("NFC", str(meta.get("source", ""))).lower()
        page = meta.get("page")
        if not isinstance(page, int):
            continue
        for company, hint in COMPANY_TO_SOURCE_HINT.items():
            if hint.lower() in src:
                by_company_page[company][page].append(d.page_content or "")
                break
    return {co: {p: "\n".join(texts) for p, texts in pages.items()}
            for co, pages in by_company_page.items()}


def _find_gt_pages(
    company_pages: dict[int, str],
    ground_truth: str,
) -> list[int]:
    """ground_truth 가 등장하는 page 번호 목록(정렬). 없으면 빈 리스트."""
    if not company_pages or not ground_truth:
        return []
    norm_gt = normalize_answer(ground_truth)
    hits: list[int] = []
    for page, text in company_pages.items():
        if norm_gt and norm_gt in normalize_answer(text):
            hits.append(page)
            continue
        if numbers_match(text, ground_truth):
            hits.append(page)
    return sorted(hits)


def main(
    dataset_path: str = "bench/dataset.jsonl",
    extracted_cache: str | None = None,
    output_path: str = "bench/dataset_corrected.jsonl",
    max_pages_per_q: int = 12,
):
    cache = Path(extracted_cache) if extracted_cache else _DEFAULT_CACHE
    if not cache.exists():
        raise FileNotFoundError(f"추출 캐시 없음: {cache}. sweep 한번 돌려서 만들어 두세요.")

    print(f"[로드] {cache}")
    with open(cache, "rb") as f:
        docs = pickle.load(f)
    print(f"  → {len(docs)} Documents")

    company_pages = _build_company_pages(docs)
    print(f"[회사 매핑] {[(c, len(p)) for c,p in company_pages.items()]}")

    in_path = Path(dataset_path)
    if not in_path.is_absolute():
        in_path = _PROJECT_ROOT / dataset_path
    out_path = Path(output_path)
    if not out_path.is_absolute():
        out_path = _PROJECT_ROOT / output_path

    counts = {"found_match": 0, "no_change": 0, "replaced": 0, "merged": 0,
              "keep_original_no_hits": 0, "company_unknown": 0}
    written = 0

    with open(in_path, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            company = q.get("company", "")
            orig_pages = q.get("expected_pages", []) or []
            gt = q.get("ground_truth", "")

            pages_for_company = company_pages.get(company, {})
            if not pages_for_company:
                q["expected_pages_orig"] = orig_pages
                q["expected_pages_auto_status"] = "company_unknown"
                counts["company_unknown"] += 1
                fout.write(json.dumps(q, ensure_ascii=False) + "\n")
                written += 1
                continue

            auto_pages = _find_gt_pages(pages_for_company, gt)[:max_pages_per_q]
            q["expected_pages_orig"] = orig_pages

            if not auto_pages:
                # GT 자체가 PDF에서 발견 안 됨 — 원본 보존 (annotator 의도 신뢰).
                q["expected_pages_auto_status"] = "keep_original_no_hits"
                counts["keep_original_no_hits"] += 1
            else:
                orig_set = set(orig_pages)
                auto_set = set(auto_pages)
                if orig_set == auto_set:
                    q["expected_pages_auto_status"] = "no_change"
                    counts["no_change"] += 1
                elif orig_set & auto_set:
                    # 부분 겹침 — auto 결과로 대체 (원본보다 정확할 가능성 높음).
                    q["expected_pages"] = auto_pages
                    q["expected_pages_auto_status"] = "merged"
                    counts["merged"] += 1
                else:
                    # 완전 불일치 — auto 결과로 대체.
                    q["expected_pages"] = auto_pages
                    q["expected_pages_auto_status"] = "replaced"
                    counts["replaced"] += 1
                counts["found_match"] += 1

            fout.write(json.dumps(q, ensure_ascii=False) + "\n")
            written += 1

    print(f"\n[저장] {out_path} ({written} rows)")
    print("[변경 통계]")
    for k, v in counts.items():
        print(f"  {k:30s} {v}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="expected_pages 자동 보정")
    p.add_argument("--dataset-path", default="bench/dataset.jsonl")
    p.add_argument("--extracted-cache", default=None,
                   help="기본: bench/cache/extracted_docs.pkl")
    p.add_argument("--output-path", default="bench/dataset_corrected.jsonl")
    p.add_argument("--max-pages-per-q", type=int, default=12,
                   help="질문 1개당 보정 페이지 상한 (너무 많은 페이지 매칭은 무의미한 경우)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        dataset_path=args.dataset_path,
        extracted_cache=args.extracted_cache,
        output_path=args.output_path,
        max_pages_per_q=args.max_pages_per_q,
    )
