"""dataset 의 qtype 을 numeric/string → numeric/compare/descriptive 로 재분류.

이유
----
production 의 [query_rewrite._classify_question](../query_rewrite.py)가 정규식으로
runtime qtype 을 결정하고, 이 라벨이 [config.RERANK_BY_TYPE](../config.py)을 통해
retrieval/rerank 파라미터를 정한다. 그런데 이 분류는 매 호출마다 정규식을 새로
돌려서 noise/실수에 취약하고, 평가 시에도 dataset 에 명시적 라벨이 없어 추후
수정이 어렵다. 이 스크립트는:

  1) 모든 질문에 정규식 분류 결과를 기본값으로 박아 dataset 의 qtype 필드를 갱신
  2) 원본 qtype(numeric/string) 은 qtype_legacy 로 보존
  3) qtype_source 필드에 'regex' / 'manual' 등 출처 표기

이후 사람이 dataset 을 직접 편집해 qtype_source='manual' 로 표시하면 향후 재실행
시에도 그 라벨이 우선되도록 하면 된다 (추가 옵션).

평가 sweep 에서는 `--use-dataset-qtype` 플래그를 켜면 [bench/runner.py](runner.py) 가
runtime 정규식 대신 이 dataset.qtype 을 그대로 사용한다.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

# query_rewrite._classify_question 와 동일한 정규식 — 동기화 필수.
_NUMERIC_RE = re.compile(
    r"매출|영업이익|당기순이익|순이익|자산|부채|자본|현금|%|증감|전년|얼마|몇|수익|비용|금액|규모"
    r"|주당이익|주당순이익|EPS|주당|배당|발행주식|주식수|주식총수|총수|총주식"
)
_COMPARE_RE = re.compile(r"비교|차이|변화|추이|대비|증가|감소|왜|이유|원인|리스크|분석")


def _regex_classify(question: str) -> str:
    if _COMPARE_RE.search(question):
        return "compare"
    if _NUMERIC_RE.search(question):
        return "numeric"
    return "descriptive"


def main(
    dataset_path: str = "bench/dataset_corrected.jsonl",
    output_path: str = "bench/dataset_qtyped.jsonl",
    preserve_manual: bool = True,
):
    in_p = Path(dataset_path)
    out_p = Path(output_path)
    if not in_p.is_absolute():
        in_p = Path.cwd() / dataset_path
    if not out_p.is_absolute():
        out_p = Path.cwd() / output_path

    counts_before: Counter = Counter()
    counts_after: Counter = Counter()
    written = 0
    preserved = 0

    with open(in_p, encoding="utf-8") as fin, open(out_p, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            old_qtype = q.get("qtype", "")
            counts_before[old_qtype] += 1

            # qtype_legacy 보존
            if "qtype_legacy" not in q:
                q["qtype_legacy"] = old_qtype

            # 사람이 직접 표시한 qtype_source='manual' 라벨은 보존
            if preserve_manual and q.get("qtype_source") == "manual" \
                    and q.get("qtype") in {"numeric", "compare", "descriptive"}:
                preserved += 1
                counts_after[q["qtype"]] += 1
                fout.write(json.dumps(q, ensure_ascii=False) + "\n")
                written += 1
                continue

            new_qtype = _regex_classify(q.get("question", ""))
            q["qtype"] = new_qtype
            q["qtype_source"] = "regex"
            counts_after[new_qtype] += 1
            fout.write(json.dumps(q, ensure_ascii=False) + "\n")
            written += 1

    print(f"[저장] {out_p} ({written} rows, manual 보존 {preserved})")
    print(f"\n[변경 전 qtype 분포]")
    for k, v in counts_before.most_common():
        print(f"  {k}: {v}")
    print(f"\n[변경 후 qtype 분포]")
    for k, v in counts_after.most_common():
        print(f"  {k}: {v}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="dataset qtype 재분류")
    p.add_argument("--dataset-path", default="bench/dataset_corrected.jsonl")
    p.add_argument("--output-path", default="bench/dataset_qtyped.jsonl")
    p.add_argument(
        "--no-preserve-manual",
        action="store_true",
        help="qtype_source='manual' 인 항목도 정규식으로 덮어씀 (기본: 보존).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        dataset_path=args.dataset_path,
        output_path=args.output_path,
        preserve_manual=not args.no_preserve_manual,
    )
