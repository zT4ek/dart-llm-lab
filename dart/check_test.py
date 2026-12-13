import json

import sys

with open(sys.argv[1] if len(sys.argv) > 1 else "dart_reports.jsonl", encoding="utf-8") as f:
    records = [json.loads(l) for l in f]

for r in records:
    fins = r.get("financials", {})
    sec_keys = list(r.get("sections", {}).keys())
    sec_sizes = [f"{len(v):,}자" for v in r.get("sections", {}).values()]
    fin_div = fins.get("재무제표구분", "X")
    fin_items = {k: v for k, v in fins.items() if k != "재무제표구분"}

    print(f"{r['corp_name']} {r['year']} | {r['report_name']}")
    print(f"  섹션: {list(zip(sec_keys, sec_sizes))}")
    print(f"  재무({fin_div}): {fin_items}")
    print()
