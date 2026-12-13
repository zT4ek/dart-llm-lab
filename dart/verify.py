import json

with open("dart_reports.jsonl") as f:
    records = [json.loads(l) for l in f]

samples = [records[i] for i in sorted({0, 50, 100, len(records)-1}) if 0 <= i < len(records)]

for r in samples:
    fins = r.get("financials", {})
    fin_div = fins.get("재무제표구분", "X")
    fin_items = {k: v for k, v in fins.items() if k != "재무제표구분"}
    print(f"=== {r['corp_name']} {r['year']} | {r['report_name']} ===")
    print(f"재무({fin_div}): {fin_items}")
    for sec_name, sec_text in r.get("sections", {}).items():
        preview = sec_text[:150].replace("\n", " / ")
        print(f"  [{sec_name}] {len(sec_text):,}자: {preview}")
    print()
