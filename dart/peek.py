"""
dart_reports.jsonl 뷰어
사용법:
  python peek.py              # 첫 번째 레코드
  python peek.py 5            # 5번째 레코드 (0-indexed)
  python peek.py 5 500        # 5번째 레코드, 섹션 미리보기 500자
"""
import json, sys

JSONL = "./dart_reports.jsonl"
idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
preview_len = int(sys.argv[2]) if len(sys.argv) > 2 else 200

i = -1
with open(JSONL) as f:
    for i, line in enumerate(f):
        if i == idx:
            rec = json.loads(line)
            break
    else:
        print(f"레코드 {idx}번이 없습니다 (총 {i+1}개)")
        sys.exit(1)

print("=" * 60)
print("기업 정보")
print("=" * 60)
print(f"  기업명     : {rec['corp_name']}")
print(f"  corp_code  : {rec['corp_code']}")
print(f"  stock_code : {rec['stock_code']}")
print(f"  보고서명   : {rec['report_name']}")
print(f"  접수번호   : {rec['rcept_no']}")
print(f"  연도       : {rec['year']}")
print(f"  수집일시   : {rec['collected_at']}")

financials = rec.get("financials", {})
if financials:
    print()
    print("=" * 60)
    print("재무 데이터")
    print("=" * 60)
    for k, v in financials.items():
        print(f"  {k}: {v}")

print()
print("=" * 60)
print("섹션 구성")
print("=" * 60)
for key, val in rec.get("sections", {}).items():
    text = str(val)
    preview = text[:preview_len].strip().replace("\n", " / ")
    print(f"  [{key}]  {len(text):,}자")
    print(f"    {preview}")
    print()
