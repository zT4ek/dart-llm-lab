# OpenDART 수집기

저장소 루트에서 실행합니다. Bash 입력은 화면에 표시되지 않습니다.

```bash
pip install -r dart/requirements.txt
python -m unittest discover -s dart
read -rs -p "OpenDART API key > " DART_API_KEY
export DART_API_KEY
python dart/targets.py
python dart/fetch.py
unset DART_API_KEY
python dart/peek.py 0
python dart/verify.py
python dart/check_test.py
```

- targets.py는 종목코드가 있는 기업을 골라 dart_target_universe.csv에 씁니다.
- fetch.py는 기본값으로 삼성전자 한 곳의 최근 3개 연도를 조회합니다. TARGET_COMPANIES가 빈 목록이면 전체 상장사를 조회하므로 호출량에 주의하세요.
- 본문이 없는 첨부정정을 제외하고 사업보고서를 우선합니다. 표의 열 제목과 값을 연결해 검색용 평문을 만들고 섹션과 재무 항목을 dart_reports.jsonl에 기록합니다. 병합 셀이 복잡한 표는 원문을 대조하세요.
- peek.py는 한 건, verify.py는 표본, check_test.py는 모든 레코드의 섹션 크기와 재무 항목을 표시합니다. 중단한 수집을 재개하기 전에 마지막 줄까지 정상 JSON인지 확인하세요.
- batch_crawler.py는 초기 3개사 원문 다운로드 실험입니다. API 키와 상장사 CSV가 필요합니다. 기본 수집 과정에서는 생략합니다.

이 JSONL은 별도 수집 결과입니다. 최종 RAG 앱은 사용자가 올린 공시 PDF에서 직접 인덱스를 만듭니다.
