# DART 공시 수집과 로컬 LLM 실험

공시 원문을 검색에 쓸 수 있는 형태로 가공하는 수집기와 로컬 언어 모델의 응답을 확인하는 Streamlit 앱입니다. 두 프로그램은 독립적으로 실행합니다. Qwen 앱은 수집한 공시를 자동으로 참조하지 않습니다.

## 1. [DART 수집기](dart/fetch.py)

기업별로 최근 3개 연도의 정기공시를 조회합니다. 본문이 없는 첨부정정은 제외하고 사업보고서를 우선 선택합니다. 표를 평문으로 바꿀 때 열 제목을 값 앞에 붙여 숫자의 의미를 보존합니다.

| 구분 | 매출액 |
| --- | ---: |
| 국내 | 1,234 |

위 예시 행은 `구분: 국내, 매출액: 1,234`로 변환됩니다. JSONL 한 줄에 기업 코드, 연도, 접수번호, 섹션별 본문, 재무 항목과 검색용 평문을 저장합니다. 재실행 시 이미 저장한 기업과 연도 조합을 건너뜁니다.

### 실행

Python 3.11과 Bash 기준입니다. 기본 대상은 삼성전자 한 곳이며 [fetch.py](dart/fetch.py)의 `TARGET_COMPANIES`에서 변경할 수 있습니다. 빈 목록은 전체 상장사를 조회합니다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r dart/requirements.txt
python -m unittest discover -s dart
read -rs -p "OpenDART API key > " DART_API_KEY
export DART_API_KEY
python dart/targets.py
python dart/fetch.py
unset DART_API_KEY
```

실행한 폴더에 상장사 목록 `dart_target_universe.csv`와 수집 결과 `dart_reports.jsonl`이 생성됩니다. 병합 셀이 있는 복잡한 표는 열과 값이 어긋날 수 있어 접수번호로 원문을 대조해야 합니다.

## 2. [Qwen 질의응답 앱](qwen/app.py)

첫 질문을 제출하면 기본 모델 `Qwen/Qwen1.5-1.8B-Chat`을 내려받습니다. 이후에는 캐시된 모델을 재사용합니다. 화면에서 실행 장치와 모델 준비 시간을 제외한 답변 생성 시간을 확인할 수 있습니다.

```bash
pip install -r qwen/requirements.txt
streamlit run qwen/app.py
```

다른 채팅 모델을 사용하려면 실행 전에 `QWEN_MODEL`에 Hugging Face 모델 ID나 로컬 경로를 지정합니다. CPU 실행은 느릴 수 있습니다.

## 출처

[팀 프로젝트의 개인 작업 폴더](https://github.com/jeonghoonkang/vectordb/tree/main/team/youngtaek_kim)를 바탕으로 수집기와 데모를 정리했습니다. 원본 데이터와 모델 가중치는 포함하지 않습니다. [BSD 3-Clause 라이선스](LICENSE)
