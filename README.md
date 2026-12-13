# DART 공시 PDF 질의응답 서비스

기업 사업보고서를 올리고 재무 수치나 사업 내용을 질문하면 답변과 함께 **근거 문서, 페이지, 발췌문**을 보여주는 졸업작품입니다. 예를 들어 ‘지난해 매출액은 얼마인가요?’라고 물은 뒤 ‘영업이익은요?’라고 이어서 질문하고, 답변에 표시된 원문에서 단위와 기준 연도를 확인할 수 있습니다.

[서비스 구현](model_pipeline/) · [평가 결과](evaluation/) · [검색 엔진](vectordb/) · [개인 작업](dart/) · [참고 자료](vectordb/REFERENCES.md)

## 팀 프로젝트와 개인 기여

**개인 담당 업무**는 모델 테스트와 평가 공동 수행입니다. 모델별 답변 일치율과 검색 성능은 팀 실험 결과로 표시합니다.

팀은 공시 PDF를 검색하고 출처를 표시하는 RAG 서비스를 개발했습니다. 이 저장소는 공동 구현과 개인 작업을 함께 정리한 포트폴리오입니다.

| 구분 | 작업과 근거 |
|---|---|
| zT4ek 개인 커밋 | [상장사 목록과 배치 수집](https://github.com/jeonghoonkang/vectordb/commit/8919f0418a8333f696d7bf4442f60a9973f9132d), [Qwen 질의응답](https://github.com/jeonghoonkang/vectordb/commit/1e4bbadba2534ddb25e72d2f8c5987018d31a118), [Gemma 다운로드](https://github.com/jeonghoonkang/vectordb/commit/540d0ea4fdd17915e7caf9dade4ba5eba4ac9a9b)와 [터미널 추론](https://github.com/jeonghoonkang/vectordb/commit/7cb485fddfbc34c1dae40ae56747f623d845de3b) |
| 개인 작업 폴더에서 확장 | [OpenDART 수집기](dart/)가 정기공시를 선택하고 표와 재무 항목을 JSONL로 정리합니다. 원본 팀 Git에 없던 로컬 파일도 포함합니다. |
| 팀 공동 구현 | [초기 PDF 처리](prototype/), [검색 및 실험](vectordb/), [챗봇과 서비스](model_pipeline/), [평가 결과](evaluation/) |
| 독립 실습 | [Qwen 앱](qwen/app.py)과 [Gemma 실습·학습 기록](experiments/)은 최종 서비스와 별도로 실행합니다. |

## 문서에서 답변까지

```mermaid
flowchart LR
    A[공시 PDF] --> B[본문과 표 추출]
    B --> C[부모·자식 청크]
    C --> D[FAISS 벡터 검색]
    C --> E[BM25 키워드 검색]
    Q[질문과 대화 이력] --> F[기업·연도·질문 유형]
    F --> D
    F --> E
    D --> G[후보 병합과 재정렬]
    E --> G
    G --> H[근거 기반 답변과 출처]
```

기업명과 연도, 재무 용어를 찾는 키워드 검색과 의미가 비슷한 문장을 찾는 벡터 검색을 결합했습니다. 작은 청크와 부모 문맥을 함께 저장하며 검색 모드에 따라 문맥을 확장합니다. 최종 앱은 PDF에서 직접 인덱스를 구축합니다. OpenDART API 키는 별도 수집기를 실행할 때만 필요합니다.

## 200문항 평가

| 지표 | 결과 |
|---|---:|
| Qwen3.5-27B 단독 답변 일치율 | 4.5% (9/200) |
| Qwen3.5-27B + RAG 답변 일치율 | **69.0% (138/200)** |
| 재정렬 전후 정답 근거 포함률 | 72.5% → **82.0%** |

기존 팀 실험에서 저장한 점수를 재집계했습니다. 일치율은 문자열과 수치 규칙으로 측정했습니다. 수치형은 74.8%(135건), 서술형은 50.9%(55건), 비교형은 90.0%(10건)입니다. 별도의 50문항 실험에서는 BGE를 Qwen3-Reranker-4B로 교체했을 때 근거 포함률이 66%에서 74%로 8%p 올랐습니다. [문항별 점수와 한계](evaluation/) · [상세 보고서](vectordb/RAG_RESULT_REPORT.md)

## 실행

Python 3.11 기준입니다. 저장소 루트에서 아래 명령으로 모델 없이 결과와 서비스 응답 처리를 확인할 수 있습니다.

```bash
python evaluation/summarize.py
python -m unittest discover -s model_pipeline
```

### PDF 챗봇

Java 런타임과 OpenAI 호환 모델 서버가 필요합니다. 기본값은 로컬 Ollama의 qwen3.5:27b입니다. 실행 중인 서버에 모델이 준비되어 있어야 합니다. 다른 서버나 모델은 [환경 설정](model_pipeline/rag_core/settings.py)의 VLLM_BASE_URL과 VLLM_MODEL로 지정합니다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r model_pipeline/requirements.txt
python model_pipeline/check_index.py
streamlit run model_pipeline/app.py
```

사이드바에서 PDF를 올리고 인덱스를 만든 뒤 질문하세요. 임베딩과 재정렬 모델은 처음 사용할 때 내려받습니다. 메모리와 디스크가 충분한 환경을 권장합니다. 인덱스에는 문서 본문이 남으므로 신뢰하는 로컬 환경에서 직접 만든 인덱스만 사용하세요. 외부 모델 서버를 설정하면 질문과 근거가 해당 서버로 전송됩니다.

[서비스 구조와 설정](model_pipeline/README.md) · [백엔드 연동](model_pipeline/BACKEND_HANDOFF.md) · [새 데이터로 평가하기](vectordb/README.md)

## 출처와 배포 범위

[원본 팀 저장소](https://github.com/jeonghoonkang/vectordb)와 공동 작업공간의 후속 구현을 정리했습니다. 초기 팀 저장소의 [BSD 3-Clause 고지](LICENSE)를 유지합니다. 후속 공동 작업의 저작자별 권리와 모델별 이용 조건은 별도 확인이 필요합니다. 원본 공시, 전체 질문·답변, 개인 인증 정보, 모델 가중치와 인덱스는 제외했습니다.
