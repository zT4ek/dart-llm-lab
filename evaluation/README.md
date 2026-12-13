# 공시 질의응답 평가

[팀 실험 보고서](../vectordb/RAG_RESULT_REPORT.md)의 수치를 기존 결과 CSV에서 다시 계산했습니다. 문항 ID와 유형이 일치하는 200건의 점수만 묶었습니다. 질문, 답변, 문서 본문은 포함하지 않습니다. 다음 명령은 모델을 실행하지 않고 ID 중복, 유형별 건수, 점수 범위를 검사한 뒤 평균을 출력합니다.

```bash
python evaluation/summarize.py
```

## 검색 전후

| 질문 유형 | 문항 수 | LLM 단독 일치 | RAG 일치 | 재정렬 전 근거 포함 | 재정렬 후 근거 포함 |
|---|---:|---:|---:|---:|---:|
| 수치 | 135 | 4 | 101 | 108 | 121 |
| 서술 | 55 | 5 | 28 | 30 | 35 |
| 비교 | 10 | 0 | 9 | 7 | 8 |
| 전체 | 200 | 9 | 138 | 145 | 164 |

![질문 유형별 기준선과 RAG 비교](figures/fig1_rag_effect_by_qtype.png)

수치형은 135건 중 101건이 정답과 일치했습니다. 서술형은 55건 중 28건만 일치해 긴 답변과 여러 문단에 걸친 근거를 점검할 필요가 있습니다. 비교형은 표본이 10개뿐입니다.

[문항별 점수](scores.csv)의 baseline은 Ollama Qwen3.5-27B 단독 실행 기록이고 qwen35는 같은 모델 계열의 RAG 실행입니다. 두 실행은 프롬프트와 추론 환경이 다를 수 있습니다. answer_match는 [문자열·수치 일치 규칙](../vectordb/bench/metrics.py)으로 채점해 사람이 평가한 정확도와 차이가 있습니다. before와 after는 재정렬 전후 문맥에 정답이 포함됐는지를 나타냅니다.

## 모델과 검색 방식 비교

![생성 모델별 일치율](figures/fig2_llm_backbone_by_qtype.png)

| scores.csv 열 | 생성 모델 | 일치율 |
|---|---|---:|
| qwen35 | Qwen3.5-27B | 69% |
| gemma4 | Gemma-4-31B-it | 65% |
| qwen3 | Qwen3-8B | 64% |
| oss_raw → oss_recovered | gpt-oss-20b | 0% → 60% |
| exaone4 | EXAONE-4.0-32B | 48% |

gpt-oss는 원래 파서가 최종 답변 구간을 인식하지 못했습니다. 복구 전후 점수를 따로 보존했습니다.

[청킹 전략 비교](chunking_decision_matrix.md)에서 검색 전용 실험 7종 중 세 방식이 재정렬 후 74%로 동률이었습니다. 표 보존과 헤더 의존성을 고려해 재귀 분할을 선택했습니다. [검색 설정 14종](retrieval_profiles.csv)은 별도의 검색 단독 실험입니다. 50문항 리랭커 비교에서는 BGE가 33건, Qwen3-Reranker-4B가 37건의 근거를 포함했습니다. 실험마다 표본과 구성 요소가 달라 최종 200문항 수치와 직접 비교하기 어렵습니다.

## Qwen3-8B 평가 모델을 사용한 RAGAS 방식 채점

| Context Recall | Context Precision | Faithfulness | Answer Relevance |
|---:|---:|---:|---:|
| 0.814 | 0.859 | 0.865 | 0.735 |

![검색 지표](figures/fig3a_ragas_retriever_by_qtype.png)
![생성 지표](figures/fig3b_ragas_generation_by_qtype.png)

[문맥 평가](../vectordb/bench/eval_ragas_context.py)와 [생성 평가](../vectordb/bench/eval_ragas_local.py)는 모델 판단을 사용합니다. Context Recall은 주장별 근거를 판단하므로 앞서 계산한 정답 포함률과 정의가 다릅니다. 평가 모델과 생성 모델 조합에 따라 편향이 생길 수 있습니다.
