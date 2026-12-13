# DART 재무 RAG — 결과 보고서

> 한국 기업 공시(DART 사업보고서) PDF 대상 RAG 시스템.
> `bench/` **200문항 골든셋**으로 컴포넌트를 하나씩 고정·교체하며 측정한 결과 정리.
> 측정 기준: `bench/dataset_qtyped.jsonl` 200문항.

---

## 집계 근거

[문항별 점수](../evaluation/scores.csv)의 기준은 `stage_a__Qwen_Qwen3.5-27B__qwen3_reranker.csv`의 고유 ID 200개입니다. `recursive`, `hybrid_hierarchical`, `stable` 조건에서 재정렬 뒤 정답 포함은 **164/200 = 0.820**, 답변 일치는 **138/200 = 0.690**입니다. 발표 대본에 0.815로 기재됐다는 별도 기록은 동일 분모·실행인지 확인되지 않아 이 보고서에 합산하지 않았습니다. [집계 방법과 지표 정의](../evaluation/README.md)를 참고하세요.

## 1. 최종 채택 스택 (한눈에)

| 단계 | 채택 | 핵심 이유 |
|---|---|---|
| 청킹 | `recursive` (chunk 800 / overlap 100) | 숫자 절단·serializer 의존 없이 가장 견고 |
| 임베딩 | `Qwen3-Embedding-0.6B` | 한국어/금융 도메인, 경량 |
| **저장** | **FAISS + parent-child docstore** | 검색은 작은 child, 생성은 큰 parent |
| **Retriever** | **hybrid_hierarchical (stable)** | dense+BM25 병합 + 회사/연도 라우팅 |
| **Reranker** | **Qwen3-Reranker-4B** | bge 대비 recall **+8%p** |
| LLM | `Qwen3.5-27B` | answer_match 1위 (0.690) |

**성능 (200문항):** answer_match **0.690** · rerank 후 content_recall **0.820** · 수치질문 **0.748**

---

## 2. 데이터는 어떻게 저장되었나

### 파이프라인
```
PDF ─► 추출(opendataloader-pdf) ─► parent-child 청킹 ─► Qwen 임베딩 ─► FAISS 저장
```

### 저장 구조 — `faiss_db_store/` 4개 파일

| 파일 | 내용 | 역할 |
|---|---|---|
| `index.faiss` (36MB) | **child 청크 임베딩 벡터** | 유사도 검색 대상 |
| `index.pkl` (10MB) | child 청크 본문 + 메타데이터 docstore | 벡터↔문서 매핑 |
| `parent_docs.json` (13MB) | **부모(큰) 청크 본문** | 검색 후 문맥 확장용 |
| `ingested_files.json` | 적재 PDF 목록 | 중복 방지 + 출처 관리 |

### 핵심 설계 포인트
- **Parent-Child 구조**: 작은 child로 *정밀 검색* → 매칭되면 `parent_id`로 연결된 *큰 parent를 LLM에 전달*. 검색 정확도와 답변 문맥을 동시에 확보.
- **풍부한 메타데이터**: 청크마다 `company`, `years`, `report_year`, `page`, `element_type`(표/본문), `section`, `heading_path`, `unit`, `consolidation` 부착 → 검색 단계의 회사/연도 라우팅·표 보강의 기반.
- **중복·출처 관리**: PDF를 `sha256`으로 해시해 `ingested_files.json`에 기록 → 재적재 방지, 출처 추적.
- **표(table)는 분할 안 함**: 재무 수치가 행 중간에서 끊기지 않도록 표는 통째로 한 청크 유지.
- **벤치 캐시**: 실험 시 인덱스를 `sha1(전략|chunk_size|overlap|임베딩ID)` 키로 `faiss_cache/<hash>/`에 캐싱 → 조합만 바꿔 재실험할 때 재빌드 비용 제거.

---

## 3. Retriever — 무엇을 채택했나

### 채택: `hybrid_hierarchical` + `stable` 프로파일
단일 방식이 아니라 **Dense + Lexical(BM25)을 계층적으로 병합**한 하이브리드.

```
질문 ─► query_rewrite (회사/질문유형 분류 + 질의 재작성)
       ├ Dense 검색 : FAISS MMR (λ=0.7)          ← 의미 유사
       └ BM25 검색  : 계층형 + 한글 char n-gram   ← 정확한 단어 일치
       └─► 회사/연도 bucket 라우팅 후 병합
```

### 왜 이렇게 만들었나 — 근본적인 이유

**① Dense 임베딩만으로는 재무 질문을 못 푼다 → BM25를 더한 근본 이유**
임베딩은 문장을 고정 길이 벡터로 *압축*하면서 표면 형태(정확한 숫자·고유 계정과목·드문 토큰)를 잃는다. 그래서 "영업이익", 특정 수치, 회사 고유 용어처럼 **정확히 그 단어가 맞아야 하는** 검색에 약하다. 반대로 BM25(희소·어휘 기반)는 단어 일치엔 강하지만 의미·동의어·패러프레이즈를 전혀 이해 못 한다.
재무 질문은 *두 성질을 동시에* 요구한다 — "실적이 좋아졌나?" 같은 의미 검색과 "영업이익 OO억 원" 같은 정확 일치. **어느 한쪽도 단독으로는 충분하지 않기 때문에** 둘을 합치는 것이 원리적으로 맞는 선택이다. (실제로 numeric/표 질문은 BM25 후보를 dense보다 앞세워 exact hit를 보존한다.)

**② 계층형 bucket 라우팅을 넣은 근본 이유 — "가장 비슷한 문장"이 "다른 회사" 문장일 수 있다**
이 인덱스에는 여러 회사 × 여러 연도 문서가 한데 섞여 있다. 그런데 재무 보고서 문장은 회사가 달라도 표현이 거의 똑같다("매출액은 전년 대비 증가하였습니다"). 즉 **의미적으로 가장 가까운 청크가 정작 엉뚱한 회사 보고서의 문장**일 수 있다(hard negative). 유사도 점수만으로는 이 혼입을 막을 수 없다.
그래서 메타데이터로 `회사+연도 → 회사 → 연도 → 전체` 순의 **하드 제약(라우팅)**을 건다. 의미 유사도가 보장하지 못하는 "정답은 반드시 이 회사 문서 안에 있다"를 구조적으로 강제하는 것.

**③ 한글 char n-gram 보정의 근본 이유**
BM25는 영어식 띄어쓰기 토큰화를 전제하는데, 한국어는 교착어라 조사·어미가 붙어 토큰이 어긋난다. 2~3글자 char n-gram을 더해 부분 일치를 살리고, `2025년`처럼 숫자+한글이 붙은 토큰은 분리해 연도 노이즈를 억제한다.

**④ `stable` 프로파일 고정**
실험 프로파일(`alias_page`, `table_row`, `page_first` 등)은 일부 케이스를 올리는 대신 **다른 케이스에서 회귀(점수 하락)**가 있었다. 검증된 보수적 기본값만 채택.

---

## 4. Reranker — 무엇을 채택했나

### 채택: `Qwen/Qwen3-Reranker-4B` (질문유형별 동적 top-p)
검색된 후보를 질문 유형에 따라 **다르게** 잘라낸다.

| 질문유형 | 후보(fetch_k) → 최종(k) | score 임계 |
|---|---|---|
| numeric (수치) | 15 → 5 | 0.7 (엄격) |
| compare (비교) | 20 → 7 | 0.4 (관대) |
| descriptive (서술) | 15 → 5 | 0.5 |

### 왜 reranker를 두는가 — 근본적인 이유

**① 검색기와 reranker는 역할이 다르다 (2단계 구조의 원리)**
검색기(bi-encoder·BM25)는 질문과 문서를 **따로따로** 인코딩해 점수를 낸다 — 싸고 대량 처리에 유리하지만, 문서 벡터가 질문을 *보지 않고* 만들어지므로 "이 문단이 정말 이 질문에 답하는가"는 거칠게만 판단한다.
reranker는 **cross-encoder**: 질문+문서를 *함께* 모델에 넣어 토큰 단위로 상호 attention을 건다 → 관련성 판단이 훨씬 정밀하다. 대신 후보 수만큼 forward를 돌려 비싸다.
그래서 **"검색기로 넓게 건진 뒤(recall) → reranker로 정밀하게 추린다(precision)"**는 2단계가 RAG의 표준 원리이며, 답변에 들어갈 소수 문서의 품질을 끌어올리는 핵심 단계다.

**② 왜 하필 Qwen3-Reranker-4B인가**
- **같은 계열(Qwen) 통일**: 임베딩·LLM과 같은 Qwen 패밀리라 토크나이저·한국어/금융 도메인 이해가 일관된다. (전 컴포넌트 chat template 검증 완료)
- **점수 캐러브레이션이 동적 top-p와 맞는다**: 이 시스템은 점수 임계(threshold)로 후보를 잘라내는데, **bge-reranker-v2-m3는 정답 청크에 충분히 높은 점수를 주지 못해, 임계 컷에서 정답을 버렸다.** 그 결과 bge는 retrieve-only보다 오히려 **-10%p**. 반면 Qwen reranker는 정답 보존력이 강했다.

### 근거 — 50문항 ablation (reranker만 교체, 나머지 동일)

| Reranker | rerank 후 content_recall |
|---|---|
| **Qwen3-Reranker-4B** | **0.740** |
| bge-reranker-v2-m3 | 0.660 |

- bge 대비 **+8%p**, 그리고 **단방향 우세**(bge가 더 잘 잡은 케이스 0건).

---

## 5. LLM별 평가 결과

**측정 조건 (검색 파이프라인 고정, LLM만 교체):**
`recursive` 청킹 + `Qwen3-Embedding-0.6B` + `hybrid_hierarchical(stable)` + `Qwen3-Reranker-4B` 고정.
→ 5개 모델 모두 **rerank 후 content_recall = 0.820 동일** (검색·리랭킹이 같으므로 차이는 순수 생성 능력 차이).

| 순위 | LLM | answer_match (전체) | numeric (n=135) | descriptive (n=55) | compare (n=10) | 비고 |
|--:|---|--:|--:|--:|--:|---|
| 1 | **Qwen3.5-27B** | **0.690** | **0.748** | 0.509 | 0.900 | **최종 채택** |
| 2 | gemma-4-31B-it | 0.650 | 0.681 | **0.527** | 0.900 | |
| 3 | Qwen3-8B | 0.640 | 0.674 | 0.509 | 0.900 | config 기본값 |
| 4 | gpt-oss-20b | 0.600 \* | 0.637 | 0.473 | 0.800 | harmony 포맷 후처리 복구 후 |
| 5 | EXAONE-4.0-32B | 0.480 | 0.452 | 0.473 | 0.900 | "확인 불가" 57/200→0점 (거절 제외 시 **0.671**) |
| — | EXAONE-4.5-33B | 미평가 | — | — | — | transformers 미지원 → 로드 실패 |

> \* gpt-oss-20b는 raw 집계 시 **0.0** (harmony 포맷 `<|channel|>final` 구분자 미파싱). 답변 복구 후 재채점값 0.600. 정식 통합 시 전용 파서 필요.

**관찰**
- **모델 크기·한국어 특화 ≠ 성능**: 한국어 특화 32B EXAONE가 최하위인데, 비(非)한국어 특화 gemma-4(2위)·Qwen(1위)에 밀림 → 파라미터 수도, 한국어 특화 여부도 순위를 결정짓지 못함.
- **EXAONE 최하위의 실제 원인 = 과도한 거절(보수적 칼리브레이션)**: 200문항 중 **57개(28.5%)를 "확인 불가"로 답해 전부 0점**. **거절을 제외하면 answer_match 0.671**로 사실상 상위권 → 한국어 능력 문제가 아니라, 근거가 조금만 부족해도 답을 포기하는 RAG 답변 칼리브레이션 문제(프롬프트 보강 시 개선 여지 큼).
- **순위를 가른 진짜 요인 = numeric 추출력 + 답변 칼리브레이션**: 1위 Qwen3.5-27B는 수치질문 0.748로 압도적이면서 거절도 적음. 재무 RAG의 핵심이 수치라 이 축이 채택을 좌우.
- **descriptive는 전 모델 공통 약점**(0.47~0.53): LLM 교체로는 한계 → 개선 여지는 검색/데이터 annotation 쪽.
- **compare는 표본이 작음**(n=10) → 0.9 동률, 변별력 낮음(참고용).

---

## 6. RAG 품질 평가 — RAGAS 4지표

헤드라인 최종조건(Qwen3.5-27B, 200문항) 기준 RAGAS 4지표. **두 종류의 측정을 합쳐** 구성한다.

- **검색 2지표(Context Precision/Recall)**: 골든셋(정답·근거 라벨)이 있어 **LLM judge 없이 결정적으로 측정한 벤치 실측값**을 매핑(아래 표 각주). 자가채점보다 신뢰도 높음.
- **생성 2지표(Faithfulness/Answer Relevance)**: 라벨로 직접 못 재므로 **로컬 `Qwen3-8B` judge**로 측정(§아래 caveat).

| 분류 | 지표 | 전체 | numeric (135) | descriptive (55) | compare (10) |
|---|---|--:|--:|--:|--:|
| 검색 | **Context Recall** † | **0.820** | 0.896 | 0.636 | 0.800 |
| 검색 | **Context Precision** ‡ | **0.598** | 0.636 | 0.486 | 0.703 |
| 생성 | **Faithfulness** | **0.865** | 0.842 | 0.900 | 0.975 |
| 생성 | **Answer Relevance** | **0.735** | 0.748 | 0.701 | 0.750 |

> † Context Recall = `content_recall_after_rerank` (리랭킹 후 컨텍스트에 정답 근거가 포함된 비율) — 결정적 벤치 실측.
> ‡ Context Precision = `content_mrr` (정답 근거 청크의 순위 품질, MRR) — 결정적 벤치 실측. RAGAS의 순위 가중 정밀도와 같은 취지의 근사 지표.

**해석**
- **검색 품질**: Context Recall 0.820으로 정답 근거를 약 82% 회수. numeric은 0.896로 강하고, **descriptive가 0.636으로 검색 단계의 최대 약점**(서술형 정답이 여러 문단에 흩어져 회수가 어려움).
- **Context Precision(MRR) 0.598**: 정답 근거가 상위권에 오지만 항상 1위는 아님 — reranker가 추가로 끌어올리는 여지(그래서 rerank 후 recall이 0.725→0.820로 상승).
- **Faithfulness 0.865**: 완전 충실 **157/200(78.5%)**, 부분 28, 0점 15 → 환각 적음.
- **Answer Relevance 0.735**: **25개 noncommittal("확인 불가")이 0점** 처리되어 평균 하락(제외 시 ~0.84).
- 종합: 검색 회수·근거 충실도는 높고(0.82/0.87), **약점은 ① descriptive 검색 ② 답변 거절(Answer Relevance)** 두 곳에 집중.

> ⚠️ **해석 주의 (생성 2지표 한정 caveat)**
> 1. **자가채점 편향**: judge가 생성기와 같은 Qwen 계열(8B)이라 관대할 수 있음 → **절대값보다 질문유형 간 상대 비교·경향**으로 해석 권장.
> 2. **컨텍스트 재현**: 헤드라인 그대로가 아니라 동일 파이프라인을 LLM 없이 재현(20h 답변 재생성 회피). query_rewrite(27B)·retriever-head 보존은 생략 → 일부 케이스에서 다소 **보수적(낮게)** 측정될 수 있음.
> 3. 검색 2지표는 위 영향 없는 결정적 벤치값. 재현 스크립트: 생성지표 [bench/eval_ragas_local.py](bench/eval_ragas_local.py)(결과 `bench/results/ragas_local_qwen3_8b.csv`), 검색지표 [bench/sweep.py](bench/sweep.py)(결과 `bench/results/stage_a__Qwen_Qwen3.5-27B__qwen3_reranker.csv`).

---

## 7. 한 줄 결론

> **PDF → parent-child 청킹 → Qwen FAISS 저장 → 하이브리드(dense+계층BM25) 검색 → Qwen3-Reranker-4B 재정렬 → Qwen3.5-27B 생성.**
> 저장은 "작게 검색 + 크게 생성"의 parent-child, 검색은 *임베딩의 표면형 손실*과 *회사 혼입*을 동시에 메우는 하이브리드+라우팅, 리랭커는 *cross-encoder의 정밀도*와 *정답 보존 캐러브레이션*이 검증된 Qwen 계열을 채택했다.

---

## 부록 A. 평가 지표 정의

RAG 평가의 일반적(RAGAS 계열) 지표 정의는 다음과 같다.

### A.1 검색(Retrieval) 지표 — *필요한 정보를 정확·풍부하게 가져왔는가*

| 지표 | 측정 질문 | 계산 방식 | 방향 |
|---|---|---|---|
| Context Precision@k | 관련 문서가 상위에 잘 배치됐나? | $\dfrac{\sum_{i=1}^{k}(P@i \times \text{rel}(i))}{\text{관련 문서 수}}$ | ↑ (0~1) |
| Context Recall | 정답에 필요한 정보가 컨텍스트에 다 들어왔나? | $\dfrac{\text{컨텍스트로 설명되는 정답 문장 수}}{\text{전체 정답 문장 수}}$ | ↑ (0~1) |

### A.2 생성(Generation) 지표 — *가져온 정보로 정확·논리적 답변을 만들었는가*

| 지표 | 측정 질문 | 계산 방식 | 방향 |
|---|---|---|---|
| Faithfulness | 답변이 컨텍스트에만 근거하나? (환각 방지) | $\dfrac{\text{근거 있는 주장 수}}{\text{답변 내 전체 주장 수}}$ | ↑ (0~1) |
| Answer Relevance | 답변이 질문 의도에 부합하나? | $\cos(\text{원질문},\ \text{예측질문})$ | ↑ (0~1) |

### A.3 본 벤치마크 실측 지표와의 매핑

> 본 보고서의 수치는 위 RAGAS 표준 지표가 아니라, 아래 자체 벤치 지표로 측정한 값이다.
> (200문항 골든셋 기반, 정답·근거 page가 라벨링돼 있어 LLM-judge 없이 결정적으로 채점)

| RAGAS 표준 지표 | 본 벤치 대응 지표 | 측정 | 비고 |
|---|---|:--:|---|
| Context Recall | `content_recall_after_rerank` (0.820) | ✅ | §6 — rerank 후 컨텍스트에 정답 근거 포함 비율(결정적) |
| Context Precision | `content_mrr` (0.598) | ✅ | §6 — 정답 근거 청크 순위 품질(MRR), 결정적 |
| (답변 정확도) | `answer_match` (0.690) | ✅ | 정답 substring/수치 일치 — RAGAS엔 없는 별도 지표 |
| Faithfulness | local judge (0.865) | ✅ | §6 — Qwen3-8B judge, claim 단위 근거 검증 |
| Answer Relevance | local judge (0.735) | ✅ | §6 — 질문 역생성 + 코사인 |

> **해석 주의**: `answer_match`는 단위 표기 차이(`267,029억 원` vs `26,702,901,249`)를 miss로 잡을 수 있어 실제 정확도는 측정값보다 높을 수 있다. Faithfulness/Answer Relevance는 §6에서 로컬 Qwen judge로 측정(자가채점·컨텍스트 재현 caveat 동반).

### A.4 RAGAS 표준 4지표 교차검증 (2026-06-03 추가)

> 위 결정적 프록시와 **별개로**, 4개 지표를 모두 동일한 local Qwen3-8B judge로 RAGAS 방식 채점한 결과(n=200, 비결정적·자가채점 caveat). Context Recall = claim attribution, Context Precision = rank-weighted avg precision(MAP). 원본: `bench/results/ragas_context_qwen3_8b.csv`·`ragas_local_qwen3_8b.csv`, 유형별 정리: `bench/results/analysis/ragas_standard_by_qtype.md`.

| 분류 | 지표 | numeric (135) | descriptive (55) | compare (10) | 전체 |
|---|---|:--:|:--:|:--:|:--:|
| Retriever | Context Recall | 0.788 | 0.870 | 0.867 | 0.814 |
| Retriever | Context Precision | 0.837 | 0.899 | 0.925 | 0.859 |
| Generation | Faithfulness | 0.842 | 0.900 | 0.975 | 0.865 |
| Generation | Answer Relevance | 0.748 | 0.701 | 0.750 | 0.735 |

> **결정적 프록시와의 차이**: RAGAS Context Recall(0.814)은 `content_recall_after_rerank`(0.820)와 거의 일치하나, RAGAS Context Precision(MAP, 0.859)은 `content_mrr`(0.598)와 측정 정의가 달라 큰 차이를 보인다. 유형별 패턴도 뒤바뀐다 — 결정적 프록시에선 descriptive가 검색 골짜기였지만, RAGAS judge 기준에선 **numeric이 검색 최저**(CR 0.788)이고 descriptive/compare가 더 높다. 시각화: `fig3a_ragas_retriever_by_qtype`·`fig3b_ragas_generation_by_qtype`.


## 부록 B. 질문 유형별 결과

![LLM 단독과 RAG](../evaluation/figures/fig1_rag_effect_by_qtype.png)

![생성 모델 비교](../evaluation/figures/fig2_llm_backbone_by_qtype.png)

두 번째 그림에서 일부 표식이 겹칩니다. 정확한 값은 5절 표에 있으며 gpt-oss는 응답 복구 후 수치입니다.

![문맥 평가](../evaluation/figures/fig3a_ragas_retriever_by_qtype.png)

![생성 평가](../evaluation/figures/fig3b_ragas_generation_by_qtype.png)
