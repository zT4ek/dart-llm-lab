# 벤치마크 실행 안내

[설치 및 명령 예시](../README.md)대로 `vectordb/`에서 실행합니다. 예제의 입력 인자는 `--pdf-folder ./pdf --dataset-path bench/example.jsonl`이며 결과는 `bench/results_demo/stage_a__Qwen_Qwen3-8B.csv`입니다. 기본 임베딩은 Qwen3-Embedding-0.6B, 예제 리랭커는 Qwen3-Reranker-4B입니다. 예제 생성 모델 Qwen3-8B와 최종 선정 모델 Qwen3.5-27B를 구분하세요.

[JSONL 예시 3건](example.jsonl)은 한 줄에 한 문항입니다.

| 필드 | 의미 |
|---|---|
| qid | 중복 없는 문자열 ID |
| company | 회사 이름 또는 회사 필터에 사용할 라벨 |
| qtype | numeric, descriptive, compare 중 하나 |
| question, ground_truth | 질문과 기준 답변 문자열 |
| expected_sources | 근거 PDF 파일명 배열 |
| expected_pages | 1부터 시작하는 실제 PDF 페이지 정수 배열 |

> 아래 내용은 팀 실험 당시 기록입니다. 원본 PDF, 캐시, 전체 질문과 답변은 제외했습니다. 현재 실행 방법은 [실험 안내](../README.md)를 참고하세요.

## 1. 개요

이 디렉터리는 한국 기업 재무 PDF(DART) RAG 프로젝트 [vectordb](../)의 성능을 측정하기 위한 별도 벤치마크 환경이다. 두 가지를 측정한다.

- 청킹 방식 7종 비교
- 위 비교에서 이긴 청킹에 대한 LLM/검색 전략 추가 비교

메인 파이프라인은 [main.py](../main.py)와 [model_loader.py](../model_loader.py)에서 보듯 Streamlit(`@st.cache_resource`, `st.session_state`)에 강하게 묶여 있어 헤드리스 배치 평가가 어렵다. 따라서 `bench/` 하위에서는 Streamlit 의존을 제거한 헤드리스 러너로 다시 구성한다.

## 2. 폴더 구조

```
vectordb/bench/
├── README.md          # 이 문서
├── chunkers.py        # 청킹 함수 (통일 인터페이스)
├── financial_terms.py # stable/experimental BM25 금융 용어 확장
├── runner.py          # streamlit 제거한 RAG 함수
├── sweep.py           # 매트릭스 실행 + 인덱스 캐싱
├── metrics.py         # retrieval 메트릭 + RAGAS wrapper
├── dataset.jsonl      # 골든셋
├── results/           # 실험 결과 CSV
├── cache/             # 추출된 Document pickle 캐시
└── faiss_cache/       # 청킹 전략별 FAISS 인덱스 캐시
```

## 3. 비교할 청킹 방식 7종

### 3.1. `current`

현재 메인 파이프라인의 baseline이다. 추출 단계 → `(source, page, section, heading_path)` 그룹화 → parent(1600/200) RCTS → child(500/80) RCTS, 표는 분할 없음. 옵션 A에서는 child 청크만 인덱싱한다.

- 장점: 페이지·섹션·heading_path 메타데이터를 활용해 같은 문맥 단위로 parent를 키운 뒤 child로 정밀 검색이 가능.
- 단점: 구현이 가장 복잡하고 parent-child 매핑 유지 비용이 크다.
- 코드 참조: [vector_store.py `_build_parent_child_documents`](../vector_store.py#L176-L264), [vector_store.py `split_documents`](../vector_store.py#L126-L173).

### 3.2. `section`

heading_path 기반으로 그룹화한 뒤 hard-cap만 적용한다 (RCTS 없음). 섹션이 chunk_size를 초과하면 그대로 두거나 hard split.

- 장점: 각 청크가 하나의 완성된 주제를 담는다.
- 단점: 섹션이 길면 LLM Context Window 초과 위험.
- 코드 참조: 섹션 그룹화는 [pdf_extractor.py `split_documents_by_section`](../pdf_extractor.py#L484-L545)과 [pdf_extractor.py `_update_heading_path`](../pdf_extractor.py#L292-L310)의 동작을 따른다.

### 3.3. `recursive`

섹션 정보를 무시한 순수 RCTS 단일 적용. 구분자 우선순위는 `["\n\n", "\n", " ", ""]`.

- 장점: 구분자 우선순위로 분할해 문맥 단절을 최소화.
- 단점: 섹션 경계를 모르므로 서로 다른 주제가 같은 청크에 섞일 수 있음.

### 3.4. `recursive_context`

`recursive` 결과에 짧은 문맥 헤더를 붙이는 dense-retrieval 실험이다. recall metric 오염을 피하기 위해 page/report_year 같은 숫자 metadata는 제외하고 회사·섹션명만 사용한다.

- 장점: 같은 금액·비율 표현이 여러 표/섹션에 반복되는 금융 PDF에서 dense embedding이 섹션 의미를 잃는 문제를 줄일 수 있음.
- 단점: 헤더가 너무 강하면 본문 lexical signal을 희석할 수 있으므로 `recursive`와 분리해 평가한다.

### 3.5. `recursive_table_context`

`recursive_context`의 보수적 변형이다. descriptive 본문 청크의 순서 회귀를 피하기 위해 문맥 헤더를 표 청크에만 붙인다.

- 장점: 수치/표 질문에 필요한 섹션 문맥만 강화하면서 서술형 본문 검색의 영향은 줄임.
- 단점: 표 밖 본문에 있는 수치 근거에는 `recursive_context`보다 약할 수 있음.

### 3.6. `fixed`

`CharacterTextSplitter(separator="")` 또는 단순 슬라이싱 + overlap.

- 장점: 구현이 가장 단순.
- 단점: 숫자 한가운데에서 잘릴 수 있는 등 수치 분할 위험. 재무 PDF에 특히 불리.

### 3.7. `markdown`

`MarkdownHeaderTextSplitter` 기반.

전제: [pdf_extractor.py](../pdf_extractor.py)에서 heading을 `#`/`##` markdown 형식으로 serialize 하는 옵션이 추가되어야 한다. 현재는 [pdf_extractor.py `_table_rows_to_markdown_chunks`](../pdf_extractor.py#L87-L124)에서 보듯 표만 markdown으로 변환되고, 일반 heading은 plain text + heading_level 메타로만 들어간다.

- 장점: 표 정합성·수치 행렬 보존에 유리.
- 단점: 구현 난이도가 가장 높다 (extractor 측 serializer 추가가 선행되어야 함).

## 4. 변수 통제 — 공정 비교 원칙

| 변수 | 처리 |
|---|---|
| `chunk_size` | 7가지 동일 (기본 800) |
| `chunk_overlap` | 7가지 동일 (기본 100). `section`은 의미 없으면 무시 |
| 임베딩 모델 | 1개 고정 ([config.py:7](../config.py#L7)의 `Qwen/Qwen3-Embedding-0.6B`) |
| LLM | 1차 sweep은 1개 고정 |
| Reranker | 1개 고정 ([config.py:8](../config.py#L8)의 `Qwen/Qwen3-Reranker-4B`) |
| 표 처리 | 7가지 모두 분할 없음 (텍스트 청킹 차이만 측정) |
| 동일 추출 결과 | 7가지 모두 같은 [pdf_extractor.py `extract_documents_from_folder`](../pdf_extractor.py#L456-L477) 출력에서 출발 |

추출은 1회만 돌려 `bench/cache/extracted_docs.pkl`로 캐시한다. 단 `markdown` 청킹만 serialize 단계가 다르므로 `chunkers.chunk_markdown` 함수 내부에서 처리한다.

## 5. 벤치마크 워크플로우 — 2단계

### 5.0. LT-QA 기준 검색 기본값

Fin-RATE(arXiv:2602.07294)의 LT-QA 분석에서는 연도 불일치와 trend hallucination이 핵심 실패 원인으로 보고된다. 논문은 DR-QA/LT-QA가 명시적 회사명·연도·재무 용어 anchor에 크게 의존하므로 BM25가 dense vector보다 유리하고, 최종적으로 **company/year bucket routing + BM25 + reranker** 계층형 검색을 제안한다. 단, 한국 DART PDF에서는 띄어쓰기·표 추출·한글 복합명사 때문에 BM25 단독 후보 recall이 흔들릴 수 있어 현재 bench 기본 검색 모드는 dense 후보와 계층형 BM25 후보를 병합하는 `hybrid_hierarchical`이다.

- 후보 검색: FAISS dense MMR + FAISS docstore 위 in-memory BM25
- bucket routing: `company`/`source` 기반 entity 필터 + 본문 `years` 우선 year 필터
- fallback: entity-year bucket → entity bucket → year bucket → global
- 한국어 보정: 한글 token에 2~3글자 char n-gram 추가. 단 `2025년`처럼 숫자+한글이 붙은 토큰은 분리해 연도 n-gram 잡음이 BM25를 지배하지 않게 함
- lexical 보정: 질문의 회사명/연도/일반 질의어(`기준`, `몇`, `인가요` 등)는 BM25 query token에서 낮추고, 재무/공시 전반에 통하는 질의어만 [financial_terms.py](./financial_terms.py)에 모아 표 제목·행명 동의어로 확장. `매출액`/`영업이익`처럼 손익계산서와 부문 매출표 양쪽에 걸치는 용어는 질문 문맥에 따라 조건부 확장한다.
- 병합 순서: `numeric`/`compare` 및 표 성격 질문은 BM25 후보를 dense 후보보다 앞세워 exact lexical hit가 최종 context에 살아남게 하고, 그 외 질문은 dense 후보를 먼저 둔다
- page/table 보강: 긴 표가 같은 페이지의 여러 Document로 쪼개지는 경우를 대비해 `stable` 기본값에서는 numeric/table 성격 질문에 한해 같은 페이지의 table sibling을 후보군에 추가
- 후보 보존: reranker가 숫자/표 근거를 버리는 경우를 줄이기 위해 확장 전 retriever head와 확장 후 retriever head의 합집합을 최종 context에 유지
- reranker: `Qwen/Qwen3-Reranker-4B` 기본 사용 (50문항 ablation에서 `BAAI/bge-reranker-v2-m3` 대비 content_recall +8%p, 단방향 우세)
- BM25 단독 비교는 `--retrieval-mode bm25_hierarchical`, dense baseline 비교는 `--retrieval-mode flat` 사용

#### Retriever profile

검색 보정은 `--retriever-profile`로 분리한다. 기본값은 `stable`이며, 최근 실험에서 content recall 회귀가 있었던 넓은 확장은 기본 경로에서 제외했다.

| profile | 용도 |
|---|---|
| `stable` | 기본값. 일반 금융/공시 데이터에 적용 가능한 company normalization, unit-aware metric, 보수적 BM25 동의어, numeric/table 질문의 table sibling 보강만 사용 |
| `alias_page` | retriever8 재현용 실험값. 특정 산업/회사명에 가까운 BM25 확장, paragraph/heading page sibling, descriptive 질문 sibling 보강까지 사용 |
| `table_row` | v6 재현용 실험값. markdown 표의 header-row 조합을 파싱해 focal entity와 metric이 같은 행/헤더 조합에 모일 때만 BM25 후보 점수를 보정. 현재 stable 채택 보류 |
| `page_ranked` | page-local sibling ranking 실험값. 정답 page는 잡혔지만 같은 page의 정답 table chunk가 top-k 밖으로 밀리는 케이스를 줄이기 위해 page sibling을 query lexical score로 정렬 |
| `query_norm` | BM25 query normalization 실험값. `부채비율은`, `얼마입니까`처럼 조사/종결어미가 붙은 한국어 질의 token을 정규화해 lexical noise를 줄임 |

#### 성능 기준선 및 채택 gate

비교 기준은 `bench/dataset_qtyped.jsonl` 200문항, `recursive`, `hybrid_hierarchical`, `--use-dataset-qtype`, LLM/reranker 없이 `bench/recompute_content_recall.py`로 산출한 retrieval-only 결과다. 현재 stable 기준선은 `content_recall_stable_general_v3_conditional_full.csv`이다.

| 기준 | 값 |
|---|---:|
| `content_recall_at_k` | 0.730000 |
| `content_mrr` | 0.603858 |
| `page_recall_at_k` | 0.440842 |
| `page_mrr` | 0.605115 |
| `numeric content_recall_at_k` | 0.807407 |

채택 gate:

1. `content_recall_at_k`는 0.730000 미만이면 reject한다. MRR이 좋아져도 content recall이 떨어지면 stable에는 넣지 않는다.
2. numeric 질문의 `content_recall_at_k`는 0.807407 미만이면 reject한다. 현재 실패 대부분이 숫자/표 근거 회수에서 발생하기 때문이다.
3. 기존 v3에서 top-k 안에 있던 정답 근거가 빠지는 문항은 개별 원인을 확인한다. 순위 개선만 있고 hit→miss가 생기면 보류한다.
4. `page_recall_at_k`는 annotation noise가 있으므로 보조 지표로 본다. 단 0.005 이상 하락하면 관련 문항을 확인한다.

최근 ablation 결과:

| 실험 | content recall | content MRR | numeric recall | hit→miss | 판단 |
|---|---:|---:|---:|---:|---|
| v8 `page_first` | 0.615000 | 0.506230 | 0.655172 | 26 | reject, 코드 제거 |
| v9 `recursive_context` | 0.730000 | 0.619033 | 0.806897 | 1 | 단일 인덱스 stable 보류 |
| v10 `recursive_table_context` | 0.730000 | 0.608752 | 0.806897 | 1 | 단일 인덱스 stable 보류 |
| routed numeric→`recursive_context`, descriptive→`recursive` | 0.735000 | 0.617959 | 0.806897 | 0 | 다음 구현 후보 |

목표치:

| 단계 | 목표 |
|---|---|
| 1차 목표 | `content_recall_at_k >= 0.750` 및 `content_mrr >= 0.615` |
| 2차 목표 | `content_recall_at_k >= 0.770` 및 numeric recall `>= 0.835` |
| retriever 단독 상한 판단 | `content_recall_at_k >= 0.800`에 도달하면 추가 heuristic보다 reranker/LLM sweep과 dataset annotation 점검을 우선한다 |

최종 목표:

| 구분 | 목표 |
|---|---|
| stable retriever 최종 목표 | `content_recall_at_k >= 0.800`, `content_mrr >= 0.650` |
| numeric/table 최종 목표 | numeric `content_recall_at_k >= 0.870`, numeric `content_mrr >= 0.700` |
| descriptive/compare 방어선 | descriptive recall은 현재 대비 하락 금지, compare recall은 `>= 0.700` 유지 |
| end-to-end 목표 | 동일 retriever에서 여러 LLM을 sweep했을 때 Stage A answer match `>= 0.750`을 1차 목표, `>= 0.800`을 stretch 목표로 둔다 |

최종 상태의 정의:

1. `stable` profile은 위 최종 목표를 만족하고, 특정 회사/문항에만 맞춘 alias나 문구 보정 없이 일반 금융/공시 문서에 설명 가능한 규칙만 포함한다.
2. 새 retriever/reranker 변경은 `stable` 대비 retrieval-only full run에서 content recall 회귀가 없어야 한다. 회귀가 있으면 실험 profile에만 남긴다.
3. `content_recall_at_k >= 0.800` 이후 남는 실패는 `failure_analysis.csv`로 분류한다. 남은 실패의 절반 이상이 OCR/table extraction, dataset annotation, 정답 표기 normalization, LLM 계산 문제라면 retriever heuristic 추가를 중단한다.
4. 최종 보고는 retrieval-only 지표, reranker 적용 후 context 지표, Stage A answer match를 분리해 작성한다. retriever 개선 성과를 LLM 성능과 섞어 판단하지 않는다.

```bash
python bench/sweep.py \
  --dataset-path bench/dataset_qtyped.jsonl \
  --strategies recursive \
  --use-dataset-company \
  --use-dataset-qtype \
  --retrieval-mode hybrid_hierarchical \
  --retriever-profile stable
```

### 5.0.1. Retriever/Reranker 개선 진행 원칙

LLM 자체의 질문 해석·계산 오류는 이후 여러 LLM을 돌려 별도 비교한다. 이 단계에서는 검색 품질을 먼저 안정화한다.

1. retrieval metric 보정: `원/천원/백만원/억원/조원`, `%/소수`, `만대/건/개` 등 표기 차이 때문에 정답 근거가 있는데도 miss로 집계되는 경우를 먼저 줄인다.
2. company alias/stopword 보정: `samsung`/`삼성전자`, `sk하이닉스`/`SK hynix`처럼 dataset 라벨과 문서 표기가 다를 때 BM25 query와 company filter가 흔들리지 않게 한다.
3. page/table parent expansion 강화: 정답 page가 잡혔지만 긴 표의 다른 chunk에 정답 row가 있는 경우, 같은 page/section의 table chunk를 더 안정적으로 묶어 reranker에 전달한다.
4. 후보 융합 개선: dense-first 또는 BM25-first 단순 병합을 넘어, lexical hit·section/heading hit·table hit를 점수 기반으로 섞는 ablation을 별도 profile에서 검증한다.
5. reranker ablation: 위 병목을 줄인 뒤 `BAAI/bge-reranker-v2-m3`와 Qwen3 reranker 계열을 같은 후보군에서 비교한다.

LLM 없이 retriever profile만 빠르게 비교하려면 `recompute_content_recall.py`를 사용한다.

```bash
python bench/recompute_content_recall.py \
  --dataset-path bench/dataset_qtyped.jsonl \
  --strategies recursive \
  --use-dataset-qtype \
  --retrieval-mode hybrid_hierarchical \
  --retriever-profile stable
```

### 5.1. 단계 A: 청킹 전략 비교

- 모든 청킹에 대해 child만 인덱싱, parent-child 매핑 **비활성화**
- 검색 전략은 동일하게 `hybrid_hierarchical` 기본 적용
- 과거 dense-only baseline 재현 시 `--retrieval-mode flat`으로 flat MMR 사용
- 청킹 효과만 깨끗이 측정
- 메트릭: 1차 retrieval-only → 상위 청킹에 한해 2차 RAGAS

### 5.2. 단계 B: 단계 A 상위 2개 청킹에 대해서만 parent-child 추가 검증

- 검색 전략을 토글: `{flat, parent_child}` × 청킹 2개 = 4 셀
- parent-child 효과의 청킹 의존성 확인

### 5.3. (이후 별도) LLM 비교

- A+B에서 가장 좋은 1개 청킹 + 검색 전략 고정
- LLM만 sweep
- LLM 교체 시 GPU 메모리 명시 해제 필요 ([model_loader.py:8](../model_loader.py#L8)의 `@st.cache_resource` 우회 또는 명시적 `torch.cuda.empty_cache()`)

## 6. 인덱스 캐싱 키

청킹 변경 시 FAISS 재빌드 비용이 크므로 청킹별로 폴더를 분리한다.

```python
key = sha1(f"{strategy}|{chunk_size}|{chunk_overlap}|{embedding_id}").hexdigest()[:12]
persist_dir = f"bench/faiss_cache/{key}"
```

## 7. 메트릭 — 두 층

### 7.1. 1차 Retrieval-only (LLM 호출 없음, 빠름)

- Page-level Recall@k — 골든셋 `expected_pages`가 retrieved doc의 `metadata.page`에 들어가는지 (둘 다 1-indexed PDF 물리 페이지 기준)
- MRR
- Reranker 통과 후 Recall@p (동적 top-p 효과 측정)

### 7.2. 2차 End-to-end (RAGAS, 느림)

- 1차 통과한 청킹에만 적용
- faithfulness / answer_relevance 위주 (context_precision/recall은 1차와 중복이라 제외 가능)
- [로컬 평가 모델](eval_ragas_local.py)로 생성 품질 평가

## 8. 골든셋 형식

```jsonl
{"qid":"q001","question":"...","ground_truth":"...","company":"samsung","expected_sources":["samsung_2024.pdf"],"expected_pages":[42,43],"qtype":"numeric"}
```

- `qtype`은 [config.py:30-34](../config.py#L30-L34)의 `RERANK_BY_TYPE`과 같은 라벨(`numeric`/`compare`/`descriptive`) 사용 → 동적 top-p 효과까지 같이 평가됨
- `expected_pages`는 **1-indexed PDF 물리 페이지** ([pdf_extractor.py](../pdf_extractor.py)가 출력하는 `metadata.page`와 동일 base). 보고서 내부 본문 페이지(표지·목차 제외)와는 회사별 offset 만큼 다르므로, 골든셋 작성 시 PDF 물리 페이지로 정규화해 두어야 retrieval recall이 정상 매칭됨.
- 초기 10~30개 손으로 작성

## 9. 진행 체크리스트

1. `bench/runner.py` — [main.py `build_prompt_input`](../main.py#L137-L202) 추출 (Streamlit 제거)
2. `bench/chunkers.py` — 청킹 통일 인터페이스
3. `bench/dataset.jsonl` — 골든셋 작성
4. `bench/metrics.py` — retrieval 메트릭 + RAGAS wrapper
5. `bench/sweep.py` — 단계 A 실행
6. 단계 A 결과로 상위 2개 청킹 선정 → 단계 B 실행
7. 최종 winner로 LLM sweep 추가

## 10. 기존 코드와의 인터페이스

- 청킹 함수의 통일 시그니처: `def chunk_*(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]`
- `current`는 [vector_store.py `_build_parent_child_documents`](../vector_store.py#L176-L264)를 호출하되 `child_docs`만 반환하도록 wrapper
- 표는 모든 전략에서 입력 분리 → 그대로 통과 → 텍스트 청크와 합쳐 반환

## 11. 알려진 주의점

- **`@st.cache_resource`가 [model_loader.py:8](../model_loader.py#L8)의 `load_llm_pipeline`에 박혀 있음** → LLM sweep 시 GPU 메모리 누수 위험. 우회 로더 또는 명시적 `cache.clear() + del + empty_cache()` 필요.
- **[config.py:6](../config.py#L6)의 `DEFAULT_LLM_MODEL_ID`** — 현재 기본값은 `Qwen/Qwen3-8B`. LLM 그리드 추가 시 HuggingFace ID와 GPU 메모리 요구량을 먼저 검증할 것.
- **`markdown` 청킹**은 [pdf_extractor.py](../pdf_extractor.py)에 heading→markdown serializer 옵션 추가가 선행되어야 의미 있음.
