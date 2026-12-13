# DART 재무 RAG — 프로덕션 파이프라인 인계 문서

> 한국 기업 공시(DART) 재무 PDF 대상 chat 서비스용 RAG 파이프라인.
> `bench/` 벤치마크(200문항 골든셋)로 검증한 **최고 점수 조합**을 정리한 인계 문서.
> 측정 기준: `bench/dataset_qtyped.jsonl` 200문항, retriever/reranker 고정, LLM sweep.

---

## 1. 최종 권장 조합 (TL;DR)

| 구성요소 | 채택 | 비고 |
|---|---|---|
| **Chunking** | `recursive` (chunk_size=800, overlap=100) | element packing 후 RCTS 분할, 표는 분할 없이 통과 |
| **Embedding** | `Qwen/Qwen3-Embedding-0.6B` | |
| **Retrieval** | `hybrid_hierarchical` + `stable` profile | dense MMR + 계층형 BM25 병합, company/year bucket routing |
| **Reranker** | `Qwen/Qwen3-Reranker-4B` | bge-reranker-v2-m3 대비 content_recall +8%p |
| **LLM** | `Qwen/Qwen3.5-27B` | 5개 LLM 중 1위 (answer_match 0.690) |

**핵심 성능 (200문항):**
- end-to-end answer_match: **0.690**
- content_recall_after_rerank: **0.820**
- numeric answer_match: **0.748** (재무 수치 질문)

---

## 2. 컴포넌트별 상세 스펙

### 2.1 Chunking — `recursive`

- **구현**: [bench/chunkers.py `chunk_recursive`](bench/chunkers.py)
- **동작**: element 단위 추출 → 인접 element를 `chunk_size`까지 packing → `RecursiveCharacterTextSplitter`(separators `["\n\n","\n"," ",""]`)로 초과분만 분할 → 표(table)는 분할 없이 그대로 합침
- **파라미터**: `chunk_size=800`, `chunk_overlap=100`
- **선정 근거**: 7종 chunking을 retrieve+rerank로 스크린한 결과 `recursive`/`fixed`/`markdown`이 content_recall_after_rerank 0.740으로 동률. `fixed`는 숫자 중간 절단 위험, `markdown`은 extractor serializer 의존 → 가장 견고한 `recursive` 채택.
- 표 metadata 활용: `element_type`, `section`, `heading_path`, `page`, `company`, `years`, `report_year`, `unit`, `consolidation`, `table_chunk_index/total`

### 2.2 Embedding — `Qwen/Qwen3-Embedding-0.6B`

- **구현**: [vector_store.py `build_embeddings`](vector_store.py)
- FAISS 인덱스 사용. 인덱스 캐시 키: `sha1(f"{strategy}|{chunk_size}|{chunk_overlap}|{embedding_id}")[:12]`

### 2.3 Retrieval — `hybrid_hierarchical` + `stable` profile

- **구현**: [bench/runner.py `HeadlessRagRunner._retrieve`](bench/runner.py), `HierarchicalBm25Retriever`
- **흐름**:
  1. **query_rewrite** (LLM): 질문에서 company / qtype(numeric·compare·descriptive) 분류 + 검색 query 재작성
  2. **후보 검색**: FAISS dense MMR (`lambda_mult=0.7`) + FAISS docstore 위 in-memory BM25
  3. **bucket routing**: company/source entity 필터 + 본문 `years` 우선 year 필터. fallback 순서: entity-year bucket → entity bucket → year bucket → global
  4. **한국어 보정**: 한글 토큰에 2~3글자 char n-gram 추가. `2025년`처럼 숫자+한글 붙은 토큰은 분리해 연도 n-gram 잡음 억제
  5. **병합 순서**: numeric/compare/표 성격 질문은 BM25 후보를 dense보다 앞세움(exact lexical hit 보존), 그 외는 dense 우선
  6. **page/table 보강**: numeric/table 질문에 한해 같은 page의 table sibling을 후보군에 추가
  7. **후보 보존**: 확장 전·후 retriever head 합집합을 최종 context에 유지 (reranker가 숫자/표 근거를 버리는 것 방지)
- **profile**: `stable` (보수적 기본값) — company normalization, unit-aware metric, 보수적 BM25 동의어, numeric/table table sibling 보강만 사용. 실험 profile(`alias_page`, `table_row`, `page_first` 등)은 회귀가 있어 채택 보류.

### 2.4 Reranker — `Qwen/Qwen3-Reranker-4B`

- **구현**: [data_processor.py `rerank_documents`](data_processor.py) (Qwen yes/no 방식), [bench/runner.py `_load_reranker_uncached`](bench/runner.py)
- **qtype별 동적 top-p** ([config.py `RERANK_BY_TYPE`](config.py)):

  | qtype | k | fetch_k | score_threshold | min_keep | max_keep |
  |---|--:|--:|--:|--:|--:|
  | numeric | 5 | 15 | 0.7 | 2 | 6 |
  | compare | 7 | 20 | 0.4 | 4 | 10 |
  | descriptive | 5 | 15 | 0.5 | 3 | 8 |

- **선정 근거**: 50문항 ablation에서 `BAAI/bge-reranker-v2-m3` 대비 content_recall_after_rerank +8%p, 단방향 우세(bge가 더 잘 잡은 케이스 0건). bge는 retrieve-only 대비 오히려 -10%p(정답 chunk를 dynamic top-p에서 잘라냄).

### 2.5 LLM — `Qwen/Qwen3.5-27B`

- **구현**: [bench/runner.py `_load_llm_pipeline_uncached`](bench/runner.py), 답변 프롬프트 [query_rewrite.py `DART_PROMPT`](query_rewrite.py)
- **생성 파라미터** ([config.py `GEN_CONFIG`](config.py)): `temperature=0.1`, `top_p=0.9`, `repetition_penalty=1.1`, `max_new_tokens` (프로덕션은 512~2048 권장, 아래 §6 참고)
- **선정 근거**: 5개 LLM sweep에서 answer_match 1위. numeric 0.748로 압도적.

---

## 3. 벤치마크 결과 (근거)

### 3.1 LLM sweep (recursive + Qwen3-Reranker-4B 고정, 200문항)

| 순위 | LLM | answer_match | numeric | descriptive | compare |
|--:|---|--:|--:|--:|--:|
| 1 | **Qwen3.5-27B** | **0.690** | **0.748** | 0.509 | 0.900 |
| 2 | gemma-4-31B-it | 0.650 | 0.681 | 0.527 | 0.900 |
| 3 | Qwen3-8B | 0.640 | 0.674 | 0.509 | 0.900 |
| 4 | gpt-oss-20b* | 0.600 | 0.637 | 0.473 | 0.800 |
| 5 | EXAONE-4.0-32B | 0.480 | 0.452 | 0.473 | 0.900 |

\* gpt-oss-20b는 harmony format 후처리 복구 후 점수 (정식 통합 시 파서 추가 필요)

- content_recall_after_rerank는 5개 LLM 모두 **0.820** (retriever/reranker 고정 효과)
- **모델 크기 ≠ 성능**: 32B EXAONE가 최하위, 27B Qwen이 1위 → 한국어/금융 도메인 적합성이 파라미터 수보다 중요

### 3.2 Reranker ablation (50문항)

| reranker | content_recall_after_rerank |
|---|--:|
| **Qwen3-Reranker-4B** | **0.740** |
| bge-reranker-v2-m3 | 0.660 |

### 3.3 Chunking 스크린 (retrieve+rerank, 200문항, 상위 4종)

| chunking | content_recall_after_rerank | content_mrr |
|---|--:|--:|
| recursive / fixed / markdown | 0.740 | 0.604 |
| recursive_context | 0.735 | 0.619 |

---

## 4. 프로덕션 파이프라인 흐름

```
사용자 질문
  │
  ├─[1] query_rewrite (LLM: Qwen3.5-27B)
  │      → company 추출, qtype 분류(numeric/compare/descriptive), 검색 query 재작성
  │
  ├─[2] hybrid retrieval (stable profile)
  │      ├ dense MMR (Qwen3-Embedding-0.6B, lambda=0.7)
  │      └ hierarchical BM25 (company/year bucket routing + 한글 n-gram)
  │      → qtype별 fetch_k(15~20) 후보
  │
  ├─[3] context expansion
  │      → page/table sibling 보강 (numeric/table 질문), retriever head 보존
  │
  ├─[4] rerank (Qwen3-Reranker-4B)
  │      → qtype별 동적 top-p (k=5~7, score_threshold 0.4~0.7)
  │
  └─[5] answer generation (LLM: Qwen3.5-27B, DART_PROMPT)
         → 한국어 답변 + 근거 문서 번호
```

---

## 5. 재현 / 인덱스 빌드 명령어

```bash
# 1. 추출 + chunking + FAISS 인덱스 빌드 (recursive)
python bench/sweep.py --warmup-only \
  --strategies recursive \
  --pdf-folder ./pdf

# 2. end-to-end Stage A 평가 (최고 조합 재현)
python bench/sweep.py \
  --llm Qwen/Qwen3.5-27B \
  --dataset-path bench/dataset_qtyped.jsonl \
  --strategies recursive \
  --use-dataset-company --use-dataset-qtype \
  --retrieval-mode hybrid_hierarchical \
  --retriever-profile stable \
  --output-csv bench/results/stage_a__Qwen_Qwen3.5-27B__qwen3_reranker.csv
```

> 실행 환경: `LD_LIBRARY_PATH=./.bench_env/lib` 필요 (torch libstdc++ 충돌 회피).
> sweep.py는 매 질문마다 CSV partial save + resume 지원(중단돼도 같은 명령 재실행 시 이어감).

`config.py` 기본값은 이미 최종 조합으로 설정됨:
- `DEFAULT_EMBEDDING_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"`
- `DEFAULT_RERANKER_MODEL_ID = "Qwen/Qwen3-Reranker-4B"`
- `DEFAULT_LLM_MODEL_ID = "Qwen/Qwen3-8B"` → **프로덕션은 `Qwen/Qwen3.5-27B`로 변경 권장**

---

## 6. 프로덕션 적용 시 주의사항 (Gotchas)

### 6.1 LLM 교체 시 chat template 호환성 — **중요**
`bench/runner.py`의 LLM 로더/후처리는 모델 계열별 chat template을 직접 처리한다. **Qwen 계열은 검증 완료**. 다른 계열로 교체 시 후처리 누락하면 답변이 깨진다:
- **Qwen**: `<|im_start|>` / `<|im_end|>`, `<think>` — ✅ 기본 지원
- **gemma-4**: `<|turn>` / `<turn|>`, `<|channel>thought` — 패치됨([_strip_gemma_artifacts](bench/runner.py))
- **gpt-oss (harmony)**: `<|start|>...<|channel|>final<|message|>`, `assistantfinal` 구분자 — **미지원**, 파서 추가 필요
- **EXAONE**: 동작하지만 과도하게 보수적("확인 불가" 57/200) → 비권장

권장: 프로덕션은 검증된 **Qwen3.5-27B 고정**. LLM sweep이 필요하면 모델별 후처리 먼저 검증.

### 6.2 GPU 메모리
- Qwen3.5-27B + Qwen3-Reranker-4B + Qwen3-Embedding-0.6B 동시 로드. H200(143GB) 기준 여유. 작은 GPU는 reranker/LLM 분리 서빙 검토.
- LLM 교체(sweep) 시 메모리 누수 방지를 위해 프로세스 격리 권장 ([bench/sweep_llm_backbone.py](bench/sweep_llm_backbone.py)가 subprocess per LLM 방식).

### 6.3 max_new_tokens
- 벤치마크는 `max_new_tokens=32768`(긴 thinking 허용)로 측정. 프로덕션 chat 서비스는 응답 지연 때문에 **512~2048로 축소 권장**. DART 답변은 보통 짧음(수치/문구). 단, thinking 모델은 thinking 토큰까지 포함하므로 충분한 여유 필요.

### 6.4 측정 metric의 한계
- `answer_match`(substring/수치 매칭)는 단위 표기 차이(`267,029억 원` vs `26,702,901,249`)로 정답을 miss로 집계하는 경우 있음 → 실제 정확도는 측정값보다 높을 수 있음.
- v3 retriever 실패 54건 분석: annotation_noise 46% + gt_format_mismatch 37% + retriever_miss 17%. 즉 retriever 단독 개선 여지는 작고, **dataset annotation 품질**과 **답변 표기 정규화**가 추가 개선 포인트.

---

## 7. 핵심 파일 레퍼런스

| 역할 | 파일 |
|---|---|
| 설정 (모델 ID, 동적 top-p) | [config.py](config.py) |
| Chunking 함수 | [bench/chunkers.py](bench/chunkers.py) |
| Retriever + LLM 러너 (Streamlit 제거판) | [bench/runner.py](bench/runner.py) |
| Reranker top-p 로직 | [data_processor.py](data_processor.py) |
| query_rewrite + DART_PROMPT | [query_rewrite.py](query_rewrite.py) |
| 임베딩/벡터스토어 빌드 | [vector_store.py](vector_store.py) |
| Stage A 실행 | [bench/sweep.py](bench/sweep.py) |
| LLM sweep 래퍼 | [bench/sweep_llm_backbone.py](bench/sweep_llm_backbone.py) |
| 메트릭 | [bench/metrics.py](bench/metrics.py) |
| 벤치마크 설계/원칙 | [bench/README.md](bench/README.md) |

> 주의: `bench/runner.py`는 프로덕션 `main.py`(Streamlit)의 의존을 제거한 헤드리스 버전이다.
> 프로덕션 서비스는 이 러너의 retrieval/rerank 로직을 가져오되, LLM 호출부는 서비스 프레임워크에 맞게 재구성하면 된다.

---

## 8. 한 줄 요약 (다른 에이전트용)

> **recursive chunking(800/100) → Qwen3-Embedding-0.6B FAISS → hybrid_hierarchical 검색(stable) → Qwen3-Reranker-4B(qtype 동적 top-p) → Qwen3.5-27B 답변 생성**. 200문항 골든셋 answer_match 0.690, numeric 0.748. 전 컴포넌트 Qwen 계열로 chat template 검증 완료.
