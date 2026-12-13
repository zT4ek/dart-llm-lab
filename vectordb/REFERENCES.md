# 참고 논문 / 레퍼런스

> 프로젝트 문서·코드에서 참조한 논문·프레임워크 정리.
> 구분: **[A] 직접 인용**(문서에 arXiv ID 명시) / **[B] 방법론·프레임워크로 참조**(이름으로 언급, 원 논문은 아래에 병기).

---

## [A] 직접 인용 — 설계 근거

### 1. Fin-RATE (arXiv:2602.07294)
- **역할**: 본 시스템 검색 설계의 핵심 근거. LT-QA에서 **연도 불일치·trend hallucination**이 주요 실패 원인이며, DR-QA/LT-QA가 회사명·연도·재무용어 anchor에 의존하므로 **dense보다 BM25가 유리**하고 **company/year bucket routing + BM25 + reranker** 계층형 검색을 제안.
- **반영**: `hybrid_hierarchical` 검색 모드(계층형 BM25 + dense 병합), entity-year bucket routing, year metadata 축.
- **참조 위치**: [bench/README.md §5.0](bench/README.md), [bench/runner.py](bench/runner.py)(`HierarchicalBm25Retriever`), [bench/sweep.py](bench/sweep.py), [bench/add_year_metadata.py](bench/add_year_metadata.py), [bench/run_pipeline.py](bench/run_pipeline.py)
- ※ arXiv ID는 리포지토리 문서에 기재된 값 그대로 (별도 검증 안 함).

---

## [B] 방법론·프레임워크로 참조

### 2. RAGAS — RAG 자동 평가 프레임워크
- **역할**: 생성 품질 평가 지표의 정의 출처. Context Precision / Context Recall / **Faithfulness** / **Answer Relevance**.
- **반영**: 지표 정의([RAG_RESULT_REPORT.md](RAG_RESULT_REPORT.md) 부록 A), 로컬 judge 구현([bench/eval_ragas_local.py](bench/eval_ragas_local.py)), 기존 RAGAS 골격([evaluator.py](evaluator.py), [chunk_evaluator.py](chunk_evaluator.py), [bench/metrics.py](bench/metrics.py) `evaluate_ragas`).
- **원 논문**: Es, S., James, J., Espinosa-Anke, L., Schockaert, S. *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* arXiv:2309.15217 (2023).

### 3. MMR (Maximal Marginal Relevance)
- **역할**: dense 검색 후보의 다양성 기반 재정렬(`lambda_mult=0.7`).
- **반영**: FAISS dense MMR 검색([vector_store.py](vector_store.py), [config.py](config.py) `MMR_LAMBDA`).
- **원 논문**: Carbonell, J., Goldstein, J. *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries.* SIGIR 1998.

### 4. BM25 (Okapi BM25)
- **역할**: lexical(어휘 일치) 검색 — 정확한 숫자·계정과목·회사명 anchor 회수.
- **반영**: 계층형 in-memory BM25([bench/runner.py](bench/runner.py) `HierarchicalBm25Retriever`), 한글 char n-gram 보정.
- **원 논문**: Robertson, S. E., Walker, S., et al. *Okapi at TREC-3* (1994); Robertson, S., Zaragoza, H. *The Probabilistic Relevance Framework: BM25 and Beyond* (2009).

---

## 참고: 논문이 아닌 사용 도구·모델 (참조용)
- **opendataloader-pdf** — PDF 추출
- **FAISS** — 벡터 인덱스 / **LangChain** `RecursiveCharacterTextSplitter` — 청킹
- **Qwen3** 계열 — Embedding-0.6B / Reranker-4B / LLM(3.5-27B, 8B). 각 모델 technical report는 별도.

> [B]의 원 논문 citation은 문서에 이름으로만 언급된 방법론에 대해 표준 출처를 병기한 것으로,
> 리포지토리가 해당 arXiv/DOI를 직접 인용한 것은 아님.
