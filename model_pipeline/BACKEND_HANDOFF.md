# 모델 파이프라인 연동/배포 참고 문서

`model_pipeline`의 RAG 파이프라인을 백엔드·인프라와 연동하거나 배포할 때 필요한 내용을 정리한 문서입니다.
프론트(`app.py`)와 진입점(`rag_chain.py`)의 인터페이스는 고정이며, 내부 엔진은 `vectordb`의 검증된 RAG 파이프라인을 `rag_core/_vendor/`로 복사해 독립 실행됩니다.

> 동작 기준은 항상 코드입니다. 구조·파일별 상세 설명은 `README.md`를 우선 참고하세요.

## 1. 핵심 요약

- 작업 디렉터리: `model_pipeline/`
- 프론트 진입점: `app.py` (Streamlit)
- 파이프라인 진입점: `rag_chain.py` → `rag_core/service.py`
- **LLM 서버: OpenAI 호환 `/chat/completions` 엔드포인트 (기본값 로컬 Ollama, vLLM·OpenAI 등도 가능)**
- 임베딩·리랭커: 로컬 GPU(Qwen), 앱 프로세스 내에서 로드
- 권장 RAG 조합:
  - Chunking: `recursive`, `chunk_size=800`, `chunk_overlap=100`
  - Embedding: `Qwen/Qwen3-Embedding-0.6B`
  - Vector DB: FAISS (`model_pipeline/faiss_db_store/`)
  - Retrieval: `hybrid_hierarchical` + `stable` profile
  - Reranker: `Qwen/Qwen3-Reranker-4B`
  - LLM: `qwen3.5:27b` (Ollama)

## 2. LLM 서버 준비 (기본: Ollama)

답변 생성 LLM은 OpenAI 호환 `/chat/completions`를 제공하는 서버면 무엇이든 됩니다. 기본 구성은 로컬 Ollama입니다.

```bash
curl -fsSL https://ollama.com/install.sh | sh   # 최초 1회
ollama pull qwen3.5:27b                          # 모델 받기
OLLAMA_CONTEXT_LENGTH=32768 ollama serve         # 컨텍스트 넉넉히 잡아 실행
```

- 기본 endpoint: `http://localhost:11434/v1`
- `OLLAMA_CONTEXT_LENGTH`는 입력(검색 문서 맥락+질문) + 출력(`RAG_MAX_TOKENS`)을 모두 담을 만큼 잡습니다. RAG엔 32768 정도면 충분합니다.
- 다른 장비/서버를 쓰면 환경변수로 넘깁니다:
  ```bash
  export VLLM_BASE_URL="http://<host>:<port>/v1"
  export VLLM_MODEL="<served-model-name>"
  export VLLM_API_KEY="EMPTY"   # 인증 미사용 시 더미 값
  ```

> 참고: 환경변수 이름이 `VLLM_*`인 것은 과거 vLLM을 쓰던 흔적입니다. 현재 기본은 Ollama이며, OpenAI 호환이면 어떤 서버든 동일하게 동작합니다.
> `Qwen3.5-27B`는 gated-delta-net(선형어텐션) 구조라 vLLM 정식 릴리스에서는 flashinfer 커널 빌드가 막혀 서빙이 어렵습니다 — Ollama(GGUF) 경로를 권장합니다.

## 3. 프론트 ↔ 파이프라인 계약

`app.py`는 `rag_chain.py`의 함수 3개만 호출합니다. 이 시그니처는 깨지면 안 됩니다.

```python
def process_and_embed_pdfs(uploaded_files) -> bool: ...   # PDF 학습, 성공 시 True
def is_database_ready() -> bool: ...                       # 검색 가능한 FAISS DB 존재 여부
def query_rag_chain(query: str, chat_history: list[dict]) -> dict: ...  # 답변 생성
```

### 3.1 `process_and_embed_pdfs`
- 업로드된 PDF를 임시 저장 → 텍스트/표 추출 → 청킹 → 임베딩 → FAISS 저장(없으면 생성, 있으면 추가).
- 같은 PDF는 SHA256 기준으로 중복 적재하지 않습니다.
- 파일명에서 회사명을 추론해 metadata `company`에 기록합니다.
- 인덱스 경로 기본값: `model_pipeline/faiss_db_store/`.

### 3.2 `query_rag_chain`
입력:
```python
query = "삼성전자의 2025년 매출액은 얼마인가요?"
chat_history = [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "...", "sources": [...]},
]
```
반환 (키 이름 고정 — 프론트가 그대로 렌더링):
```python
{
    "answer": "문서 기반 답변",
    "sources": [
        {"file": "삼성전자_사업보고서.pdf", "page": 12, "content": "근거 문서 일부"}
    ]
}
```

## 4. RAG 처리 흐름

```text
사용자 질문
  -> 멀티턴 질문 정리 -> query rewrite -> qtype 분류 -> company/year 추출
  -> hybrid retrieval -> page/table sibling 보강 -> Qwen reranker
  -> LLM 답변 생성 -> answer/sources 반환
```

질문 유형별 파라미터 (`_vendor/config.py`의 `RERANK_BY_TYPE`):

| qtype | k | fetch_k | score_threshold | min_keep | max_keep |
|---|---:|---:|---:|---:|---:|
| numeric | 5 | 15 | 0.7 | 2 | 6 |
| compare | 7 | 20 | 0.4 | 4 | 10 |
| descriptive | 5 | 15 | 0.5 | 3 | 8 |

## 5. 실제 파일 구조

```text
model_pipeline/
  app.py                  # 프론트(Streamlit)
  rag_chain.py            # 프론트가 호출하는 얇은 facade
  README.md
  BACKEND_HANDOFF.md
  rag_core/
    __init__.py           # RagService 노출
    service.py            # ingest/query를 묶는 지휘자
    settings.py           # 모델/경로/LLM URL/생성 파라미터 (환경변수 기반)
    vllm_client.py        # OpenAI 호환 chat completions HTTP 호출
    ingest.py             # PDF 저장/추출/중복제거/FAISS 적재
    retrieval.py          # hybrid retrieval + Qwen reranker (리랭킹 포함)
    prompts.py            # query rewrite, DART 답변 prompt
    _vendor/              # vectordb에서 복사한 검증된 엔진 (독립 실행용)
      vector_store.py  pdf_extractor.py  data_processor.py
      query_rewrite.py  chunking_config.py  config.py
      bench/runner.py  bench/financial_terms.py  bench/__init__.py
  faiss_db_store/         # index.faiss, index.pkl, parent_docs.json, ingested_files.json
```

> 리랭킹은 별도 파일이 아니라 `retrieval.py`에 합쳐져 있고, 점수 계산만 `_vendor/data_processor.py`를 씁니다.

## 6. LLM 요청/응답 형식

`vllm_client.py`가 `{VLLM_BASE_URL}/chat/completions`로 보내는 요청:

```json
{
  "model": "qwen3.5:27b",
  "messages": [
    {"role": "system", "content": "당신은 한국 기업 공시(DART) 분석 전문가입니다."},
    {"role": "user", "content": "문서 컨텍스트와 질문을 포함한 프롬프트"}
  ],
  "temperature": 0.1,
  "top_p": 0.9,
  "max_tokens": 8192,
  "repetition_penalty": 1.1
}
```

- 인증: `VLLM_API_KEY`가 비어있지 않으면 `Authorization: Bearer <key>` 헤더 추가.
- 사용 값: `choices[0].message.content`.
- `repetition_penalty`는 표준 OpenAI 필드가 아니지만, Ollama는 모르는 필드를 무시하고 vLLM은 추가 파라미터로 받습니다.
- 후처리(`clean_output`): `<think>...</think>` 사고 블록, `<|im_start|>`/`<|im_end|>` role token, `<ref>` 태그 제거. 답이 비면 상위에서 "확인 불가" 처리.

> thinking 모델(qwen3.5 등)은 추론에 토큰을 많이 쓰므로 `RAG_MAX_TOKENS`를 넉넉히(8192 권장) 둡니다. Ollama는 추론을 응답의 별도 `reasoning` 필드로 분리하고 `content`에는 최종 답만 담습니다.

## 7. 환경변수

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `VLLM_BASE_URL` | `http://localhost:11434/v1` | LLM 서버(OpenAI 호환) endpoint |
| `VLLM_MODEL` | `qwen3.5:27b` | LLM 서버에 올라간 모델 이름과 정확히 일치 |
| `VLLM_API_KEY` | `EMPTY` | 인증 키. 미사용 시 더미 값 |
| `RAG_FAISS_DIR` | `model_pipeline/faiss_db_store` | FAISS 인덱스 경로 |
| `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` | 임베딩 모델 (없으면 HF 다운로드) |
| `RERANKER_MODEL` | `Qwen/Qwen3-Reranker-4B` | 리랭커 모델 |
| `RAG_MAX_TOKENS` | `8192` | 답변 생성 최대 토큰 |
| `RAG_TEMPERATURE` | `0.1` | 답변 생성 temperature |
| `RAG_USE_HYBRID_PDF` | `0` | PDF 추출 모드. 0=Java-only(기본), 1=hybrid(docling, 별도 :5002 서버 필요) |
| `VECTORDB_ROOT` | `rag_core/_vendor` | (선택) 로컬 임베딩 모델 캐시 위치. 없으면 HF 다운로드 |

시스템 의존성: PDF 추출(`opendataloader-pdf`)은 내부 JAR 실행을 위해 **Java(JRE)**가 필요합니다.

## 8. 에러 처리 규칙

내부 에러는 로그로 남기고 프론트에는 안전한 한국어 메시지를 반환합니다.

| 상황 | 반환 |
|---|---|
| FAISS DB 없음 | `문서 DB가 아직 준비되지 않았습니다. PDF를 먼저 업로드해주세요.` |
| 검색 결과 없음 | `제공된 문서에서 질문과 일치하는 내용을 찾지 못했습니다.` |
| LLM 서버 연결 실패/HTTP 에러 | `현재 답변 생성 서버에 연결할 수 없습니다. 잠시 후 다시 시도해주세요.` |
| PDF 추출 실패 | `일부 PDF 처리에 실패했습니다. 파일 형식 또는 손상 여부를 확인해주세요.` |
| Reranker OOM | reranker 없이 retriever 상위 문서로 fallback |

## 9. 배포 전 체크리스트

- LLM 서버가 떠 있고 `GET /v1/models` 또는 간단한 chat completion이 성공하는가?
- `VLLM_MODEL` 값이 서버에 올라간 모델명과 정확히 일치하는가? (불일치 시 404 → "연결 불가"로 표시됨)
- Java(JRE)가 설치돼 있어 PDF 추출이 동작하는가?
- `faiss_db_store/`에 쓰기 권한이 있고, PDF 업로드 후 `index.faiss`/`index.pkl`/`parent_docs.json`/`ingested_files.json`이 생성되는가?
- 같은 PDF 재업로드 시 중복 적재되지 않는가?
- `query_rag_chain()` 반환에 `answer`, `sources`(각 항목에 `file`/`page`/`content`)가 항상 포함되는가?
- LLM 서버 장애 시 앱이 죽지 않고 안내 메시지를 보여주는가?
- (thinking 모델 사용 시) `OLLAMA_CONTEXT_LENGTH`와 `RAG_MAX_TOKENS`가 충분해 답변이 잘리지 않는가?
