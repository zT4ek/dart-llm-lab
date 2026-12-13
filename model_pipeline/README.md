# model_pipeline — DART 공시 문서 RAG 파이프라인

한국 기업 공시(DART 사업보고서) PDF를 업로드하면, 그 문서만 근거로 질문에 답하는
**RAG(Retrieval-Augmented Generation) 챗봇**입니다. "할루시네이션(환각)"을 줄이기 위해
모델이 아는 것을 말하는 대신, 업로드된 문서에서 찾은 내용만으로 답을 만듭니다.

이 문서는 코드를 처음 보는 사람이 **"어떤 파일이 무슨 일을 하는지"** 빠르게 파악하도록
정리한 안내서입니다.

---

## 1. RAG가 처음이라면 (1분 요약)

일반 챗봇은 LLM이 학습한 지식으로 답합니다. 하지만 최신 공시나 사내 문서는 모델이 모르고,
모르는 걸 그럴듯하게 지어내는(할루시네이션) 문제가 있습니다.

RAG는 이렇게 동작합니다.

1. **(미리)** 문서를 잘게 쪼개(청킹) 의미를 숫자 벡터로 바꿔(임베딩) 검색용 DB에 저장.
2. **(질문 시)** 질문과 의미가 비슷한 조각을 DB에서 찾아오고(검색),
3. 찾아온 문서 조각 + 질문을 함께 LLM에게 주어 **"이 문서를 근거로 답하라"**고 시킴.

이 프로젝트는 그 전 과정을 한국어 재무 문서에 맞게 구현한 것입니다.

---

## 2. 한눈에 보는 디렉토리 구조

```
model_pipeline/
├── app.py                  # 화면(UI). Streamlit 챗봇 웹앱
├── rag_chain.py            # UI ↔ 엔진을 잇는 얇은 연결층(facade)
├── BACKEND_HANDOFF.md      # 백엔드 연동용 인계 문서(설계 합의 내용)
│
└── rag_core/               # ★ 실제 RAG 두뇌 (서비스 조율 코드)
    ├── __init__.py         #   RagService 를 외부로 노출
    ├── service.py          #   전체 흐름 지휘자 (질문→검색→생성→응답)
    ├── settings.py         #   환경변수 기반 설정 (모델명, 경로 등)
    ├── vllm_client.py      #   LLM 서버(OpenAI 호환, 기본 Ollama)에 HTTP 호출
    ├── ingest.py           #   PDF 업로드 → 중복제거 → DB 적재
    ├── retrieval.py        #   질문 분류/재작성 → 검색 → 리랭킹
    ├── prompts.py          #   LLM에 보낼 프롬프트 문장 모음
    │
    └── _vendor/            # ★ 검증된 RAG 엔진 (vectordb 프로젝트에서 복사해 옴)
        ├── vector_store.py     #   청킹 + 임베딩 + FAISS 저장/로드
        ├── pdf_extractor.py    #   PDF → 텍스트/표 추출
        ├── data_processor.py   #   리랭커 점수 계산
        ├── query_rewrite.py    #   질문 재작성(LLM 버전)
        ├── chunking_config.py  #   청킹 옵션 설정값
        ├── config.py           #   엔진이 쓰는 상수(모델/경로/검색 파라미터)
        └── bench/
            ├── runner.py           #   ★ 핵심 검색 엔진(하이브리드 검색)
            ├── financial_terms.py  #   재무 용어 검색 확장 사전
            └── __init__.py         #   (빈 파일)
```

> **두 층으로 나뉜 이유**
> `rag_core/`의 윗부분은 이 프로젝트에서 직접 짠 "조율(orchestration)" 코드이고,
> `_vendor/`는 이미 실험으로 성능이 검증된 RAG 엔진을 그대로 가져와 박아둔 것입니다.
> 엔진을 통째로 복사해 두면 외부 프로젝트 경로에 의존하지 않고 독립 실행됩니다.

---

## 3. 전체 동작 흐름

### 3-1. 문서 학습 흐름 (PDF 업로드)

```
사용자가 PDF 업로드 (app.py 사이드바)
   └─> rag_chain.process_and_embed_pdfs()
        └─> RagService.process_and_embed_pdfs()        [service.py]
             └─> process_uploads()                     [ingest.py]
                  ├─ 파일 SHA256 해시로 중복 검사
                  ├─ extract_documents_from_pdf()       [pdf_extractor.py]  PDF→텍스트/표
                  ├─ build/add_vector_store()           [vector_store.py]   청킹→임베딩→FAISS 저장
                  └─ ingested_files.json 에 처리 이력 기록
```

### 3-2. 질문 응답 흐름 (채팅)

```
사용자 질문 (app.py 채팅창)
   └─> rag_chain.query_rag_chain(질문, 대화기록)
        └─> RagService.query()                          [service.py]
             ├─ 멀티턴 대화 정리 (이전 질문 맥락 반영)
             ├─ RagRetriever.retrieve()                 [retrieval.py]
             │    ├─ 질문 유형 분류 (수치형/비교형/설명형)
             │    ├─ LLM으로 질문 재작성 + 회사명 추출   (vllm_client 사용)
             │    ├─ HeadlessRagRunner.retrieve_only()  [bench/runner.py]  하이브리드 검색
             │    │     (FAISS 밀집검색 + BM25 키워드검색 병합, 같은 페이지 표 보강)
             │    └─ Qwen 리랭커로 재정렬                [data_processor.py]
             ├─ 찾은 문서로 프롬프트 구성                [prompts.py]
             └─ LLM 서버(Ollama)에 답변 생성 요청        [vllm_client.py]
        └─> {"answer": "...", "sources": [...]} 반환 → 화면 표시
```

---

## 4. 파일별 상세 설명

### 진입점 (Entry points)

#### `app.py` — 화면(UI)
Streamlit로 만든 다크 테마 챗봇 웹페이지입니다.
- 사이드바: PDF 업로드 + "벡터 DB에 학습시키기" 버튼
- 본문: 채팅 입력창, 대화 내역, 답변별 "참고 문서 출처" 펼침 박스
- 직접 모델을 부르지 않고 **`rag_chain`의 함수 3개만** 호출합니다. (UI와 엔진 분리)

#### `rag_chain.py` — 연결층(facade)
UI가 호출하는 진입 함수 3개를 제공하는 아주 얇은 파일입니다. 실제 일은 `RagService`에 위임합니다.
- `process_and_embed_pdfs(files)` → PDF 학습, 성공 시 `True`
- `is_database_ready()` → 검색 가능한 DB가 있는지 확인
- `query_rag_chain(질문, 대화기록)` → `{"answer", "sources"}` 반환

`RagService`는 한 번만 생성해 재사용합니다(무거운 모델을 매번 다시 안 올리기 위해).

#### `BACKEND_HANDOFF.md` — 연동/배포 참고 문서
LLM 서버(기본 Ollama) 준비, 함수 계약, 환경변수, 에러 처리 규칙 등 백엔드·인프라 연동에
필요한 내용을 정리한 문서입니다. **코드가 아니라 운영 메모**이며, 동작 기준은 항상 코드입니다.

---

### `rag_core/` — 서비스 조율 코드

#### `__init__.py`
`RagService` 하나만 외부에 노출합니다.

#### `service.py` — 전체 흐름 지휘자
파이프라인의 "지휘자"입니다. 가장 먼저 읽으면 전체 그림이 보입니다.
- **멀티턴 처리**: `_recent_dialogue()`로 최근 대화를, `_retrieval_question()`으로
  이전 질문 맥락을 현재 검색 질의에 합칩니다. (예: "그럼 작년은?" 같은 후속 질문 대응)
- **`query()`**: 질문 → 검색 → 프롬프트 구성 → LLM 생성 → 응답까지 조율하고,
  단계별 예외를 잡아 사용자에게 안전한 한국어 안내 메시지로 바꿉니다.
  (DB 없음 / 검색 결과 없음 / LLM 서버 연결 실패 등)
- **`process_and_embed_pdfs()`**: 적재 성공 시 검색 캐시(`_vector_db` 등)를 비워
  새 문서가 즉시 검색에 반영되게 합니다.

#### `settings.py` — 설정
환경변수로 덮어쓸 수 있는 모든 설정을 `RagSettings` 데이터클래스 하나에 모았습니다.
LLM 서버 주소/모델, FAISS 저장 경로, 임베딩·리랭커 모델, 생성 파라미터(temperature 등),
청킹 크기, 검색 모드 등. `resolve_embedding_model()`은 로컬에 받아둔 임베딩 모델이
있으면 그걸 쓰고, 없으면 HuggingFace에서 내려받도록 합니다.

#### `vllm_client.py` — LLM 호출 담당
**OpenAI 호환 chat completions API**(`{BASE_URL}/chat/completions`)에 HTTP로 요청을 보내는
클라이언트입니다. 기본 대상은 로컬 **Ollama**(`http://localhost:11434/v1`)지만, vLLM이나 다른
OpenAI 호환 서버로도 환경변수만 바꿔 붙일 수 있습니다. (파일명은 과거 vLLM을 쓰던 흔적입니다.)
- `chat()` / `complete_prompt()`: 메시지를 보내고 답변 텍스트를 받음
- `clean_output()`: 모델이 뱉는 군더더기(`<think>` 사고 블록, `<|im_end|>` 같은
  역할 토큰, `<ref>` 환각 태그 등)를 정규식으로 제거해 깔끔한 답만 남김
- 연결 실패·HTTP 에러는 `VllmConnectionError`로 던져 상위에서 안내 메시지로 처리

#### `ingest.py` — PDF 적재(학습)
업로드된 PDF를 검색 DB에 넣는 전 과정을 담당합니다.
- **중복 방지**: 파일 내용의 SHA256 해시를 계산해 이미 넣은 파일이면 건너뜀
- **회사명 추론**: 파일명에서 "사업보고서" 등 꼬리표를 떼어 회사명을 metadata에 기록
- **이력 관리**: `ingested_files.json`에 처리한 파일 목록을 저장/병합
- 기존 인덱스가 있으면 **추가**(`add_documents_to_store`), 없으면 **새로 빌드**(`build_vector_store`)
- `ensure_vectordb_path()`: `_vendor/`를 파이썬 import 경로에 추가해 엔진 모듈
  (`vector_store`, `pdf_extractor` 등)을 불러올 수 있게 하는 중요한 헬퍼

#### `retrieval.py` — 검색 + 리랭킹
"질문에 맞는 문서 조각을 골라오는" 단계 전체를 담당합니다.
- `_classify_question()`: 정규식으로 질문을 **수치형/비교형/설명형**으로 분류.
  유형마다 검색 개수·임계값이 다릅니다(`RERANK_BY_TYPE` 표 참조).
- `_rewrite()`: LLM에게 질문을 검색 친화적으로 다시 쓰게 하고 회사명을 뽑아냅니다.
  뽑은 회사명을 실제 인덱스에 있는 이름으로 보정합니다.
- `retrieve()`: 핵심 엔진(`HeadlessRagRunner`)으로 원문+재작성문 둘 다 검색해 합치고,
  Qwen 리랭커로 재정렬합니다. **리랭커 로딩 실패(OOM 등) 시엔 검색 상위 결과로 폴백**합니다.
- `format_sources()`: 화면에 보여줄 출처(`file`, `page`, `content`) 형태로 변환

#### `prompts.py` — 프롬프트 모음
LLM에 보낼 지시문을 모아둔 곳입니다.
- `QUERY_REWRITE_PROMPT`: "질문을 JSON으로 재작성하라"
- `DART_SYSTEM_PROMPT` / `DART_ANSWER_PROMPT`: "공시 문서만 근거로, 일치하는 정보만,
  한국어로 답하고, 없으면 '확인 불가'라고 하라"
- `format_context()`: 검색된 문서들을 `[문서1] (출처…)` 형식으로 묶어 프롬프트에 삽입

> 설정은 모두 `settings.py`(직접 짠 조율 코드)와 `_vendor/config.py`(엔진 상수)로
> 일원화돼 있습니다.

---

### `rag_core/_vendor/` — 검증된 RAG 엔진 (외부에서 복사)

> 이 폴더의 모듈들은 서로를 `import config`, `from vector_store import ...`처럼
> **최상위 이름으로** 불러옵니다. `ingest.ensure_vectordb_path()`가 `_vendor/`를
> `sys.path`에 끼워 넣기 때문에 가능한 방식입니다.

#### `vector_store.py` — 청킹 · 임베딩 · FAISS
문서를 검색 가능한 벡터 DB로 만드는 핵심 파일입니다.
- **임베딩**: Qwen 임베딩 모델 로드(없으면 자동 다운로드), CUDA OOM 시 CPU로 자동 재시도
- **Parent–Child 청킹**(`_build_parent_child_documents`): 작은 조각(child)으로 검색하되,
  답변에는 더 큰 맥락(parent)을 돌려주는 계층 구조. **표(table)는 쪼개지 않고 보존**합니다.
- **회사명 매칭**(`_matches_company`): 한글 정규화(NFC/NFD), 별칭("삼성전자"↔"samsung"),
  법인 접미사("주식회사", "Co Ltd") 처리까지 해서 회사 필터 정확도를 높임
- `build_vector_store` / `load_vector_store` / `add_documents_to_store`: 인덱스 생성/로드/추가

#### `pdf_extractor.py` — PDF 추출
`opendataloader-pdf` 라이브러리로 PDF를 구조화된 텍스트/표로 뽑아냅니다.
- 표는 **Markdown 표 형식**으로 변환(큰 표는 헤더를 유지하며 행 단위로 분할)
- 각 조각에 페이지 번호·섹션·헤딩 경로 등 **출처 추적용 metadata** 부착
- 재무제표 표에서 단위(백만원)·기간(연도)·연결/별도 같은 태그를 추출

#### `data_processor.py` — 리랭커 점수 계산
검색으로 1차로 가져온 후보들을 **Qwen 리랭커**로 다시 채점해 진짜 관련 있는 것만 남깁니다.
- 점수 내림차순 정렬 후 **top-p 방식**(임계값 이상을 취하되 min/max 개수로 보정)
- OOM 방지를 위해 작은 배치로 처리

#### `query_rewrite.py` — 질문 재작성(LLM 버전)
질문 분류 + LLM 재작성 + 동적 파라미터 산출을 한 번에 하는 모듈입니다.
주로 `bench/runner.py`의 `run()`(평가용 전체 파이프라인)에서 사용됩니다.
> 참고: 운영 채팅 경로에서는 `rag_core/retrieval.py`가 **자체** 재작성 로직(`_rewrite`)을
> 쓰고 이 파일을 직접 부르진 않습니다. 둘은 거의 같은 일을 하는 자매 구현입니다.

#### `chunking_config.py` — 청킹 옵션
섹션 인식 최대 레벨, 최소 문단 길이, 표 분할 행 수 등 청킹 토글을 모은 작은 설정 클래스입니다.

#### `config.py` — 엔진 상수
`DEVICE`(cuda/cpu), 생성 파라미터, 검색 파라미터(`MMR_LAMBDA`),
**질문 유형별 검색/리랭킹 파라미터 표 `RERANK_BY_TYPE`** 등을 담습니다.
vendor 모듈들이 `import config`로 불러오는 대상이 바로 이 파일입니다.

#### `bench/runner.py` — ★ 핵심 검색 엔진
이 프로젝트에서 **가장 중요하고 복잡한 파일**입니다. 검색 품질의 대부분이 여기서 결정됩니다.
- **`HierarchicalBm25Retriever`**: FAISS에 저장된 문서들 위에 in-memory BM25(키워드 검색)를
  구성. 회사/연도 "버킷"으로 후보를 좁힌 뒤(과하게 좁혀지면 단계적으로 완화) 점수화합니다.
- **`HeadlessRagRunner`**: 네 가지 검색 모드를 지원합니다.
  - `hybrid_hierarchical`(기본): **밀집(FAISS 의미검색) + 희소(BM25 키워드) 결과를 병합** ← 권장
  - `bm25_hierarchical`, `parent_child`, `flat`
  - 같은 페이지의 표/조각을 추가로 끌어오는 **page sibling 보강**, 리랭커가 표 근거를
    버릴 때 검색 상위를 지키는 **head 보존** 등 재무 문서 특화 로직이 들어 있습니다.
  - `retrieve_only()`는 채팅 경로(검색만), `run()`은 평가용(검색+LLM 답변까지) 진입점.
- **검색 프로파일**(`stable`, `alias_page` 등)로 실험 옵션을 한곳에서 관리합니다(기본 `stable`).

#### `bench/financial_terms.py` — 재무 용어 확장 사전
BM25 키워드 검색의 약점(동의어를 못 잡음)을 보완하는 사전입니다.
예: "총자산" → "자산총계", "배당" → "현금배당/배당금/배당성향"으로 검색어를 확장합니다.
회사 무관한 일반 사전(`GENERAL_…`)과 실험용 사전(`EXPERIMENTAL_…`)으로 나뉩니다.

#### `bench/__init__.py`
빈 파일(패키지 표식).

---

## 5. 알아두면 좋은 핵심 개념

| 개념 | 한 줄 설명 |
|---|---|
| **임베딩(Embedding)** | 글을 의미가 비슷하면 가까워지는 숫자 벡터로 변환 (Qwen3-Embedding) |
| **FAISS** | 벡터를 빠르게 유사도 검색하는 라이브러리/DB |
| **Parent–Child 청킹** | 작은 조각으로 정확히 검색하고, 답변엔 큰 맥락을 제공 |
| **하이브리드 검색** | 의미검색(FAISS) + 키워드검색(BM25)을 합쳐 누락을 줄임 |
| **리랭커(Reranker)** | 1차 검색 결과를 더 정교한 모델로 재채점 (Qwen3-Reranker) |
| **질문 유형** | 수치형/비교형/설명형마다 검색 개수·임계값을 다르게 적용 |
| **LLM 서버** | 답변 생성 LLM을 OpenAI 호환 API로 서빙하는 별도 서버 (기본 Ollama, vLLM 등도 가능) |

---

## 6. 실행 방법

### 사전 준비

**1) LLM 서버 (답변 생성용)** — OpenAI 호환 `/chat/completions` 엔드포인트면 무엇이든 됩니다. 기본은 로컬 **Ollama**입니다.
```bash
curl -fsSL https://ollama.com/install.sh | sh   # Ollama 설치 (최초 1회)
ollama pull qwen3.5:27b                          # 모델 받기 (기본 VLLM_MODEL과 일치)
OLLAMA_CONTEXT_LENGTH=32768 ollama serve         # 컨텍스트 넉넉히 잡아 서버 실행
```
> 다른 모델/서버(vLLM, OpenAI 등)를 쓰려면 `VLLM_BASE_URL`/`VLLM_MODEL`로 가리키면 됩니다.
> (환경변수 이름이 `VLLM_*`인 것은 과거 vLLM을 쓰던 흔적일 뿐, 실제로는 OpenAI 호환 서버면 됩니다.)

**2) 파이썬 의존성**
```bash
pip install -r model_pipeline/requirements.txt
```

**3) 시스템 의존성** — `opendataloader-pdf`가 PDF 추출 시 내부 JAR을 실행하므로 **Java(JRE)**가 필요합니다.
```bash
conda install -c conda-forge openjdk    # 또는 시스템 패키지 매니저로 설치
```

### 앱 실행
```bash
cd model_pipeline
streamlit run app.py
```
이후 브라우저에서 ① 사이드바로 PDF 업로드 → "벡터 DB에 학습시키기" → ② 채팅창에 질문.

### 주요 환경변수 (settings.py 기준, 모두 선택)
| 변수 | 기본값 | 설명 |
|---|---|---|
| `VLLM_BASE_URL` | `http://localhost:11434/v1` | LLM 서버 주소 (기본 Ollama) |
| `VLLM_MODEL` | `qwen3.5:27b` | 답변 생성 LLM 이름 (서버에 올라간 이름과 일치) |
| `VLLM_API_KEY` | `EMPTY` | 인증 키 (Ollama는 무시) |
| `RAG_MAX_TOKENS` | `8192` | 답변 생성 최대 토큰 (`num_ctx` 안에서 출력 몫) |
| `RAG_FAISS_DIR` | `model_pipeline/faiss_db_store` | 인덱스 저장 경로 |
| `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` | 임베딩 모델 (없으면 HF 자동 다운로드) |
| `RERANKER_MODEL` | `Qwen/Qwen3-Reranker-4B` | 리랭커 모델 |
| `RAG_RETRIEVAL_MODE` | `hybrid_hierarchical` | 검색 모드 |
| `RAG_USE_HYBRID_PDF` | `0` | PDF 추출 모드. 0=Java-only(기본), 1=hybrid(docling, 별도 :5002 서버 필요) |
| `RAG_TEMPERATURE` | `0.1` | 답변 생성 무작위성(낮을수록 일관됨) |

> - 아직 PDF를 한 번도 업로드하지 않았다면 `faiss_db_store/`가 없어 질문이 막힙니다. 먼저 문서를 학습시키세요.
> - 임베딩·리랭커는 첫 사용 시 HuggingFace에서 자동 다운로드되어 로컬 GPU에서 동작합니다.
> - 기본 모델 `qwen3.5:27b`는 내부 추론(thinking)을 하므로 답변이 다소 느릴 수 있습니다(추론 과정은 화면에 표시되지 않고 최종 답만 보입니다).

---

## 7. 처음 본다면 이 순서로 읽으세요

1. `app.py` — 사용자가 무엇을 보고 무엇을 누르는지 (제일 바깥)
2. `rag_chain.py` — UI가 부르는 함수 3개의 계약
3. `rag_core/service.py` — 전체 흐름을 한눈에 (가장 중요한 출발점)
4. `rag_core/ingest.py` / `rag_core/retrieval.py` — 학습/검색 각각의 디테일
5. `rag_core/_vendor/bench/runner.py` — 검색 품질을 좌우하는 실제 엔진 (가장 깊은 곳)

## 검증 범위와 엔진 출처

서비스의 `rag_core/_vendor`는 이 저장소의 [실험 엔진](../vectordb/)을 독립 실행용으로 복사한 버전입니다. 포트폴리오 최초 통합 버전 `9969c54` 기준으로 대응하는 Python 파일 9개는 빈 줄을 제외하면 동일합니다. 서비스는 이 폴더를 우선 import합니다. 벤치마크의 모델 기본값은 Qwen3-8B이고 서비스의 Ollama 기본값은 최종 실험에서 선정한 Qwen3.5-27B 계열입니다. 서버 양자화와 프롬프트에 따라 결과가 달라질 수 있습니다.

저장소 루트에서 다음을 실행합니다. PDF 검사는 Java와 fpdf2가 필요합니다.

```bash
pip install -r model_pipeline/requirements-test.txt
python -m unittest discover -s model_pipeline
python model_pipeline/check_index.py
python model_pipeline/check_pdf.py
```

마지막 검사는 두 회사의 공시를 모사한 PDF 세 개를 생성합니다. 실제 PDF 파서와 FAISS, BM25를 사용하고 임베딩과 모델 응답을 대역으로 교체하며 리랭커는 생략합니다. 요청한 기업과 연도에 맞는 출처, 근거가 없는 질문, 페이지 번호를 점검합니다. 과거 200문항 평가 이후에 추가한 서비스 검증입니다.

새 문서는 본문의 4자리 연도를 저장합니다. 검색 결과를 합친 뒤 추출된 회사나 명시된 연도와 충돌하는 근거를 제외합니다. 연도가 없는 문단은 일반 정보일 수 있어 유지합니다. 숫자가 연도로 잘못 인식되거나 질문에서 회사명이 추출되지 않으면 구분이 정확하지 않을 수 있습니다.
