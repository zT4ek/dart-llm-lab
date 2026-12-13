"""
llm_test.py

DartRagPipeline 통합 진단 스크립트.

────────────────────────────────────────────────────────────────────────────
model_pipeline/main.py 이식 안내
────────────────────────────────────────────────────────────────────────────
아래 두 섹션을 복사해 main.py 에 붙여넣기 하세요:

  1) "── model_pipeline 이식용: 모듈 상단 상수/함수 ──"
     → main.py 의 import 블록 직후에 붙여넣기

  2) "── model_pipeline 이식용: initialize_rag_system 교체 코드 ──"
     → 기존 initialize_rag_system() 함수를 통째로 이 코드로 교체

리랭커 로직(rerank_documents)은 변경하지 않습니다.
────────────────────────────────────────────────────────────────────────────
"""

import os
import importlib
from pathlib import Path
from typing import Any

from dart_rag_pipeline import DartRagPipeline


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

# DEFAULT_MODEL_PATH  = os.getenv(
#     "MODEL_PATH",
#     "Qwen/Qwen3.5-4B",
# )
# DEFAULT_MODEL_REPO  = os.getenv("MODEL_REPO", "Qwen/Qwen3.5-4B")
# DEFAULT_GGUF_FILE   = os.getenv("GGUF_FILE", "")

DEFAULT_MODEL_PATH  = os.getenv(
    "MODEL_PATH",
    str(BASE_DIR / "models" / "gemma-4-E4B"),
)
DEFAULT_MODEL_REPO  = os.getenv("MODEL_REPO", "")
DEFAULT_GGUF_FILE   = os.getenv("GGUF_FILE", "")

DEFAULT_PERSIST_DIR = str(BASE_DIR / "faiss_db")
DEFAULT_PDF_PATH    = str(BASE_DIR / "sam.pdf")
DEFAULT_QUESTION    = "현대자동차의 발행 가능한 주식의 총수에 대해서 알려줘"


# ---------------------------------------------------------------------------
# 헬퍼
# ---------------------------------------------------------------------------

def _print_source_docs(source_docs, debug: bool) -> None:
    print("\n[검색된 문서]")
    for i, doc in enumerate(source_docs, 1):
        meta = doc.metadata
        source = Path(meta.get("source", "unknown")).name
        page = meta.get("page", "?")
        section = meta.get("section", "")
        elem_type = "[표]" if meta.get("element_type") == "table" else "[텍스트]"
        print(f"\n--- 청크 {i} | {source} p.{page} | {section} {elem_type} ---")
        content = doc.page_content
        print(content if debug else (content[:400] + " ..." if len(content) > 400 else content))


def _print_retrieval_summary(source_docs: list[Any]) -> None:
    print("\n[Retrieval 점검]")
    print(f"- 검색된 문서 수: {len(source_docs)}")
    if not source_docs:
        print("- 결과가 없습니다.")
        return

    first = source_docs[0]
    meta = first.metadata or {}
    print("- Top1 메타데이터")
    print(f"  page={meta.get('page', '?')}, type={meta.get('element_type', '')}, section={meta.get('section', '')}")


def _resolve_model_target(
    model_path: str,
    model_repo: str,
    gguf_file: str,
) -> str:
    """로컬 GGUF 파일 또는 HF model id를 실행 가능한 타깃 문자열로 반환합니다."""
    if model_path:
        candidate = Path(model_path).expanduser()
        if candidate.exists():
            return str(candidate)
        # 파일이 아니면 HF model id로 간주
        return model_path

    if model_repo and gguf_file:
        # Optional dependency: only needed when downloading a GGUF artifact from HF.
        try:
            hf_hub_module = importlib.import_module("huggingface_hub")
            hf_hub_download = hf_hub_module.hf_hub_download
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "huggingface_hub 가 설치되어 있지 않습니다. "
                "MODEL_REPO + GGUF_FILE 다운로드 모드를 사용할 때 필요합니다. "
                "설치: pip install huggingface_hub"
            ) from exc

        print(f"[모델] Hugging Face에서 다운로드: {model_repo}/{gguf_file}")
        downloaded = hf_hub_download(
            repo_id=model_repo,
            filename=gguf_file,
            token=os.getenv("HF_TOKEN") or None,
        )
        return downloaded

    if model_repo:
        print(f"[모델] HF model id 사용: {model_repo}")
        return model_repo

    raise FileNotFoundError(
        "모델 타깃을 찾지 못했습니다. "
        "MODEL_PATH(로컬 GGUF 경로 또는 HF model id) 또는 MODEL_REPO 를 설정하세요. "
        "GGUF를 쓸 때만 GGUF_FILE 을 지정하면 됩니다. "
        "추천: 로컬 모델은 BASE_DIR/models 하위 경로를, 원격 모델은 HF model id를 지정하세요."
    )


# ---------------------------------------------------------------------------
# 메인(함수 파라미터 기반)
# ---------------------------------------------------------------------------


def run_diagnostics(
    question: str = DEFAULT_QUESTION,
    model_path: str = DEFAULT_MODEL_PATH,
    model_repo: str = DEFAULT_MODEL_REPO,
    gguf_file: str = DEFAULT_GGUF_FILE,
    persist_dir: str = DEFAULT_PERSIST_DIR,
    pdf_path: str = DEFAULT_PDF_PATH,
    rewrite: bool = True,
    debug: bool = False,
    k: int | None = None,
    auto_ingest_if_empty: bool = False,
) -> dict[str, Any]:
    """
    LLM 생성 + Retrieval을 한 번에 점검합니다.

    k=None 이면 질문 유형에 따라 자동 결정됩니다 (numeric/descriptive=6, compare=10).
    """
    print(f"\n{'='*60}")
    print(f"[질문] {question}")
    print(f"[모델] {model_path}")
    print(f"[DB] {persist_dir}")
    if rewrite:
        print("[모드] Query Rewriting + 원문 폴백 병합 (dedup)")
    print(f"{'='*60}")

    model_target = _resolve_model_target(model_path, model_repo, gguf_file)
    print(f"[모델 타깃] {model_target}")

    # 1. 파이프라인 초기화 (LLM + 임베딩 로드)
    pipeline = DartRagPipeline(
        model_path=model_target,
        persist_dir=persist_dir,
    )

    # 2. DB가 비어 있으면 PDF 수집
    db_path = Path(persist_dir)
    if not db_path.exists() or not any(db_path.iterdir()):
        if not auto_ingest_if_empty:
            raise RuntimeError(
                "FAISS DB가 비어 있습니다. auto_ingest_if_empty=True로 실행하거나 "
                f"먼저 ingest 하세요: {db_path}"
            )
        print(f"\n[수집] {pdf_path} 를 FAISS에 저장합니다...")
        pipeline.ingest(pdf_path)

    # 3. RAG 질의응답
    if rewrite:
        result = pipeline.query_with_rewrite(question, k=k, debug=debug)
        print(f"\n[질문 유형] {result['question_type']}")
        print(f"[재작성 쿼리] {result['rewritten_query']}")
    else:
        result = pipeline.query(question, k=k, debug=debug)
        print(f"\n[질문 유형] {result['question_type']}")

    # 4. Retrieval 점검
    _print_retrieval_summary(result["source_docs"])

    # 5. 검색된 문서 출력
    _print_source_docs(result["source_docs"], debug)

    # 6. 답변 출력
    print(f"\n{'='*60}")
    print("[답변]")
    print(result["answer"])
    print("\n[출처]")
    print(result["sources"])

    return result


# ===========================================================================
# ── model_pipeline 이식용: 모듈 상단 상수/함수 ──
# main.py 의 import 블록 직후에 아래 코드를 붙여넣기 하세요.
# ===========================================================================
"""
import re

# 질문 유형 라우팅 ─────────────────────────────────────────────────────────
_NUMERIC_RE = re.compile(
    r"매출|영업이익|당기순이익|순이익|자산|부채|자본|현금|%|증감|전년|얼마|몇|수익|비용|금액|규모"
)
_COMPARE_RE = re.compile(
    r"비교|차이|변화|추이|대비|증가|감소|왜|이유|원인|리스크|분석"
)

def _classify_question(question: str) -> str:
    if _NUMERIC_RE.search(question):
        return "numeric"
    if _COMPARE_RE.search(question):
        return "compare"
    return "descriptive"

def _get_dynamic_k(q_type: str) -> tuple[int, int]:
    \"\"\"(k, fetch_k) 반환. compare는 후보를 더 넓게 확보.\"\"\"
    if q_type == "compare":
        return 10, 30
    return 6, 18

# Query Rewrite 프롬프트 ───────────────────────────────────────────────────
from langchain_core.prompts import ChatPromptTemplate  # 이미 임포트된 경우 생략

_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "벡터 DB 검색에 최적화된 짧은 쿼리로 변환하세요. "
        "핵심 명사·수치·기간만 남기고 한 줄로만 출력하세요. "
        "다른 설명 없이 쿼리만 출력합니다.",
    ),
    ("human", "{question}"),
])
"""

# ===========================================================================
# ── model_pipeline 이식용: initialize_rag_system 교체 코드 ──
# 기존 initialize_rag_system() 함수를 아래 코드로 통째로 교체하세요.
# 리랭커 로직(rerank_documents)은 그대로 유지됩니다.
# ===========================================================================
"""
@st.cache_resource(show_spinner=False)
def initialize_rag_system():
    llm = ChatHuggingFace(llm=load_llm_pipeline(config.DEFAULT_LLM_MODEL_ID))
    embeddings = load_embedding_model(config.DEFAULT_EMBEDDING_MODEL_ID)
    reranker = load_reranker_model(config.DEFAULT_RERANKER_MODEL_ID)

    vector_db = load_db(config.FAISS_INDEX_PATH, embeddings)
    if vector_db is None:
        return (
            None,
            "저장된 문서 데이터베이스를 찾을 수 없습니다. 관리자 페이지에서 DB를 먼저 구축해주세요.",
        )

    # Query Rewrite 체인 ─────────────────────────────────────────────────
    _rewrite_chain = _REWRITE_PROMPT | llm | StrOutputParser()

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "너는 재무 분석 전문가야. 반드시 한국어로만 답변하고, "
                "답변 이외의 너의 생각이나 계획(영문 포함)은 절대 출력하지 마. "
                "답변이 끝나면 즉시 멈춰.\\n"
                "다음 컨텍스트를 바탕으로 질문에 답변해 주세요.\\n"
                "모르는 내용은 모른다고 답하세요.\\n\\n"
                "컨텍스트:\\n{context}",
            ),
            ("human", "{question}"),
        ]
    )

    def build_prompt_input(query: str) -> dict:
        # ── 라우팅 + 동적 k ──────────────────────────────────────────────
        q_type = _classify_question(query)
        k, fetch_k = _get_dynamic_k(q_type)

        retriever = vector_db.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": fetch_k, "lambda_mult": 0.7},
        )

        # ── 원문 검색 (폴백) ─────────────────────────────────────────────
        docs_original = retriever.invoke(query)

        # ── rewrite 검색 ─────────────────────────────────────────────────
        rewritten_query = ""
        docs_rewritten = []
        try:
            rewritten_raw = _rewrite_chain.invoke({"question": query}).strip()
            # Qwen3 thinking 태그 제거 후 첫 줄만 사용
            if "</think>" in rewritten_raw:
                rewritten_raw = rewritten_raw.split("</think>", 1)[1]
            rewritten_query = rewritten_raw.splitlines()[0].strip()
            if rewritten_query and rewritten_query != query:
                docs_rewritten = retriever.invoke(rewritten_query)
        except Exception:
            pass  # rewrite 실패 시 원문 결과만 사용

        # ── dedup (page_content 앞 150자 기준) ───────────────────────────
        seen: set[str] = set()
        merged = []
        for doc in docs_original + docs_rewritten:
            key = doc.page_content[:150]
            if key not in seen:
                seen.add(key)
                merged.append(doc)

        # ── 디버그 세션 상태 기록 ─────────────────────────────────────────
        st.session_state.debug_retrieved_docs = merged
        st.session_state.debug_rewritten_query = rewritten_query
        st.session_state.debug_question_type = q_type

        # ── 리랭커 (기존 로직 유지) ───────────────────────────────────────
        ranked_with_scores = rerank_documents(
            query, merged, reranker, top_n=10, return_scores=True
        )
        st.session_state.debug_reranked_docs = ranked_with_scores
        context = "\\n\\n".join(doc.page_content for score, doc in ranked_with_scores)
        return {"context": context, "question": query}

    rag_chain = RunnableLambda(build_prompt_input) | prompt | llm | StrOutputParser()
    return rag_chain, None
"""

# ===========================================================================
# ── model_pipeline 이식용: 세션 상태 초기화 추가 ──
# 기존 session_state 초기화 블록 아래에 두 줄 추가하세요.
# ===========================================================================
"""
if "debug_rewritten_query" not in st.session_state:
    st.session_state.debug_rewritten_query = ""
if "debug_question_type" not in st.session_state:
    st.session_state.debug_question_type = ""
"""

# ===========================================================================
# ── model_pipeline 이식용: 디버그 expander 상단 캡션 추가 ──
# 기존 expander 블록의 col1/col2 위에 아래 코드를 삽입하세요.
# ===========================================================================
"""
q_type_label = st.session_state.get("debug_question_type", "")
rewritten_label = st.session_state.get("debug_rewritten_query", "") or "(동일)"
if q_type_label:
    st.caption(f"질문 유형: `{q_type_label}` | 재작성 쿼리: `{rewritten_label}`")
"""


if __name__ == "__main__":
    # 여기 값만 바꿔서 실행하세요. (CLI 인자 파싱 없음)
    run_diagnostics(
        question=DEFAULT_QUESTION,
        model_path=DEFAULT_MODEL_PATH,
        model_repo=DEFAULT_MODEL_REPO,
        gguf_file=DEFAULT_GGUF_FILE,
        persist_dir=DEFAULT_PERSIST_DIR,
        pdf_path=DEFAULT_PDF_PATH,
        rewrite=True,
        debug=False,
        k=None,           # None = 질문 유형 자동 판별
        auto_ingest_if_empty=True,
    )
