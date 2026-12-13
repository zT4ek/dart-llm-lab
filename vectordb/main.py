import logging
import time

logging.getLogger("tornado.websocket").setLevel(logging.CRITICAL)
logging.getLogger("tornado.iostream").setLevel(logging.CRITICAL)

import re

import config
import streamlit as st
from data_processor import rerank_documents
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_huggingface import ChatHuggingFace
from model_loader import load_llm_pipeline, load_reranker_model
from query_rewrite import (
    DART_PROMPT,
    _strip_think_blocks,
    run_query_rewrite,
)
from vector_store import (
    _matches_company,
    enrich_with_page_tables,
    load_parent_docs,
    load_vector_store,
    retrieve_parent_documents,
)

st.set_page_config(page_title="Local Qwen RAG Chat", layout="wide")


def parse_thinking_and_answer(text: str) -> tuple[str, str]:
    """전체 응답에서 thinking 블록과 최종 답변을 분리합니다."""
    match = re.search(r"<think>(.*?)</think>(.*)", text, re.DOTALL)
    if match:
        return match.group(1).strip(), match.group(2).strip()

    if "</think>" in text:
        parts = text.split("</think>", 1)
        return parts[0].strip(), parts[1].strip()

    return "", text.strip()


def truncate_at_role_token(text: str) -> str:
    """혹시 EOS 미처리로 role 토큰이 남은 경우 해당 지점에서 자름."""
    return re.split(r"<\|im_end\|>|<\|im_start\|>|\buser\n|\bassistant\n", text)[0].strip()


_HEADING_RE = re.compile(r"^\d+\.\s+\w|^[A-Z][^a-z]{0,3}[a-zA-Z ]{2,}:$")

def extract_cot_headings(text: str) -> list[str]:
    """CoT 텍스트에서 주요 제목 라인만 추출."""
    headings = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or len(line) > 80:
            continue
        if _HEADING_RE.match(line):
            headings.append(line.rstrip(":"))
    return headings


def filter_thinking_stream(stream):
    """LLM 스트림에서 <think>...</think> CoT 블록을 실시간으로 걸러냅니다."""
    THINK_OPEN = "<think>"
    THINK_CLOSE = "</think>"
    in_think = False
    buffer = ""

    for chunk in stream:
        buffer += chunk

        while True:
            if not in_think:
                idx = buffer.find(THINK_OPEN)
                if idx != -1:
                    before = buffer[:idx]
                    if before:
                        yield before
                    buffer = buffer[idx + len(THINK_OPEN) :]
                    in_think = True
                else:
                    safe_len = max(0, len(buffer) - (len(THINK_OPEN) - 1))
                    if safe_len > 0:
                        yield buffer[:safe_len]
                        buffer = buffer[safe_len:]
                    break
            else:
                idx = buffer.find(THINK_CLOSE)
                if idx != -1:
                    buffer = buffer[idx + len(THINK_CLOSE) :].lstrip("\n")
                    in_think = False
                else:
                    if len(buffer) > len(THINK_CLOSE) - 1:
                        buffer = buffer[-(len(THINK_CLOSE) - 1) :]
                    break

    if not in_think and buffer:
        yield buffer


st.title("RAG 문서 대화")


def _format_context(docs):
    """검색 결과를 LLM 프롬프트 컨텍스트로 포맷. 길이 폭주 방지를 위해 청크당 최대 1200자."""
    parts = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        src = meta.get("source", "?")
        page = meta.get("page", "?")
        section = meta.get("section", "")
        text = (doc.page_content or "")[:1200]
        parts.append(f"[문서{i}] (출처: {src} | p.{page} | {section})\n{text}")
    return "\n\n".join(parts)


@st.cache_resource(show_spinner=False)
def initialize_rag_system():
    llm = ChatHuggingFace(llm=load_llm_pipeline(config.DEFAULT_LLM_MODEL_ID))
    reranker = load_reranker_model(config.DEFAULT_RERANKER_MODEL_ID)

    try:
        vector_db = load_vector_store(
            persist_dir=config.FAISS_INDEX_PATH,
            embedding_model=config.DEFAULT_EMBEDDING_MODEL_ID,
        )
    except FileNotFoundError:
        return (
            None,
            "저장된 문서 데이터베이스를 찾을 수 없습니다. 관리자 페이지에서 DB를 먼저 구축해주세요.",
        )

    parent_map = load_parent_docs(config.FAISS_INDEX_PATH)

    def build_prompt_input(query: str) -> dict:
        # 1. 질문 분류 + LLM 재작성 + 동적 top-p 산출
        rw = run_query_rewrite(query, llm, parent_map)
        st.session_state.debug_rewrite_info = rw

        # 회사 필터 (메타 dict 기반 callable)
        cf = rw["company_filter"]
        meta_filter = (lambda meta: _matches_company(meta, cf)) if cf else None

        # 2. 원문으로 parent-child 검색
        docs_original = retrieve_parent_documents(
            vector_db,
            parent_map,
            rw["original_question"],
            k=rw["k"],
            fetch_k=rw["fetch_k"],
            lambda_mult=config.MMR_LAMBDA,
            filter=meta_filter,
        )

        # 3. rewrite 쿼리로 검색 (원문과 다를 때만)
        docs_rewritten = []
        if rw["rewritten_query"] and rw["rewritten_query"] != rw["original_question"]:
            docs_rewritten = retrieve_parent_documents(
                vector_db,
                parent_map,
                rw["rewritten_query"],
                k=rw["k"],
                fetch_k=rw["fetch_k"],
                lambda_mult=config.MMR_LAMBDA,
                filter=meta_filter,
            )

        # 4. 합산 + parent_id 기준 dedup
        seen: set = set()
        merged: list = []
        for doc in docs_original + docs_rewritten:
            meta = doc.metadata or {}
            key = meta.get("parent_id") or (
                meta.get("source", ""),
                meta.get("page"),
                meta.get("child_idx") or meta.get("table_chunk_index") or 0,
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(doc)

        # 5. 같은 페이지의 표 청크 추가
        merged = enrich_with_page_tables(vector_db, merged, company_filter=cf)
        st.session_state.debug_retrieved_docs = merged

        # 6. Reranker top-p (질문 유형별 동적)
        ranked_with_scores = rerank_documents(
            query,
            merged,
            reranker,
            score_threshold=rw["score_threshold"],
            min_keep=rw["min_keep"],
            max_keep=rw["max_keep"],
            return_scores=True,
        )
        st.session_state.debug_reranked_docs = ranked_with_scores

        context = _format_context([doc for _, doc in ranked_with_scores])
        return {"context": context, "question": query}

    rag_chain = RunnableLambda(build_prompt_input) | DART_PROMPT | llm | StrOutputParser()

    return rag_chain, None


if "history" not in st.session_state:
    st.session_state.history = []

if "debug_retrieved_docs" not in st.session_state:
    st.session_state.debug_retrieved_docs = []
if "debug_reranked_docs" not in st.session_state:
    st.session_state.debug_reranked_docs = []
if "debug_rewrite_info" not in st.session_state:
    st.session_state.debug_rewrite_info = None

if "rag_ready" not in st.session_state:
    st.session_state.rag_ready = False
    st.session_state.rag_runnable = None
    st.session_state.init_error = None

if not st.session_state.rag_ready:
    with st.spinner(
        "AI 모델과 데이터베이스를 불러오는 중입니다... 잠시만 기다려 주세요."
    ):
        chain, error = initialize_rag_system()
        if error:
            st.session_state.init_error = error
        else:
            st.session_state.rag_runnable = chain
            st.session_state.rag_ready = True
            st.session_state.init_error = None
            st.success("시스템 준비 완료! 질문해주세요.")
            time.sleep(0.5)
            st.rerun()

if st.session_state.init_error:
    st.error(st.session_state.init_error)
    st.info(
        "좌측 사이드바의 관리자용 DB 빌더 페이지에서 DB를 구축한 후 아래 버튼을 눌러주세요."
    )
    if st.button("시스템 다시 불러오기"):
        st.session_state.rag_ready = False
        st.session_state.init_error = None
        initialize_rag_system.clear()
        st.rerun()
    st.stop()

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if user_input := st.chat_input("질문하세요..."):
    st.session_state.history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        try:
            status = st.empty()
            chunks = []
            seen_headings: list[str] = []

            for chunk in st.session_state.rag_runnable.stream(user_input):
                chunks.append(chunk)
                buffer = "".join(chunks)
                cot_part = buffer.split("</think>")[0] if "</think>" in buffer else buffer
                new_headings = extract_cot_headings(cot_part)
                if new_headings != seen_headings:
                    seen_headings = new_headings
                    label = seen_headings[-1] if seen_headings else "분석 중"
                    status.caption(f"🧠 {label}...")

            status.empty()

            raw_response = "".join(chunks)
            thinking, answer = parse_thinking_and_answer(raw_response)
            answer = _strip_think_blocks(truncate_at_role_token(answer))

            if thinking:
                with st.expander("🧠 thinking 과정 보기", expanded=False):
                    st.markdown(thinking)

            st.write(answer)
            st.session_state.history.append(
                {"role": "assistant", "content": answer}
            )

        except Exception as e:
            st.error(f"생성 중 오류 발생: {e}")

    rw = st.session_state.get("debug_rewrite_info")
    if rw:
        with st.expander("🧭 질문 분해 / 동적 파라미터", expanded=False):
            st.json(rw)

    if st.session_state.get("debug_retrieved_docs") or st.session_state.get(
        "debug_reranked_docs"
    ):
        with st.expander("🔍 리트리버 / 리랭커 문서 비교", expanded=False):
            col1, col2 = st.columns(2)

            with col1:
                retrieved = st.session_state.debug_retrieved_docs
                st.markdown(f"### 📥 리트리버 결과 ({len(retrieved)}개)")
                for i, doc in enumerate(retrieved):
                    source = doc.metadata.get("source", "알 수 없음")
                    page = doc.metadata.get("page", "")
                    page_str = f" | 페이지 {int(page) + 1}" if isinstance(page, int) else ""
                    with st.container(border=True):
                        st.markdown(f"**{i + 1}. {source}{page_str}**")
                        st.caption(
                            doc.page_content[:200]
                            + ("..." if len(doc.page_content) > 200 else "")
                        )

            with col2:
                reranked = st.session_state.debug_reranked_docs
                st.markdown(f"### 📤 리랭커 결과 ({len(reranked)}개, 동적)")
                for i, (score, doc) in enumerate(reranked):
                    source = doc.metadata.get("source", "알 수 없음")
                    page = doc.metadata.get("page", "")
                    page_str = f" | 페이지 {int(page) + 1}" if isinstance(page, int) else ""
                    with st.container(border=True):
                        st.markdown(
                            f"**{i + 1}. {source}{page_str}** — 점수: `{score:.4f}`"
                        )
                        st.caption(
                            doc.page_content[:200]
                            + ("..." if len(doc.page_content) > 200 else "")
                        )
