import streamlit as st
import rag_chain

# --- [0] 커스텀 UI 테마 적용 ---
st.set_page_config(page_title="RAG Agent ChatBot", page_icon="✨", layout="wide")

st.markdown("""
<style>
    /* 1. 전체 배경 */
    .stApp {
        background-color: #090A0C !important;
        color: #F3F4F6 !important;
        font-family: 'Pretendard', sans-serif;
    }

    /* 2. 사이드바 */
    [data-testid="stSidebar"] {
        background-color: #121418 !important;
        border-right: 1px solid #23272F !important;
    }
    [data-testid="stSidebar"] * {
        color: #D1D5DB !important;
    }

    /* 3. 상단 기본 헤더 띠 제거 */
    header {
        background-color: transparent !important;
    }

    /* 4. 채팅 입력창 */
    [data-testid="stChatInput"] {
        background-color: #121418 !important;
        border: 1px solid #23272F !important;
        border-radius: 24px !important;
        box-shadow: 0 8px 24px rgba(0,0,0,0.4) !important;
        padding: 4px 12px !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border: 1px solid #6366F1 !important;
    }

    /* 5. 버튼 스타일 */
    div.stButton > button {
        background-color: #6366F1 !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease-in-out;
    }
    div.stButton > button:hover {
        background-color: #4F46E5 !important;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4) !important;
    }

    /* 6. 사용자/AI 메시지 아바타 포인트 컬러 */
    [data-testid="chatAvatarIcon-user"] {
        background-color: #6366F1 !important;
    }
    [data-testid="chatAvatarIcon-assistant"] {
        background-color: #10B981 !important;
    }

    /* 7. 출처 표시 박스 */
    [data-testid="stExpander"] {
        background-color: rgba(35, 39, 47, 0.4) !important;
        border: 1px solid #23272F !important;
        border-radius: 12px !important;
    }
    .streamlit-expanderHeader {
        color: #9CA3AF !important;
    }
    /* 출처 세부 내용 창 */
    div.stInfo {
        background-color: rgba(16, 185, 129, 0.05) !important;
        color: #A7F3D0 !important;
        border-left-color: #10B981 !important;
        border-radius: 6px !important;
    }
</style>
""", unsafe_allow_html=True)


# --- [1] 메인 헤더 ---
st.markdown("<h2 style='font-weight: 800; letter-spacing: -1.5px; color: #F9FAFB; margin-bottom: 0;'>사용자 맞춤형 RAG 챗봇 <span style='color: #10B981;'>.</span></h2>", unsafe_allow_html=True)
st.markdown("<p style='color: #6B7280; font-size: 0.95em; margin-top: 5px;'>할루시네이션(환각)을 제어하고 검증된 문서만을 기반으로 추론합니다.</p>", unsafe_allow_html=True)
st.divider()


# --- [2] 세션 상태(Session State) 초기화 ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "db_ready" not in st.session_state:
    st.session_state.db_ready = rag_chain.is_database_ready()


# --- [3] 사이드바 ---
with st.sidebar:
    st.markdown("### 📄 Knowledge Base")
    uploaded_files = st.file_uploader("학습시킬 문서를 첨부해주세요.", type=['pdf'], accept_multiple_files=True)

    if uploaded_files:
        st.success(f"{len(uploaded_files)}개의 파일 대기 중")
        if st.button("벡터 DB에 학습시키기", use_container_width=True):
            with st.spinner("임베딩 파이프라인 가동 중 (PDF 분석 및 VectorStore 저장)..."):
                # 모델팀/백엔드팀의 파일 처리 파이프라인 연동
                success = rag_chain.process_and_embed_pdfs(uploaded_files)
                if success:
                    st.session_state.db_ready = True
                    st.success("임베딩 완료! 질문을 시작할 수 있습니다.")
    else:
        st.session_state.db_ready = st.session_state.db_ready or rag_chain.is_database_ready()


# --- [4] 대화 내역 렌더링 (Memory 기반) ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # 이전 답변 기록에 출처(sources)가 포함되어 있다면 하단에 함께 복원하여 출력
        if message["role"] == "assistant" and "sources" in message and message["sources"]:
            with st.expander("🔍 참고 문서 출처"):
                for idx, doc in enumerate(message["sources"]):
                    st.markdown(f"<span style='color: #6B7280; font-size: 0.85em;'>[Reference {idx+1}] <b style='color: #E5E7EB;'>{doc['file']}</b> (p.{doc['page']})</span>", unsafe_allow_html=True)
                    st.info(doc["content"])


# --- [5] 채팅 입력 및 RAG 체인 추론 ---
if prompt := st.chat_input("문서에 대해 질문하세요..."):

    # 1. 사용자 입력 출력 및 세션 저장
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. AI 응답 생성 영역
    with st.chat_message("assistant"):
        # 안전장치: 벡터 DB가 준비되지 않았을 경우 가이드 제공
        if not st.session_state.db_ready:
            warning_msg = "오른쪽 사이드바에서 지식베이스 문서(PDF)를 먼저 업로드하고 '벡터 DB에 학습시키기' 버튼을 클릭해주세요."
            st.warning(warning_msg)
            st.session_state.messages.append({"role": "assistant", "content": warning_msg, "sources": []})
        else:
            with st.spinner("문서 검색 및 추론 중..."):
                # 개선 포인트 ②: 멀티턴 대화 처리를 위해 대화 내역(session_state.messages)을 체인에 함께 전달
                response_data = rag_chain.query_rag_chain(prompt, st.session_state.messages)

                # 정답 답변 출력
                st.markdown(response_data["answer"])

                # 모델팀이 전달해준 데이터 구조에 맞게 출처(Sources) 바인딩
                if response_data.get("sources"):
                    with st.expander("🔍 참고 문서 출처"):
                        for idx, doc in enumerate(response_data["sources"]):
                            st.markdown(f"<span style='color: #6B7280; font-size: 0.85em;'>[Reference {idx+1}] <b style='color: #E5E7EB;'>{doc['file']}</b> (p.{doc['page']})</span>", unsafe_allow_html=True)
                            st.info(doc["content"])

                # 최종 결과를 히스토리에 기록 (출처 배열을 함께 세션에 바인딩하여 멀티턴 유지)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_data["answer"],
                    "sources": response_data.get("sources", [])
                })
