from __future__ import annotations

import traceback
from typing import Any

from .ingest import process_uploads
from .prompts import DART_SYSTEM_PROMPT, answer_prompt, format_context
from .retrieval import RagRetriever, format_sources
from .settings import RagSettings, load_settings
from .vllm_client import VllmChatClient, VllmConnectionError


def _recent_dialogue(chat_history: list[dict] | None, current_question: str) -> str:
    if not chat_history:
        return ""
    lines: list[str] = []
    for item in chat_history[-8:]:
        role = str(item.get("role", "")).strip()
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        if role == "assistant":
            content = content[:300]
        label = "사용자" if role == "user" else "assistant"
        lines.append(f"{label}: {content}")
    if lines and lines[-1].endswith(current_question):
        lines = lines[:-1]
    return "\n".join(lines[-6:])


def _retrieval_question(question: str, chat_history: list[dict] | None) -> str:
    if not chat_history:
        return question
    previous_user_turns = [
        str(item.get("content", "")).strip()
        for item in chat_history[-6:]
        if item.get("role") == "user" and str(item.get("content", "")).strip() and str(item.get("content", "")).strip() != question
    ]
    if not previous_user_turns:
        return question
    return f"이전 사용자 질문: {' / '.join(previous_user_turns[-2:])}\n현재 질문: {question}"


class RagService:
    def __init__(self, settings: RagSettings | None = None):
        self.settings = settings or load_settings()
        self.chat_client = VllmChatClient(self.settings)
        self.retriever = RagRetriever(self.settings, self.chat_client)

    def is_database_ready(self) -> bool:
        return (self.settings.faiss_dir / "index.faiss").exists() and (self.settings.faiss_dir / "index.pkl").exists()

    def process_and_embed_pdfs(self, uploaded_files: list[Any]) -> bool:
        try:
            ok = process_uploads(uploaded_files, self.settings)
            if ok:
                self.retriever._vector_db = None
                self.retriever._parent_map = None
                self.retriever._runner = None
            return ok
        except Exception:
            traceback.print_exc()
            return False

    def query(self, query: str, chat_history: list[dict] | None = None) -> dict:
        question = (query or "").strip()
        if not question:
            return {"answer": "질문을 입력해주세요.", "sources": []}

        search_question = _retrieval_question(question, chat_history)
        dialogue = _recent_dialogue(chat_history, question)

        try:
            docs, _ = self.retriever.retrieve(search_question)
        except FileNotFoundError:
            return {
                "answer": "문서 DB가 아직 준비되지 않았습니다. PDF를 먼저 업로드해주세요.",
                "sources": [],
            }
        except Exception:
            traceback.print_exc()
            return {
                "answer": "문서 검색 중 오류가 발생했습니다. PDF 처리 상태를 확인한 뒤 다시 시도해주세요.",
                "sources": [],
            }

        if not docs:
            return {
                "answer": "제공된 문서에서 질문과 일치하는 내용을 찾지 못했습니다.",
                "sources": [],
            }

        context = format_context(docs)
        prompt_question = question if not dialogue else f"최근 대화:\n{dialogue}\n\n현재 질문: {question}"
        prompt = answer_prompt(context, prompt_question)
        try:
            answer = self.chat_client.complete_prompt(
                prompt,
                system=DART_SYSTEM_PROMPT,
                temperature=self.settings.temperature,
                top_p=self.settings.top_p,
                max_tokens=self.settings.max_tokens,
                repetition_penalty=self.settings.repetition_penalty,
            )
        except VllmConnectionError:
            return {
                "answer": "현재 답변 생성 서버에 연결할 수 없습니다. 잠시 후 다시 시도해주세요.",
                "sources": format_sources(docs),
            }
        except Exception:
            traceback.print_exc()
            return {
                "answer": "답변 생성 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요.",
                "sources": format_sources(docs),
            }

        if not answer:
            answer = "확인 불가"
        return {"answer": answer, "sources": format_sources(docs)}
