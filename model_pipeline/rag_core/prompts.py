from __future__ import annotations

from pathlib import Path
from typing import Any


QUERY_REWRITE_PROMPT = """당신은 문서 검색 전문가입니다.
아래 [사용자 질문]을 벡터 DB 검색에 최적화된 형식으로 분석하십시오.
대상 기업명이 있다면 "company" 속성에 핵심 이름을, 기업명을 제외한 검색 키워드를 "query" 속성에 담으십시오.
출력은 JSON 하나만 허용합니다.

출력 예시:
{{"company": "삼성전자", "query": "2025 매출액 연결 기준"}}

[사용자 질문]
{question}
"""


DART_SYSTEM_PROMPT = "당신은 한국 기업 공시(DART) 문서를 근거로 답변하는 재무 RAG 분석가입니다."


DART_ANSWER_PROMPT = """아래 공시 문서를 읽고 [질문]에 답하십시오.
질문의 대상 기업과 연도에 정확히 일치하는 정보만 답변하세요.
다른 기업의 정보나 다른 연도의 정보는 무시하십시오.
문서에 질문과 일치하는 답이 있으면 반드시 답하고, 근거 문서 번호를 명시하십시오.
문서에서 전혀 찾을 수 없는 경우에만 "확인 불가"라고 답하십시오.
반드시 한국어로만 답하고, 답변이 끝나면 즉시 멈추십시오.

[공시 문서]
{context}

[질문]
{question}

[답변]"""


def format_context(docs: list[Any], max_chars_per_doc: int = 1200) -> str:
    parts: list[str] = []
    for idx, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        src = Path(str(meta.get("source", "?"))).name
        page = meta.get("page", "?")
        section = meta.get("section", "")
        text = (doc.page_content or "")[:max_chars_per_doc]
        parts.append(f"[문서{idx}] (출처: {src} | p.{page} | {section})\n{text}")
    return "\n\n".join(parts)


def answer_prompt(context: str, question: str) -> str:
    return DART_ANSWER_PROMPT.format(context=context, question=question)
