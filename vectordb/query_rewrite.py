"""
질문 분해 / 재작성 / 동적 top-p 산출.

사용자 질문을 검색 친화적인 형태로 변환하고, 질문 유형(numeric/compare/descriptive)에
따라 retrieval(k, fetch_k)와 reranker(score_threshold, min/max_keep)를 한 번에 결정한다.

이 모듈은 LLM이 필요하다 — main.py에서 Streamlit 캐시된 LLM 인스턴스를 주입한다.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

import config


# ---------------------------------------------------------------------------
# 1. 질문 유형 분류
# ---------------------------------------------------------------------------

_NUMERIC_RE = re.compile(
    r"매출|영업이익|당기순이익|순이익|자산|부채|자본|현금|%|증감|전년|얼마|몇|수익|비용|금액|규모"
    r"|주당이익|주당순이익|EPS|주당|배당|발행주식|주식수|주식총수|총수|총주식"
)
_COMPARE_RE = re.compile(
    r"비교|차이|변화|추이|대비|증가|감소|왜|이유|원인|리스크|분석"
)


def _classify_question(question: str) -> str:
    """비교형 / 수치형 / 설명형으로 질문을 분류합니다.

    compare를 numeric보다 먼저 검사한다 — "전년 대비 매출 증가" 같은 비교형 질문은
    수치 키워드도 포함하지만 compare 파라미터가 더 높은 recall을 주기 때문이다.
    """
    if _COMPARE_RE.search(question):
        return "compare"
    if _NUMERIC_RE.search(question):
        return "numeric"
    return "descriptive"


def _get_dynamic_top_p(q_type: str) -> dict:
    """
    질문 유형 하나로 retrieval(k, fetch_k)와 reranker top-p
    (score_threshold, min_keep, max_keep) 파라미터를 함께 결정한다.

    config.RERANK_BY_TYPE 테이블을 참조하며, 알 수 없는 q_type은 descriptive로 폴백.
    """
    table = config.RERANK_BY_TYPE
    params = table.get(q_type) or table["descriptive"]
    return dict(params)


# ---------------------------------------------------------------------------
# 2. <think> 블록 정리
# ---------------------------------------------------------------------------

def _strip_think_blocks(text: str) -> str:
    """Qwen 계열 모델의 사고문 / <ref> 환각 태그 제거."""
    if not text:
        return ""

    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = cleaned.replace("<think>", "").replace("</think>", "")
    cleaned = re.sub(r"<ref>.*?</ref>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<ref>.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)

    thinking_header = re.compile(
        r"^(Thinking Process|Thought|Let me (think|analyze|check)|"
        r"분석|사고 과정|풀이 과정)\s*[:\-]?",
        re.IGNORECASE | re.MULTILINE,
    )
    if thinking_header.match(cleaned.lstrip()):
        parts = re.split(r"\n\s*\n", cleaned.strip(), maxsplit=1)
        if len(parts) > 1:
            cleaned = parts[1].strip()

    return cleaned.strip()


# ---------------------------------------------------------------------------
# 3. 프롬프트
# ---------------------------------------------------------------------------

QUERY_REWRITE_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""당신은 문서 검색 전문가입니다.
아래 [사용자 질문]을 벡터 DB 검색에 최적화된 형식으로 분석하십시오.
대상 기업명이 있다면 "company" 속성에 그 핵심 이름(예: nexon, samsung, sam 등)을,
기업명을 제외한 나머지 검색 키워드(수치, 기간 중심)를 "query" 속성에 담아 JSON 형태로만 출력하십시오.

출력 예시:
{{
  "company": "nexon",
  "query": "Q4 2025 Japan 매출 영업이익"
}}

[사용자 질문]
{question}
""",
)


DART_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""당신은 한국 기업 공시(DART) 분석 전문가입니다.
아래 공시 문서를 읽고 [질문]에 답하십시오.
질문의 대상 기업(예: nexon)과 연도(예: 2025)가 문서와 정확히 일치하는 정보만 답변하세요.
다른 기업의 정보나 다른 연도의 정보는 무시하십시오.
문서에 질문과 일치하는 답이 있으면 반드시 답하고, 근거 문서 번호를 명시하십시오.
문서에서 전혀 찾을 수 없는 경우에만 "확인 불가"라고 답하십시오.
반드시 한국어로만 답하고, 답변이 끝나면 즉시 멈추십시오.

[공시 문서]
{context}

[질문]
{question}

[답변]""",
)


# ---------------------------------------------------------------------------
# 4. 질문 재작성 + 회사 정규화
# ---------------------------------------------------------------------------

def _normalize_company_filter(
    company_filter: str,
    question: str,
    parent_docs_map: dict[str, Document] | None,
) -> str:
    """
    LLM이 반환한 company_filter를 인덱스에 실제 존재하는 값으로 정규화한다.

    인덱스에 알려진 회사 집합을 만들고:
      1) 공백 제거 후 exact match 시도
      2) 부분 일치(가장 긴 토큰 우선)
      3) 그래도 비면 원 질문 텍스트에서 직접 탐색
    """
    if not parent_docs_map:
        return company_filter

    known_companies = {
        str((pd.metadata or {}).get("company", "")).strip().lower()
        for pd in parent_docs_map.values()
    }
    known_companies.discard("")

    if company_filter:
        cf_lower = company_filter.lower()
        if cf_lower not in known_companies:
            cf_nospace = cf_lower.replace(" ", "")
            if cf_nospace in known_companies:
                return cf_nospace
            matched = next(
                (
                    c
                    for c in sorted(known_companies, key=len, reverse=True)
                    if c in cf_lower or cf_lower in c or c in cf_nospace or cf_nospace in c
                ),
                "",
            )
            return matched
        return cf_lower

    # company_filter가 비어있으면 질문 텍스트에서 직접 탐색
    q_lower = question.lower().replace(" ", "")
    for c in sorted(known_companies, key=len, reverse=True):
        if c in q_lower:
            return c
    return ""


def run_query_rewrite(
    question: str,
    llm: Any,
    parent_docs_map: dict[str, Document] | None = None,
    trace: dict | None = None,
) -> dict:
    """
    질문 분해 + LLM 재작성 + 동적 top-p 산출을 한 번에 수행한다.

    Parameters
    ----------
    trace : dict | None
        제공되면 이 dict 에 LLM 입출력을 채워 넣는다 (bench/ trace 용).
        keys: "prompt"(QUERY_REWRITE_PROMPT 포맷팅된 입력), "raw_output"(LLM 원문).
        production 동작에는 영향 없음.

    Returns
    -------
    {
      "question_type": "numeric"|"compare"|"descriptive",
      "k": int,
      "fetch_k": int,
      "score_threshold": float,
      "min_keep": int,
      "max_keep": int,
      "rewritten_query": str,    # 검색에 사용할 query (실패 시 원문)
      "company_filter": str,      # 인덱스 회사값으로 정규화됨 (없으면 "")
      "original_question": str,
    }
    """
    q_type = _classify_question(question)
    params = _get_dynamic_top_p(q_type)

    # LLM 재작성
    rewrite_chain = (
        QUERY_REWRITE_PROMPT
        | llm.bind(stop=["}\n```", "}\n\n", "}\n"])
        | StrOutputParser()
    )
    if trace is not None:
        trace["prompt"] = QUERY_REWRITE_PROMPT.format(question=question)
    try:
        rewritten_raw = rewrite_chain.invoke({"question": question}).strip()
    except Exception as exc:
        print(f"[Query Rewrite] LLM 호출 실패: {exc}. 원문 사용")
        rewritten_raw = ""
    if trace is not None:
        trace["raw_output"] = rewritten_raw

    rewritten_clean = _strip_think_blocks(rewritten_raw)

    rewritten_query = question
    company_filter = ""

    # non-greedy: thinking 블록 안의 예시 JSON과 실제 출력이 같이 잡히는 것을 방지
    match = re.search(r"\{.*?\}", rewritten_clean, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            rewritten_query = (parsed.get("query") or "").strip() or question
            company_filter = (parsed.get("company") or "").strip()
        except json.JSONDecodeError as e:
            print(f"[Query Rewrite] JSON 파싱 실패: {e}. raw={rewritten_clean[:150]!r}")
    elif rewritten_clean:
        # JSON 블록이 없으면 첫 줄에서 회사명 후보 추출
        first_line = rewritten_clean.splitlines()[0] if rewritten_clean else ""
        cand = re.search(r"[A-Za-z가-힣]{2,}", first_line)
        if cand:
            company_filter = cand.group(0).strip().lower()

    company_filter = _normalize_company_filter(company_filter, question, parent_docs_map)

    return {
        "question_type": q_type,
        "k": params["k"],
        "fetch_k": params["fetch_k"],
        "score_threshold": params["score_threshold"],
        "min_keep": params["min_keep"],
        "max_keep": params["max_keep"],
        "rewritten_query": rewritten_query,
        "company_filter": company_filter,
        "original_question": question,
    }
