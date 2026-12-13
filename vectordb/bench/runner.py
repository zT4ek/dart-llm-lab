"""헤드리스 RAG 러너. main.py:build_prompt_input의 Streamlit 의존을 제거한 버전.

retrieval_mode:
  - "parent_child": 기존 retrieve_parent_documents 사용 (parent_map 필요)
  - "bm25_hierarchical": 회사/연도 bucket 안에서 BM25 후보 검색 후 reranker 적용
  - "hybrid_hierarchical": 회사/연도 filter 안에서 dense FAISS + BM25 후보 병합 후 reranker 적용
  - "flat": vector_db.max_marginal_relevance_search 직접 호출 (parent 확장 없음)
"""

from __future__ import annotations

import math
import gc
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# bench/ 하위에서 import 시 vectordb 루트의 모듈을 찾을 수 있도록 보장
_VECTORDB_ROOT = str(Path(__file__).resolve().parent.parent)
if _VECTORDB_ROOT not in sys.path:
    sys.path.insert(0, _VECTORDB_ROOT)

from bench.financial_terms import (  # noqa: E402
    Bm25Expansions,
    EXPERIMENTAL_BM25_EXPANSIONS,
    GENERAL_FINANCIAL_BM25_EXPANSIONS,
    bm25_expansion_terms,
)
import torch  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GenerationConfig,
    pipeline,
)

import config  # noqa: E402
from data_processor import rerank_documents  # noqa: E402
from query_rewrite import DART_PROMPT, _strip_think_blocks, run_query_rewrite  # noqa: E402
from vector_store import (  # noqa: E402
    _company_alias_candidates,
    _matches_company,
    enrich_with_page_tables,
    retrieve_parent_documents,
)

# 4자리 연도 (1900~2099). 천단위 콤마 안의 부분 매칭은 양옆 lookbehind/lookahead 로 차단.
_YEAR_RE = re.compile(r"(?<![\d,])(?:19|20)\d{2}(?![\d,])")


def _detect_years(text: str) -> list[int]:
    if not text:
        return []
    return sorted({int(m.group(0)) for m in _YEAR_RE.finditer(text)})


def _year_match(chunk_years: list[int] | None, q_years: list[int]) -> bool:
    """질문 연도 ∩ 청크 연도 가 비면 reject. 단 청크 metadata에 years 가 없거나
    빈 리스트면 통과(연도 정보 없는 청크는 일반 정보일 가능성 — 차단 위험 회피)."""
    if not q_years:
        return True
    if not chunk_years:
        return True
    return bool(set(chunk_years) & set(q_years))


def _metadata_year_match(meta: dict, q_years: list[int]) -> bool:
    """질문 연도와 chunk metadata의 fiscal/content year를 매칭한다.

    DART 사업보고서는 2026년에 제출돼도 본문은 2025 회계연도를 묻는 경우가
    많다. 따라서 report_year보다 본문에서 추출한 years를 우선 사용해야
    "2025년 기준" 질문이 2026 제출 보고서라는 이유로 탈락하지 않는다.
    """
    if not q_years:
        return True
    chunk_years = meta.get("years")
    if chunk_years:
        return bool(set(chunk_years) & set(q_years))

    report_year = meta.get("report_year")
    if isinstance(report_year, str):
        try:
            report_year = int(report_year)
        except ValueError:
            report_year = None
    if isinstance(report_year, int) and not isinstance(report_year, bool):
        return report_year in set(q_years)
    return True


_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")
_TOKEN_PART_RE = re.compile(r"[0-9]+|[A-Za-z]+|[가-힣]+")
_FOUR_DIGIT_RE = re.compile(r"^(?:19|20)\d{2}$")
_KOREAN_TRAILING_PARTICLE_RE = re.compile(r"(?:은|는|이|가|을|를|의|에|에서|으로|로|와|과|도|만)$")
_QUERY_ENDINGS = ("입니까", "인가요", "인가", "입니다")

_QUERY_STOPWORDS = {
    "가",
    "기준",
    "기준일",
    "년",
    "는",
    "대해",
    "말",
    "몇",
    "무엇",
    "무엇인가요",
    "및",
    "얼마",
    "얼마인가요",
    "에",
    "에서",
    "으로",
    "은",
    "을",
    "의",
    "이",
    "인가",
    "인가요",
    "일",
    "중",
    "총",
    "언제인가요",
    "어디인가요",
    "한",
    "해",
}

_TABLE_QUERY_HINTS = {
    "개",
    "건",
    "금액",
    "말",
    "매출",
    "백만원",
    "보통주",
    "비율",
    "수",
    "원",
    "유동",
    "자산",
    "부채",
    "자본",
    "잔액",
    "주",
    "총액",
    "합계",
    "%",
}


def _strip_korean_particle(text: str) -> str:
    return _KOREAN_TRAILING_PARTICLE_RE.sub("", text.strip())


def _normalize_query_token(token: str) -> str:
    out = token
    for ending in _QUERY_ENDINGS:
        if out == ending:
            return ""
        if len(out) > len(ending) and out.endswith(ending):
            out = out[: -len(ending)]
            break
    return _strip_korean_particle(out)


@dataclass(frozen=True)
class RetrieverProfile:
    """검색 실험 옵션을 한곳에서 관리한다.

    `stable`은 retriever7 계열의 보수적 기본값이다. retriever8에서 시도한 넓은
    동의어 확장과 non-table page sibling은 `alias_page`로 격리해 회귀를 줄인다.
    """

    name: str
    bm25_expansions: Bm25Expansions
    numeric_sibling_pages: int = 12
    numeric_siblings_per_page: int = 12
    include_non_table_page_siblings: bool = False
    descriptive_sibling_pages: int = 0
    descriptive_siblings_per_page: int = 0
    preserve_numeric_heads: int = 10
    preserve_descriptive_heads: int = 3
    table_row_bonus: bool = False
    rank_page_siblings: bool = False
    normalize_query_terms: bool = False


_RETRIEVER_PROFILES: dict[str, RetrieverProfile] = {
    "stable": RetrieverProfile(
        name="stable",
        bm25_expansions=GENERAL_FINANCIAL_BM25_EXPANSIONS,
    ),
    "alias_page": RetrieverProfile(
        name="alias_page",
        bm25_expansions=GENERAL_FINANCIAL_BM25_EXPANSIONS + EXPERIMENTAL_BM25_EXPANSIONS,
        numeric_siblings_per_page=18,
        include_non_table_page_siblings=True,
        descriptive_sibling_pages=6,
        descriptive_siblings_per_page=8,
    ),
    "table_row": RetrieverProfile(
        name="table_row",
        bm25_expansions=GENERAL_FINANCIAL_BM25_EXPANSIONS,
        table_row_bonus=True,
    ),
    "page_ranked": RetrieverProfile(
        name="page_ranked",
        bm25_expansions=GENERAL_FINANCIAL_BM25_EXPANSIONS,
        rank_page_siblings=True,
    ),
    "query_norm": RetrieverProfile(
        name="query_norm",
        bm25_expansions=GENERAL_FINANCIAL_BM25_EXPANSIONS,
        normalize_query_terms=True,
    ),
}

RETRIEVER_PROFILE_NAMES = tuple(_RETRIEVER_PROFILES)


def _get_retriever_profile(name: str) -> RetrieverProfile:
    try:
        return _RETRIEVER_PROFILES[name]
    except KeyError as exc:
        valid = ", ".join(RETRIEVER_PROFILE_NAMES)
        raise ValueError(f"retriever_profile invalid: {name} (valid: {valid})") from exc


def _tokenize_bm25(
    text: str,
    *,
    drop_stopwords: bool = False,
    extra_stopwords: set[str] | None = None,
    normalize_query_terms: bool = False,
) -> list[str]:
    """Korean/English/numeric lexical tokens for filing QA BM25.

    DART 재무 PDF는 "연결대상종속회사", "발행주식총수"처럼 띄어쓰기와
    PDF 추출 상태가 흔들린다. 한국어 token에는 2~3글자 char n-gram을 함께
    넣어 lexical retriever가 재무 용어의 부분 일치를 잡게 한다.
    """
    if not text:
        return []
    text = unicodedata.normalize("NFC", text).lower()
    raw_tokens = _TOKEN_RE.findall(text)
    out: list[str] = []
    stops = _QUERY_STOPWORDS | (extra_stopwords or set()) if drop_stopwords else set()
    for raw in raw_tokens:
        # "2025년"처럼 숫자와 한글이 붙은 토큰은 그대로 n-gram화하면
        # "25년", "202" 같은 잡음이 커진다. 숫자/영문/한글 파트로 먼저 분리한다.
        parts = _TOKEN_PART_RE.findall(raw) if re.search(r"\d", raw) and re.search(r"[가-힣]", raw) else [raw]
        for token in parts:
            if drop_stopwords and normalize_query_terms and re.fullmatch(r"[가-힣]+", token):
                token = _normalize_query_token(token)
                if len(token) < 2:
                    continue
            if drop_stopwords and (token in stops or _FOUR_DIGIT_RE.match(token)):
                continue
            out.append(token)
            if re.fullmatch(r"[가-힣]+", token):
                compact = re.sub(r"[^가-힣]", "", token)
                for n in (2, 3):
                    if len(compact) >= n:
                        out.extend(
                            gram for gram in (compact[i : i + n] for i in range(len(compact) - n + 1))
                            if not drop_stopwords or gram not in stops
                        )
    return out


def _company_stopwords(company_filter: str | None) -> set[str]:
    if not company_filter:
        return set()
    aliases = _company_alias_candidates(company_filter)
    expanded: list[str] = []
    for alias in aliases or {company_filter}:
        compact = re.sub(r"\s+", "", alias)
        expanded.extend([
            alias,
            compact,
            f"{compact}의",
            f"{compact}는",
            f"{compact}은",
            f"{compact}주식회사",
            f"{compact}주식회사의",
        ])
    return set(_tokenize_bm25(" ".join(expanded)))


def _expand_query_for_bm25(
    query: str,
    bm25_expansions: Bm25Expansions | None = None,
) -> str:
    normalized = unicodedata.normalize("NFC", query)
    additions = bm25_expansion_terms(normalized, bm25_expansions)
    if not additions:
        return query
    return f"{query} {' '.join(additions)}"


def _tokenize_query_bm25(
    query: str,
    company_filter: str | None,
    bm25_expansions: Bm25Expansions | None = None,
    *,
    normalize_terms: bool = False,
) -> list[str]:
    expanded = _expand_query_for_bm25(query, bm25_expansions)
    return _tokenize_bm25(
        expanded,
        drop_stopwords=True,
        extra_stopwords=_company_stopwords(company_filter),
        normalize_query_terms=normalize_terms,
    )


def _extract_query_phrases(
    query: str,
    company_filter: str | None,
    bm25_expansions: Bm25Expansions | None = None,
    *,
    normalize_terms: bool = False,
) -> list[str]:
    expanded = _expand_query_for_bm25(query, bm25_expansions)
    company_terms = _company_stopwords(company_filter)
    phrases: list[str] = []
    quoted = re.findall(r"['\"]([^'\"]{2,})['\"]", expanded)
    phrases.extend(quoted)

    for raw in _TOKEN_RE.findall(expanded):
        for token in _TOKEN_PART_RE.findall(raw):
            if normalize_terms and re.fullmatch(r"[가-힣]+", token):
                token = _normalize_query_token(token)
            if len(token) < 2:
                continue
            if token in _QUERY_STOPWORDS or token in company_terms or _FOUR_DIGIT_RE.match(token):
                continue
            phrases.append(token)

    seen: set[str] = set()
    out: list[str] = []
    for phrase in phrases:
        norm = unicodedata.normalize("NFC", phrase).lower().strip()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
    return out


def _looks_table_question(query: str) -> bool:
    q = unicodedata.normalize("NFC", query)
    return any(hint in q for hint in _TABLE_QUERY_HINTS) or bool(re.search(r"\d", q))


def _document_index_text(doc: Document) -> str:
    meta = doc.metadata or {}
    section = str(meta.get("section") or "")
    heading_path = str(meta.get("heading_path") or "")
    content = doc.page_content or ""
    # 섹션/heading은 짧지만 표 제목과 주석 번호를 담고 있어, 본문보다 조금 더 반복해
    # lexical 검색에서 표의 의미를 잃지 않게 한다.
    return "\n".join(part for part in [section, heading_path, section, content] if part)


@dataclass(frozen=True)
class TableRecord:
    header_tokens: frozenset[str]
    row_tokens: frozenset[str]


def _markdown_cells(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return []
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def _is_markdown_separator(cells: list[str]) -> bool:
    return bool(cells) and all(
        not cell or re.fullmatch(r":?-{2,}:?", re.sub(r"\s+", "", cell))
        for cell in cells
    )


def _table_records(doc: Document) -> tuple[TableRecord, ...]:
    if (doc.metadata or {}).get("element_type") != "table":
        return ()

    rows: list[tuple[list[str], bool]] = []
    for line in (doc.page_content or "").splitlines():
        cells = _markdown_cells(line)
        if cells:
            rows.append((cells, _is_markdown_separator(cells)))
    if len(rows) < 2:
        return ()

    sep_idx = next((i for i, (_, is_sep) in enumerate(rows) if is_sep), None)
    if sep_idx is None:
        header = rows[0][0]
        data_rows = [cells for cells, is_sep in rows[1:] if not is_sep]
    else:
        header_idx = max((i for i in range(sep_idx) if not rows[i][1]), default=None)
        if header_idx is None:
            return ()
        header = rows[header_idx][0]
        data_rows = [cells for cells, is_sep in rows[sep_idx + 1 :] if not is_sep]

    header_text = " ".join(cell for cell in header if cell)
    records: list[TableRecord] = []
    for cells in data_rows:
        row_text = " ".join(cell for cell in cells if cell)
        if not row_text:
            continue
        paired_text = " ".join(
            f"{head} {cell}"
            for head, cell in zip(header, cells)
            if head and cell
        )
        records.append(
            TableRecord(
                header_tokens=frozenset(_tokenize_bm25(header_text, drop_stopwords=True)),
                row_tokens=frozenset(_tokenize_bm25(f"{row_text} {paired_text}", drop_stopwords=True)),
            )
        )
    return tuple(records)

def _extract_focus_phrases(query: str, company_filter: str | None) -> list[str]:
    normalized = unicodedata.normalize("NFC", query)
    phrases = re.findall(r"['\"]([^'\"]{2,})['\"]", normalized)
    phrases.extend(
        match.group(1).split()[-1]
        for match in re.finditer(r"([0-9A-Za-z가-힣().·ㆍ\s]{2,}?)(?:에\s*대한|에\s*대해)", normalized)
        if match.group(1).split()
    )

    company_terms = _company_stopwords(company_filter)
    out: list[str] = []
    seen: set[str] = set()
    for phrase in phrases:
        cleaned = _strip_korean_particle(phrase)
        tokens = _tokenize_bm25(cleaned, drop_stopwords=True)
        if not cleaned or not tokens or set(tokens) <= company_terms:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return out


def _table_row_bonus(
    q_terms: set[str],
    focus_terms: set[str],
    records: tuple[TableRecord, ...],
    *,
    table_like: bool,
) -> float:
    if not table_like or not q_terms or not focus_terms or not records:
        return 0.0

    metric_terms = q_terms - focus_terms or q_terms
    best = 0.0
    for record in records:
        header_terms = record.header_tokens
        row_terms = record.row_tokens
        overlap = q_terms & (header_terms | row_terms)
        if len(overlap) < 2:
            continue

        row_focus = focus_terms & row_terms
        header_focus = focus_terms & header_terms
        row_metric = metric_terms & row_terms
        header_metric = metric_terms & header_terms

        bonus = min(2.0, 0.12 * len(overlap))
        if focus_terms:
            if row_focus and header_metric:
                bonus += 4.0
            elif row_focus and row_metric:
                bonus += 2.0
            elif header_focus and row_metric:
                bonus += 0.5
        best = max(best, bonus)
    return best


def _phrase_bonus(query_phrases: list[str], doc: Document, *, table_like: bool) -> float:
    if not query_phrases:
        return 0.0
    meta = doc.metadata or {}
    section_text = unicodedata.normalize(
        "NFC",
        f"{meta.get('section') or ''} {meta.get('heading_path') or ''}",
    ).lower()
    content_text = unicodedata.normalize("NFC", doc.page_content or "").lower()
    content_head = content_text[:900]
    bonus = 0.0
    for phrase in query_phrases:
        if phrase in section_text:
            bonus += 2.0
        elif phrase in content_head:
            bonus += 1.2
        elif phrase in content_text:
            bonus += 0.45
    if table_like and (meta.get("element_type") == "table") and bonus:
        bonus *= 1.25
    return bonus


def _metadata_order(doc: Document) -> int:
    meta = doc.metadata or {}
    value = meta.get("child_idx") or meta.get("table_chunk_index") or 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _sibling_lexical_score(
    doc: Document,
    q_counts: Counter[str],
    q_phrases: list[str],
    *,
    table_like: bool,
) -> float:
    if not q_counts:
        return 0.0
    doc_counts = Counter(_tokenize_bm25(_document_index_text(doc)))
    score = 0.0
    for term, qf in q_counts.items():
        if term in doc_counts:
            score += min(doc_counts[term], 3) * qf
    score += _phrase_bonus(q_phrases, doc, table_like=table_like)
    if table_like and (doc.metadata or {}).get("element_type") == "table" and score > 0:
        score *= 1.08
    return score

# ---------------------------------------------------------------------------
# main.py에서 streamlit 의존 없이 가져올 수 있는 후처리 함수들 재구현
# (main.py는 import 시 st.set_page_config을 호출하므로 import 자체가 위험)
# ---------------------------------------------------------------------------

def parse_thinking_and_answer(text: str) -> tuple[str, str]:
    match = re.search(r"<think>(.*?)</think>(.*)", text, re.DOTALL)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    if "</think>" in text:
        parts = text.split("</think>", 1)
        return parts[0].strip(), parts[1].strip()
    return "", text.strip()


def truncate_at_role_token(text: str) -> str:
    # 모델별 turn 토큰 모두 cover:
    #   Qwen     : <|im_start|> / <|im_end|>
    #   gemma-2/3: <start_of_turn> / <end_of_turn>
    #   gemma-4  : <|turn> / <turn|>  + <|channel> / <channel|> (thinking)
    pattern = (
        r"<\|im_end\|>|<\|im_start\|>"
        r"|<start_of_turn>|<end_of_turn>"
        r"|<\|turn>|<turn\|>"
        r"|\buser\n|\bassistant\n"
    )
    return re.split(pattern, text)[0].strip()


_GEMMA_THOUGHT_BLOCK_RE = re.compile(
    r"<\|channel\>thought\b.*?<channel\|>", re.DOTALL | re.IGNORECASE
)
_GEMMA_GENERIC_CHANNEL_BLOCK_RE = re.compile(
    r"<\|channel\>[^<>\n]*\n.*?<channel\|>", re.DOTALL | re.IGNORECASE
)
_GEMMA_BOS_PREFIX_RE = re.compile(r"^\s*<bos>\s*", re.IGNORECASE)


def _strip_gemma_artifacts(text: str) -> str:
    """gemma-4 chat output에서 <|channel>thought 블록과 bos prefix 제거.

    gemma-4-31B-it는 <|channel>thought ... <channel|> 형식으로 thinking을 감싸므로
    Qwen용 <think>...</think> stripper로는 처리 불가. visible answer만 남긴다.
    """
    if not text:
        return ""
    cleaned = _GEMMA_THOUGHT_BLOCK_RE.sub("", text)
    cleaned = _GEMMA_GENERIC_CHANNEL_BLOCK_RE.sub("", cleaned)
    cleaned = _GEMMA_BOS_PREFIX_RE.sub("", cleaned)
    return cleaned.strip()


def _format_context(docs: list[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        src = meta.get("source", "?")
        page = meta.get("page", "?")
        section = meta.get("section", "")
        text = (doc.page_content or "")[:1200]
        parts.append(f"[문서{i}] (출처: {src} | p.{page} | {section})\n{text}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# 모델 로더 — @st.cache_resource 우회
# ---------------------------------------------------------------------------

def _load_llm_pipeline_uncached(model_id: str) -> HuggingFacePipeline:
    """model_loader.load_llm_pipeline의 본체를 그대로 재현해 캐시 없이 로드.

    streamlit의 @st.cache_resource는 함수 객체를 CachedFunc로 감싸 __wrapped__를
    노출하지 않는 경우가 있어, 가장 안전한 방법은 본체 재현이다.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype="auto",
        device_map=config.DEVICE,
        trust_remote_code=True,
    )
    # 모델 계열별 turn-end 토큰을 모두 eos에 추가해 generate가 적절히 멈추게 한다.
    #   Qwen     : <|im_end|>
    #   gemma-2/3: <end_of_turn>
    #   gemma-4  : <turn|>  (chat template이 비표준)
    # convert_tokens_to_ids는 미존재 토큰을 unk_id로 반환하므로 unk 필터링 필수.
    eos_ids = [tokenizer.eos_token_id]
    for candidate in ("<|im_end|>", "<end_of_turn>", "<turn|>"):
        tid = tokenizer.convert_tokens_to_ids(candidate)
        if isinstance(tid, int) and tid != tokenizer.unk_token_id and tid not in eos_ids:
            eos_ids.append(tid)
    eos_ids = [i for i in eos_ids if isinstance(i, int)]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model.generation_config = GenerationConfig(
        max_new_tokens=config.GEN_CONFIG["max_new_tokens"],
        max_length=config.GEN_CONFIG["max_new_tokens"] + 2048,
        temperature=config.GEN_CONFIG["temperature"],
        top_p=config.GEN_CONFIG["top_p"],
        repetition_penalty=config.GEN_CONFIG["repetition_penalty"],
        do_sample=True,
        eos_token_id=eos_ids if eos_ids else None,
        pad_token_id=pad_id,
    )
    # return_full_text=False: pipeline이 입력 prompt를 제외하고 새로 생성된 텍스트만 반환.
    # ChatHuggingFace가 모델별 출력 파싱 패턴을 잘못 잡아 답변이 잘리는 문제 회피.
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        return_full_text=False,
    )
    return HuggingFacePipeline(pipeline=pipe)


def _load_reranker_uncached(model_id: str) -> dict:
    """model_loader.load_reranker_model 본체 재현."""
    if "bge-reranker" in model_id.lower():
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if config.DEVICE == "cuda" else torch.float32,
            device_map=config.DEVICE,
            trust_remote_code=True,
        ).eval()
        return {
            "kind": "sequence_classification",
            "model": model,
            "tokenizer": tokenizer,
            "max_length": 512,
        }

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        device_map=config.DEVICE,
        trust_remote_code=True,
    ).eval()
    token_true_id = tokenizer.convert_tokens_to_ids("yes")
    token_false_id = tokenizer.convert_tokens_to_ids("no")
    prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return {
        "kind": "qwen_yes_no",
        "model": model,
        "tokenizer": tokenizer,
        "token_true_id": token_true_id,
        "token_false_id": token_false_id,
        "prefix_tokens": tokenizer.encode(prefix, add_special_tokens=False),
        "suffix_tokens": tokenizer.encode(suffix, add_special_tokens=False),
    }


def load_models(
    llm_id: str,
    embedding_id: str,
    reranker_id: str,
) -> tuple:
    """(llm, embeddings, reranker)를 @st.cache_resource 우회해서 로드한다.

    구현 결정: model_loader의 함수들은 @st.cache_resource로 래핑되어 있어
    Streamlit 런타임 컨텍스트 밖에서 호출하면 경고/오류가 난다. .__wrapped__는
    streamlit 버전에 따라 노출되지 않을 수 있어, 함수 본체를 이 모듈에 그대로
    복제(_load_llm_pipeline_uncached / _load_reranker_uncached)하는 방식을
    택했다. 임베딩(build_embeddings)은 streamlit 캐시가 없으므로 직접 호출.
    """
    from vector_store import build_embeddings  # local import: 빌드 모듈 부작용 회피

    llm_pipeline = _load_llm_pipeline_uncached(llm_id)
    llm = ChatHuggingFace(llm=llm_pipeline)
    embeddings = build_embeddings(embedding_id)
    reranker = _load_reranker_uncached(reranker_id)
    return llm, embeddings, reranker


def cleanup_gpu():
    """LLM 교체 시 GPU 메모리 누수 방지. 호출 측에서 명시적으로 del 후 호출."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# ---------------------------------------------------------------------------
# Trace dump — LLM 입출력을 별도 디렉토리에 JSON 으로 저장
# ---------------------------------------------------------------------------

def _doc_brief(doc) -> dict:
    """Document → trace 용 요약 dict. 본문은 길이 제한 없이 그대로 저장 (디버그용)."""
    meta = doc.metadata or {}
    return {
        "source": meta.get("source"),
        "page": meta.get("page"),
        "element_type": meta.get("element_type"),
        "section": meta.get("section"),
        "company": meta.get("company"),
        "report_year": meta.get("report_year"),
        "years": meta.get("years"),
        "content": doc.page_content or "",
    }


def _dump_trace(
    *,
    trace_dir: Path,
    trace_id: str,
    trace_extra: dict,
    question: str,
    rewrite_io: dict,
    rewrite_parsed: dict,
    merged: list,
    ranked_with_scores: list,
    answer_prompt: str,
    raw_answer: str,
    parsed_answer: str,
) -> None:
    """LLM 입출력 + 검색/리랭크 결과를 {trace_dir}/{trace_id}.json 에 저장."""
    trace_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "trace_id": trace_id,
        **trace_extra,
        "question": question,
        "rewrite": {
            "prompt": rewrite_io.get("prompt"),
            "raw_output": rewrite_io.get("raw_output"),
            "parsed": rewrite_parsed,
        },
        "retrieved": [_doc_brief(d) for d in merged],
        "reranked": [
            {"score": float(s), **_doc_brief(d)} for s, d in ranked_with_scores
        ],
        "answer": {
            "prompt": answer_prompt,
            "raw_output": raw_answer,
            "parsed": parsed_answer,
        },
    }
    out = trace_dir / f"{trace_id}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 헤드리스 RAG 러너
# ---------------------------------------------------------------------------

class HierarchicalBm25Retriever:
    """Fin-RATE식 entity-year bucket routing + BM25 후보 검색.

    논문은 LT-QA에서 temporal mismatch가 핵심 병목이라고 보고, corpus를
    company/year bucket으로 제한한 뒤 BM25+reranker를 적용한다. 여기서는
    외부 Elasticsearch 의존 없이 FAISS docstore의 Document들 위에 in-memory
    BM25를 구성한다.
    """

    def __init__(self, docs: list[Document], *, build_table_records: bool = False):
        self.docs = docs
        self.doc_tokens = [_tokenize_bm25(_document_index_text(d)) for d in docs]
        self.table_records = [_table_records(d) for d in docs] if build_table_records else [()] * len(docs)
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0.0
        self.term_freqs = [Counter(toks) for toks in self.doc_tokens]

        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        n_docs = max(1, len(self.docs))
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    @classmethod
    def from_faiss(cls, vector_db, *, build_table_records: bool = False) -> "HierarchicalBm25Retriever":
        docstore = getattr(vector_db, "docstore", None)
        raw = getattr(docstore, "_dict", {}) if docstore is not None else {}
        return cls(list(raw.values()), build_table_records=build_table_records)

    def _candidate_indices(
        self,
        *,
        company_filter: str | None,
        q_years: list[int],
        meta_filter,
    ) -> list[int]:
        def matches(idx: int, *, use_company: bool, use_year: bool) -> bool:
            meta = self.docs[idx].metadata or {}
            if meta_filter is not None and not meta_filter(meta):
                return False
            if use_company and company_filter and not _matches_company(meta, company_filter):
                return False
            if use_year and not _metadata_year_match(meta, q_years):
                return False
            return True

        # strict entity-year bucket first. If sparse metadata over-filters, relax
        # in the same order as the Fin-RATE fallback idea: structured bucket -> global.
        plans = [
            (bool(company_filter), bool(q_years)),
            (bool(company_filter), False),
            (False, bool(q_years)),
            (False, False),
        ]
        seen_plans: set[tuple[bool, bool]] = set()
        for use_company, use_year in plans:
            plan = (use_company, use_year)
            if plan in seen_plans:
                continue
            seen_plans.add(plan)
            idxs = [
                idx for idx in range(len(self.docs))
                if matches(idx, use_company=use_company, use_year=use_year)
            ]
            if idxs:
                return idxs
        return []

    def search(
        self,
        query: str,
        *,
        k: int,
        company_filter: str | None,
        q_years: list[int],
        meta_filter=None,
        bm25_expansions: Bm25Expansions | None = None,
        table_row_bonus: bool = False,
        normalize_query_terms: bool = False,
    ) -> list[Document]:
        focus_phrases = _extract_focus_phrases(query, company_filter)
        use_query_norm = normalize_query_terms and not focus_phrases
        q_terms = _tokenize_query_bm25(
            query,
            company_filter,
            bm25_expansions,
            normalize_terms=use_query_norm,
        )
        if not q_terms:
            return []
        q_counts = Counter(q_terms)
        q_term_set = set(q_terms)
        focus_terms = set(
            _tokenize_bm25(
                " ".join(focus_phrases),
                drop_stopwords=True,
            )
        )
        q_phrases = _extract_query_phrases(
            query,
            company_filter,
            bm25_expansions,
            normalize_terms=use_query_norm,
        )
        table_like = _looks_table_question(query)
        candidates = self._candidate_indices(
            company_filter=company_filter,
            q_years=q_years,
            meta_filter=meta_filter,
        )
        if not candidates:
            return []

        k1 = 1.5
        b = 0.75
        avgdl = self.avgdl or 1.0
        scored: list[tuple[float, int]] = []
        for idx in candidates:
            score = 0.0
            tf = self.term_freqs[idx]
            dl = self.doc_lens[idx] or 1
            for term, qf in q_counts.items():
                freq = tf.get(term, 0)
                if not freq:
                    continue
                denom = freq + k1 * (1.0 - b + b * dl / avgdl)
                score += self.idf.get(term, 0.0) * (freq * (k1 + 1.0) / denom) * qf
            score += _phrase_bonus(q_phrases, self.docs[idx], table_like=table_like)
            if table_row_bonus:
                score += _table_row_bonus(
                    q_term_set,
                    focus_terms,
                    self.table_records[idx],
                    table_like=table_like,
                )
            if table_like and (self.docs[idx].metadata or {}).get("element_type") == "table" and score > 0:
                score *= 1.12
            if score > 0:
                scored.append((score, idx))

        if not scored:
            return [self.docs[idx] for idx in candidates[:k]]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [self.docs[idx] for _, idx in scored[:k]]


class HeadlessRagRunner:
    """Streamlit 없는 RAG 러너.

    retrieval_mode in {"flat", "parent_child", "bm25_hierarchical", "hybrid_hierarchical"}.
    """

    def __init__(
        self,
        llm,
        reranker,
        vector_db,
        parent_map: dict | None = None,
        retrieval_mode: str = "flat",
        retriever_profile: str = "stable",
    ):
        if retrieval_mode not in {
            "flat",
            "parent_child",
            "bm25_hierarchical",
            "hybrid_hierarchical",
        }:
            raise ValueError(f"retrieval_mode invalid: {retrieval_mode}")
        if retrieval_mode == "parent_child" and not parent_map:
            # parent_map 없이 parent_child를 부르면 retrieve_parent_documents가
            # child_hits를 그대로 돌려줘 flat과 사실상 같아져 측정이 오염된다.
            raise ValueError("parent_child 모드는 parent_map이 필요합니다.")
        self.llm = llm
        self.reranker = reranker
        self.vector_db = vector_db
        self.parent_map = parent_map or {}
        self.retrieval_mode = retrieval_mode
        self.retriever_profile = _get_retriever_profile(retriever_profile)
        self.bm25 = (
            HierarchicalBm25Retriever.from_faiss(
                vector_db,
                build_table_records=self.retriever_profile.table_row_bonus,
            )
            if retrieval_mode in {"bm25_hierarchical", "hybrid_hierarchical"}
            else None
        )
        self._answer_chain = (DART_PROMPT | llm | StrOutputParser()) if llm is not None else None

    @staticmethod
    def _merge_docs(*groups: list[Document]) -> list[Document]:
        seen: set = set()
        merged: list[Document] = []
        for docs in groups:
            for doc in docs:
                meta = doc.metadata or {}
                key = meta.get("parent_id") or (
                    meta.get("source", ""),
                    meta.get("page"),
                    meta.get("child_idx") or meta.get("table_chunk_index") or 0,
                    hash(doc.page_content or ""),
                )
                if key in seen:
                    continue
                seen.add(key)
                merged.append(doc)
        return merged

    @staticmethod
    def _doc_key(doc: Document) -> tuple:
        meta = doc.metadata or {}
        return meta.get("parent_id") or (
            meta.get("source", ""),
            meta.get("page"),
            meta.get("child_idx") or meta.get("table_chunk_index") or 0,
            hash(doc.page_content or ""),
        )

    def _preserve_retriever_heads(
        self,
        ranked_with_scores: list[tuple[float, Document]],
        retrieved_docs: list[Document],
        *,
        keep: int,
    ) -> list[tuple[float, Document]]:
        """Reranker가 숫자/표 근거를 과감히 버릴 때 retriever 상위 근거를 보존한다."""
        if keep <= 0:
            return ranked_with_scores
        seen = {self._doc_key(doc) for _, doc in ranked_with_scores}
        out = list(ranked_with_scores)
        for doc in retrieved_docs[:keep]:
            key = self._doc_key(doc)
            if key in seen:
                continue
            seen.add(key)
            out.append((-1.0, doc))
        return out

    def _expand_page_table_siblings(
        self,
        docs: list[Document],
        *,
        company_filter: str | None,
        query: str,
        bm25_expansions: Bm25Expansions,
        normalize_query_terms: bool,
        max_pages: int = 12,
        max_siblings_per_page: int = 12,
        include_non_tables: bool = False,
        rank_siblings: bool = False,
    ) -> list[Document]:
        """분할된 같은 페이지 조각을 후보군에 보강한다.

        긴 표는 splitter 때문에 여러 Document로 나뉘며, 상위 hit에는 표의 헤더나
        앞부분만 잡히고 정답 행은 같은 page의 뒤쪽 조각에 있는 일이 잦다.
        일부 DART 항목은 핵심 값이 heading/paragraph 조각에 있으므로, 필요 시
        table 이외의 같은 page sibling도 함께 보강한다.
        """
        if not docs:
            return docs
        docstore_dict: dict[str, Any] = getattr(getattr(self.vector_db, "docstore", None), "_dict", {})
        if not docstore_dict:
            return docs

        pages: list[tuple[str, Any]] = []
        seen_pages: set[tuple[str, Any]] = set()
        for doc in docs:
            meta = doc.metadata or {}
            page = meta.get("page")
            source = str(meta.get("source", ""))
            if page is None:
                continue
            key = (source, page)
            if key in seen_pages:
                continue
            seen_pages.add(key)
            pages.append(key)
            if len(pages) >= max_pages:
                break

        if not pages:
            return docs

        q_counts: Counter[str] = Counter()
        q_phrases: list[str] = []
        table_like = _looks_table_question(query)
        if rank_siblings:
            use_query_norm = normalize_query_terms and not _extract_focus_phrases(query, company_filter)
            q_terms = _tokenize_query_bm25(
                query,
                company_filter,
                bm25_expansions,
                normalize_terms=use_query_norm,
            )
            q_counts = Counter(q_terms)
            q_phrases = _extract_query_phrases(
                query,
                company_filter,
                bm25_expansions,
                normalize_terms=use_query_norm,
            )

        existing_doc_keys = {self._doc_key(doc) for doc in docs}
        extras_by_page: dict[tuple[str, Any], list[Document]] = {}
        for source, page in pages:
            found = 0
            extras: list[Document] = []
            for candidate in docstore_dict.values():
                if not isinstance(candidate, Document):
                    continue
                meta = candidate.metadata or {}
                element_type = meta.get("element_type")
                if include_non_tables:
                    if element_type not in {"table", "paragraph", "heading"}:
                        continue
                elif element_type != "table":
                    continue
                if str(meta.get("source", "")) != source or meta.get("page") != page:
                    continue
                if company_filter and not _matches_company(meta, company_filter):
                    continue
                key = self._doc_key(candidate)
                if key in existing_doc_keys:
                    continue
                existing_doc_keys.add(key)
                extras.append(candidate)
                found += 1
                if found >= max_siblings_per_page:
                    break
            if extras:
                if rank_siblings:
                    extras.sort(
                        key=lambda doc: (
                            _sibling_lexical_score(
                                doc,
                                q_counts,
                                q_phrases,
                                table_like=table_like,
                            ),
                            -_metadata_order(doc),
                        ),
                        reverse=True,
                    )
                extras_by_page[(source, page)] = extras

        if not extras_by_page:
            return docs

        out: list[Document] = []
        emitted: set[tuple[str, Any]] = set()
        emitted_docs: set = set()
        for doc in docs:
            key = self._doc_key(doc)
            if key not in emitted_docs:
                out.append(doc)
                emitted_docs.add(key)
            meta = doc.metadata or {}
            page_key = (str(meta.get("source", "")), meta.get("page"))
            if page_key in extras_by_page and page_key not in emitted:
                for extra in extras_by_page[page_key]:
                    extra_key = self._doc_key(extra)
                    if extra_key in emitted_docs:
                        continue
                    out.append(extra)
                    emitted_docs.add(extra_key)
                emitted.add(page_key)
        return out

    def _retrieve(
        self,
        query: str,
        k: int,
        fetch_k: int,
        meta_filter,
        *,
        company_filter: str | None = None,
        q_years: list[int] | None = None,
        prefer_lexical: bool = False,
    ) -> list[Document]:
        if self.retrieval_mode == "bm25_hierarchical":
            assert self.bm25 is not None
            return self.bm25.search(
                query,
                k=max(k, fetch_k * 4, 60),
                company_filter=company_filter,
                q_years=q_years or [],
                meta_filter=None,
                bm25_expansions=self.retriever_profile.bm25_expansions,
                table_row_bonus=self.retriever_profile.table_row_bonus,
                normalize_query_terms=self.retriever_profile.normalize_query_terms,
            )
        if self.retrieval_mode == "hybrid_hierarchical":
            assert self.bm25 is not None
            bm25_k = max(k, fetch_k * 4, 60)
            dense_k = max(k, fetch_k * 3, 45)
            bm25_docs = self.bm25.search(
                query,
                k=bm25_k,
                company_filter=company_filter,
                q_years=q_years or [],
                meta_filter=None,
                bm25_expansions=self.retriever_profile.bm25_expansions,
                table_row_bonus=self.retriever_profile.table_row_bonus,
                normalize_query_terms=self.retriever_profile.normalize_query_terms,
            )
            dense_kwargs: dict[str, Any] = {
                "k": dense_k,
                "fetch_k": max(dense_k * 4, fetch_k * 8, 100),
                "lambda_mult": config.MMR_LAMBDA,
            }
            if meta_filter is not None:
                dense_kwargs["filter"] = meta_filter
            dense_docs = self.vector_db.max_marginal_relevance_search(query, **dense_kwargs)
            if prefer_lexical:
                return self._merge_docs(bm25_docs, dense_docs)
            return self._merge_docs(dense_docs, bm25_docs)
        if self.retrieval_mode == "parent_child":
            return retrieve_parent_documents(
                self.vector_db,
                self.parent_map,
                query,
                k=k,
                fetch_k=fetch_k,
                lambda_mult=config.MMR_LAMBDA,
                filter=meta_filter,
            )
        kwargs: dict[str, Any] = {
            "k": k,
            "fetch_k": fetch_k,
            "lambda_mult": config.MMR_LAMBDA,
        }
        if meta_filter is not None:
            kwargs["filter"] = meta_filter
        return self.vector_db.max_marginal_relevance_search(query, **kwargs)

    def _make_meta_filter(self, company_filter: str | None, q_years: list[int]):
        if company_filter and q_years:
            def _filter(meta, _cf=company_filter, _qy=q_years):
                return _matches_company(meta, _cf) and _metadata_year_match(meta, _qy)
            return _filter
        if company_filter:
            return lambda meta, _cf=company_filter: _matches_company(meta, _cf)
        if q_years:
            return lambda meta, _qy=q_years: _year_match(meta.get("years"), _qy)
        return None

    def _expand_retrieved_context(
        self,
        merged: list[Document],
        *,
        company_filter: str | None,
        query: str,
        question_type: str | None,
        k: int,
    ) -> tuple[list[Document], list[Document]]:
        profile = self.retriever_profile
        is_numeric_like = question_type in {"numeric", "compare"}
        preserve_n = (
            profile.preserve_numeric_heads
            if is_numeric_like
            else min(profile.preserve_descriptive_heads, k)
        )
        retriever_head_docs = merged[:preserve_n]

        merged = enrich_with_page_tables(self.vector_db, merged, company_filter=company_filter)
        page_sibling_question = is_numeric_like or _looks_table_question(query)
        if page_sibling_question and profile.numeric_sibling_pages > 0:
            merged = self._expand_page_table_siblings(
                merged,
                company_filter=company_filter,
                query=query,
                bm25_expansions=profile.bm25_expansions,
                normalize_query_terms=profile.normalize_query_terms,
                max_pages=profile.numeric_sibling_pages,
                max_siblings_per_page=profile.numeric_siblings_per_page,
                include_non_tables=profile.include_non_table_page_siblings,
                rank_siblings=profile.rank_page_siblings,
            )
            retriever_head_docs = self._merge_docs(retriever_head_docs, merged[:preserve_n])
        elif question_type == "descriptive" and profile.descriptive_sibling_pages > 0:
            merged = self._expand_page_table_siblings(
                merged,
                company_filter=company_filter,
                query=query,
                bm25_expansions=profile.bm25_expansions,
                normalize_query_terms=profile.normalize_query_terms,
                max_pages=profile.descriptive_sibling_pages,
                max_siblings_per_page=profile.descriptive_siblings_per_page,
                include_non_tables=profile.include_non_table_page_siblings,
                rank_siblings=profile.rank_page_siblings,
            )
            retriever_head_docs = self._merge_docs(retriever_head_docs, merged[:preserve_n])
        return merged, retriever_head_docs

    def retrieve_only(
        self,
        query: str,
        *,
        k: int,
        fetch_k: int,
        company_filter: str | None = None,
        question_type: str | None = None,
        use_year_filter: bool = False,
    ) -> list[Document]:
        """LLM/reranker 없이 현재 retrieval profile의 후보 recall만 측정한다."""
        q_years = _detect_years(query) if (
            use_year_filter
            or self.retrieval_mode in {"bm25_hierarchical", "hybrid_hierarchical"}
        ) else []
        meta_filter = self._make_meta_filter(company_filter, q_years)
        docs = self._retrieve(
            query,
            k,
            fetch_k,
            meta_filter,
            company_filter=company_filter,
            q_years=q_years,
            prefer_lexical=question_type in {"numeric", "compare"} or _looks_table_question(query),
        )
        merged = self._merge_docs(docs)
        merged, _ = self._expand_retrieved_context(
            merged,
            company_filter=company_filter,
            query=query,
            question_type=question_type,
            k=k,
        )
        return merged

    def run(
        self,
        query: str,
        company_override: str | None = None,
        qtype_override: str | None = None,
        use_year_filter: bool = False,
        trace_dir: Path | None = None,
        trace_id: str | None = None,
        trace_extra: dict | None = None,
    ) -> dict:
        """평가 harness 에서 production 분류기 우회용 override.

        company_override: query_rewrite의 LLM이 추출한 회사 대신 dataset 라벨 사용.
        qtype_override:   query_rewrite의 정규식 분류 대신 dataset의 qtype 사용
            (numeric/compare/descriptive 중 하나). 이 값이 RERANK_BY_TYPE 의 키와
            일치하면 k/fetch_k/score_threshold/min_keep/max_keep 이 dataset 라벨 기준
            으로 결정된다. None이면 기존 query_rewrite 결과를 그대로 사용.
        use_year_filter:  질문 텍스트에서 4자리 연도를 추출, chunk metadata.years
            와 교집합이 있는 chunk 만 통과. Fin-RATE (arXiv:2602.07294) 의
            (entity, year) hierarchical retrieval 의 year 축. 청크에 years
            metadata 가 없으면(또는 빈 리스트) 통과(차단 위험 회피).
        trace_dir / trace_id: 둘 다 주어지면 LLM 입출력 + 검색 결과를
            {trace_dir}/{trace_id}.json 에 저장. 디버그/추론 실패 사후 분석용.
        trace_extra: trace 파일에 추가로 박을 메타(qid 외 qtype/company/GT 등)."""
        if self.llm is None or self._answer_chain is None:
            raise ValueError("HeadlessRagRunner.run requires an LLM. Use retrieve_only() for retrieval-only evaluation.")
        rewrite_trace: dict | None = {} if trace_dir and trace_id else None
        rw = run_query_rewrite(query, self.llm, self.parent_map or None, trace=rewrite_trace)

        if qtype_override and qtype_override in config.RERANK_BY_TYPE:
            params = config.RERANK_BY_TYPE[qtype_override]
            rw = dict(rw)
            rw["question_type"] = qtype_override
            rw["k"] = params["k"]
            rw["fetch_k"] = params["fetch_k"]
            rw["score_threshold"] = params["score_threshold"]
            rw["min_keep"] = params["min_keep"]
            rw["max_keep"] = params["max_keep"]

        cf = company_override if company_override is not None else rw["company_filter"]
        q_years = _detect_years(query) if (
            use_year_filter
            or self.retrieval_mode in {"bm25_hierarchical", "hybrid_hierarchical"}
        ) else []
        meta_filter = self._make_meta_filter(cf, q_years)

        docs_original = self._retrieve(
            rw["original_question"],
            rw["k"],
            rw["fetch_k"],
            meta_filter,
            company_filter=cf,
            q_years=q_years,
            prefer_lexical=rw.get("question_type") in {"numeric", "compare"} or _looks_table_question(query),
        )

        docs_rewritten: list[Document] = []
        if rw["rewritten_query"] and rw["rewritten_query"] != rw["original_question"]:
            docs_rewritten = self._retrieve(
                rw["rewritten_query"],
                rw["k"],
                rw["fetch_k"],
                meta_filter,
                company_filter=cf,
                q_years=q_years,
                prefer_lexical=rw.get("question_type") in {"numeric", "compare"} or _looks_table_question(query),
            )

        seen: set = set()
        merged: list[Document] = []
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

        profile = self.retriever_profile
        merged, retriever_head_docs = self._expand_retrieved_context(
            merged,
            company_filter=cf,
            query=query,
            question_type=rw.get("question_type"),
            k=rw["k"],
        )

        ranked_with_scores = rerank_documents(
            query,
            merged,
            self.reranker,
            score_threshold=rw["score_threshold"],
            min_keep=rw["min_keep"],
            max_keep=rw["max_keep"],
            return_scores=True,
        )
        ranked_with_scores = self._preserve_retriever_heads(
            ranked_with_scores,
            retriever_head_docs,
            keep=len(retriever_head_docs),
        )

        context = _format_context([doc for _, doc in ranked_with_scores])
        answer_prompt = DART_PROMPT.format(context=context, question=query)
        try:
            raw_answer = self._answer_chain.invoke({"context": context, "question": query})
        except Exception as exc:
            raw_answer = f"[LLM 호출 실패] {exc}"

        _, answer = parse_thinking_and_answer(raw_answer)
        answer = _strip_think_blocks(truncate_at_role_token(answer))
        # gemma-4의 <|channel>thought / <bos> 잔재까지 추가 정리 (Qwen에는 영향 없음)
        answer = _strip_gemma_artifacts(answer)

        if trace_dir is not None and trace_id is not None:
            _dump_trace(
                trace_dir=Path(trace_dir),
                trace_id=trace_id,
                trace_extra=trace_extra or {},
                question=query,
                rewrite_io=rewrite_trace or {},
                rewrite_parsed=rw,
                merged=merged,
                ranked_with_scores=ranked_with_scores,
                answer_prompt=answer_prompt,
                raw_answer=raw_answer,
                parsed_answer=answer,
            )

        return {
            "answer": answer,
            "retrieved_docs": merged,
            "reranked_docs": ranked_with_scores,
            "rewrite_info": rw,
            "retriever_profile": profile.name,
        }
