"""bench/metrics.py — retrieval-only 메트릭과 RAGAS wrapper.

1차 retrieval-only 함수들은 LLM 호출 없이 빠르게 동작한다. RAGAS는 무겁기 때문에
관련 import는 evaluate_ragas() 내부에서 lazy하게 수행한다.
"""

import math
import os
import re
import unicodedata

from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# 답변 정규화 — 표기 차이 흡수용 비교 헬퍼
#
# 예측 답변 ↔ ground_truth 비교 시 다음 표기 차이를 동치로 본다:
#   - 한글 NFD/NFC 자모 분리 (파일시스템과 PDF 추출 결과가 섞여 있음)
#   - 종결 어미(입니다/이다 등) 유무
#   - 천단위 콤마/공백 (1,648,558 ↔ 1648558)
#   - 퍼센트 ↔ 소수 (45.95% ↔ 0.4595) — PDF 표는 종종 0.xxxx로 적혀 있다
#   - 재무 단위 변환 (156,312천원 ↔ 156,312,000원,
#     1,264,744억원 ↔ 126조 4,744억원, 43,601,051백만원 ↔ 43조 6,010억원)
#   - 인 ↔ 명 (사내이사 3인 ↔ 3명)
# ---------------------------------------------------------------------------

_TAIL_ENDING_RE = re.compile(r"(입니다|이다|이에요|예요|임)\s*\.?\s*$")
_PUNCT_WS_RE = re.compile(r"[\s,，.()()\[\]【】「」『』·]+")
_PERSON_UNIT_RE = re.compile(r"(\d)\s*인(?![가-힣A-Za-z])")
_NUM_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:[,\s]\d{3})+|\d+)(\.\d+)?(\s*%)?")
_NUM_TOKEN_PATTERN = r"(?:\d{1,3}(?:[,\s]\d{3})+|\d+)(?:\.\d+)?"
_JO_EOK_RE = re.compile(
    rf"(?<![\d.])(?P<jo>{_NUM_TOKEN_PATTERN})\s*조(?:\s*(?P<eok>{_NUM_TOKEN_PATTERN})\s*억)?\s*원?"
)
_MONEY_RE = re.compile(
    rf"(?<![\d.])(?P<num>{_NUM_TOKEN_PATTERN})\s*(?P<unit>백만원|천원|억원|조원|원)"
)
_COUNT_RE = re.compile(
    rf"(?<![\d.])(?P<num>{_NUM_TOKEN_PATTERN})\s*(?P<scale>백만|만|천)?\s*(?P<unit>개사|건|개|명|인|주|대|회)"
)
_RATIO_RE = re.compile(rf"(?<![\d.])(?P<num>{_NUM_TOKEN_PATTERN})\s*배")
_PERCENT_WORD_RE = re.compile(rf"(?<![\d.])(?P<num>{_NUM_TOKEN_PATTERN})\s*(?:퍼센트|프로)")
_MONEY_FACTORS = {
    "원": 1.0,
    "천원": 1_000.0,
    "백만원": 1_000_000.0,
    "억원": 100_000_000.0,
    "조원": 1_000_000_000_000.0,
}
_COUNT_SCALE_FACTORS = {
    "": 1.0,
    None: 1.0,
    "천": 1_000.0,
    "만": 10_000.0,
    "백만": 1_000_000.0,
}
_RAW_MONEY_FACTORS = (1.0, 1_000.0, 10_000.0, 1_000_000.0, 100_000_000.0, 1_000_000_000_000.0)
_RAW_COUNT_FACTORS = (1.0, 1_000.0, 10_000.0, 1_000_000.0)


Quantity = tuple[str, float]


def normalize_answer(s: str) -> str:
    """답변 비교용 텍스트 정규화. NFC + 꼬리어미·단위 동의어·공백/구두점 제거."""
    if not s:
        return ""
    s = unicodedata.normalize("NFC", s)
    s = _TAIL_ENDING_RE.sub("", s.strip())
    s = _PERSON_UNIT_RE.sub(r"\1명", s)
    s = _PUNCT_WS_RE.sub("", s)
    return s


def _parse_num_token(token: str) -> float | None:
    token = re.sub(r"[,\s]", "", token or "")
    if not token:
        return None
    try:
        return float(token)
    except ValueError:
        return None


def _overlaps(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    return any(span[0] < end and start < span[1] for start, end in spans)


def extract_scaled_quantities(s: str) -> list[Quantity]:
    """금액/수량/퍼센트/배율을 가능한 공통 단위로 정규화해 추출한다.

    금액은 원 단위, 수량은 개별 단위, 퍼센트는 소수, 배율은 원 수치로 둔다.
    표 안에서는 단위가 문장 밖에 따로 적히는 경우가 많아 raw number fallback은
    numbers_match()에서 별도로 적용한다.
    """
    if not s:
        return []
    s = unicodedata.normalize("NFC", s)
    out: list[Quantity] = []
    occupied: list[tuple[int, int]] = []

    for m in _JO_EOK_RE.finditer(s):
        jo = _parse_num_token(m.group("jo"))
        if jo is None:
            continue
        eok = _parse_num_token(m.group("eok") or "0") or 0.0
        out.append(("money", jo * _MONEY_FACTORS["조원"] + eok * _MONEY_FACTORS["억원"]))
        occupied.append(m.span())

    for m in _MONEY_RE.finditer(s):
        if _overlaps(m.span(), occupied):
            continue
        num = _parse_num_token(m.group("num"))
        if num is None:
            continue
        out.append(("money", num * _MONEY_FACTORS[m.group("unit")]))

    for m in _COUNT_RE.finditer(s):
        num = _parse_num_token(m.group("num"))
        if num is None:
            continue
        out.append(("count", num * _COUNT_SCALE_FACTORS.get(m.group("scale"), 1.0)))

    for m in _PERCENT_WORD_RE.finditer(s):
        num = _parse_num_token(m.group("num"))
        if num is not None:
            out.append(("percent", num / 100.0))

    for m in _RATIO_RE.finditer(s):
        num = _parse_num_token(m.group("num"))
        if num is not None:
            out.append(("ratio", num))

    return out


def extract_numbers(s: str) -> list[float]:
    """문자열에서 수치를 추출 (천단위 콤마/공백 제거, 퍼센트는 소수로 변환)."""
    if not s:
        return []
    s = unicodedata.normalize("NFC", s)
    out: list[float] = []
    for m in _NUM_RE.finditer(s):
        token = m.group(0)
        is_pct = bool(m.group(3))
        num_str = re.sub(r"[,\s%]", "", token)
        try:
            v = float(num_str)
        except ValueError:
            continue
        if is_pct:
            v = v / 100.0
        out.append(v)
    return out


def _values_close(a: float, b: float, *, rel_tol: float) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=1e-9)


def quantities_match(
    predicted: str,
    ground_truth: str,
    *,
    rel_tol: float = 1e-4,
    allow_implicit_unit_scale: bool = True,
) -> bool:
    """명시 단위가 있는 GT 수량이 prediction 안에서 동치로 발견되면 True.

    GT에 `43조 6,010억원(43,601,051 백만원)`처럼 같은 값을 다른 단위로 병기한
    경우가 많으므로, 모든 숫자를 강제로 맞추지 않고 명시 수량 중 하나가 문서/답변
    안에서 동치면 retrieval hit로 본다.
    """
    gt_quantities = extract_scaled_quantities(ground_truth)
    if not gt_quantities:
        return False

    pred_quantities = extract_scaled_quantities(predicted)
    pred_numbers = extract_numbers(predicted)

    for kind, gt_value in gt_quantities:
        for pred_kind, pred_value in pred_quantities:
            if pred_kind == kind and _values_close(pred_value, gt_value, rel_tol=rel_tol):
                return True

        if not allow_implicit_unit_scale:
            continue

        if kind == "money":
            for pred_value in pred_numbers:
                if any(_values_close(pred_value * factor, gt_value, rel_tol=rel_tol) for factor in _RAW_MONEY_FACTORS):
                    return True
        elif kind == "count":
            for pred_value in pred_numbers:
                if any(_values_close(pred_value * factor, gt_value, rel_tol=rel_tol) for factor in _RAW_COUNT_FACTORS):
                    return True
        elif kind == "percent":
            for pred_value in pred_numbers:
                if (
                    _values_close(pred_value, gt_value, rel_tol=rel_tol)
                    or _values_close(pred_value, gt_value * 100.0, rel_tol=rel_tol)
                    or _values_close(pred_value * 100.0, gt_value, rel_tol=rel_tol)
                ):
                    return True
        elif kind == "ratio":
            if any(_values_close(pred_value, gt_value, rel_tol=rel_tol) for pred_value in pred_numbers):
                return True

    return False


def numbers_match(
    predicted: str,
    ground_truth: str,
    *,
    rel_tol: float = 1e-6,
    allow_implicit_unit_scale: bool = True,
) -> bool:
    """ground_truth의 수치가 모두 predicted에서 발견되면 True.

    퍼센트 ↔ 소수 동치 검사를 위해 100배 변환도 함께 시도한다. tolerance는
    FP 라운딩(88.40 ↔ 88.4, 0.4595*100 ↔ 45.95)만 흡수할 수 있게 좁게 잡는다 —
    재무 수치라 22.36 vs 22.37 같은 차이는 다른 값으로 봐야 한다.
    """
    if quantities_match(
        predicted,
        ground_truth,
        allow_implicit_unit_scale=allow_implicit_unit_scale,
    ):
        return True

    nums_gt = extract_numbers(ground_truth)
    nums_pred = extract_numbers(predicted)
    if not nums_gt or not nums_pred:
        return False
    for ng in nums_gt:
        if not any(
            math.isclose(np_, ng, rel_tol=rel_tol, abs_tol=1e-9)
            or math.isclose(np_, ng * 100.0, rel_tol=rel_tol, abs_tol=1e-9)
            or math.isclose(np_ * 100.0, ng, rel_tol=rel_tol, abs_tol=1e-9)
            for np_ in nums_pred
        ):
            return False
    return True


def answer_match(predicted: str, ground_truth: str) -> bool:
    """예측 답변이 ground_truth와 의미상 일치하는가.

    판정 순서:
      1. 정규화 후 GT가 prediction의 부분 문자열이면 일치
      2. 그렇지 않으면 GT 수치가 prediction에서 모두(퍼센트/소수 변환 허용) 발견되면 일치
    """
    if not ground_truth:
        return False
    gt_norm = normalize_answer(ground_truth)
    pred_norm = normalize_answer(predicted)
    if "확인불가" in pred_norm:
        return False
    if gt_norm and gt_norm in pred_norm:
        return True
    return numbers_match(predicted, ground_truth, allow_implicit_unit_scale=False)


def _extract_pages(docs: list[Document]) -> list[int]:
    """Document 리스트에서 metadata.page를 int로 정규화하여 추출. 변환 불가능하면 skip."""
    pages: list[int] = []
    for d in docs:
        if d is None:
            continue
        meta = getattr(d, "metadata", None) or {}
        p = meta.get("page")
        if p is None:
            continue
        if isinstance(p, bool):
            # bool은 int 서브클래스라 명시적 거름
            continue
        if isinstance(p, int):
            pages.append(p)
            continue
        if isinstance(p, str):
            try:
                pages.append(int(p))
            except ValueError:
                continue
    return pages


def _doc_contains_ground_truth(doc: Document, ground_truth: str, norm_gt: str) -> bool:
    """단일 doc 텍스트에 ground_truth 가 등장하는지.

    정규화된 substring 일치(공백·구두점·꼬리어미 무시) 또는 GT 수치가
    doc 텍스트 안에 모두 등장(numbers_match) 둘 중 하나면 hit.
    """
    if doc is None:
        return False
    text = getattr(doc, "page_content", None) or ""
    if not text:
        return False
    if norm_gt and norm_gt in normalize_answer(text):
        return True
    if numbers_match(text, ground_truth):
        return True
    return False


def content_recall_at_k(
    retrieved_docs: list[Document], ground_truth: str, k: int
) -> float:
    """retrieved_docs 상위 k 중 어느 하나라도 ground_truth 를 담으면 1.0 아니면 0.0.

    page 기반 recall은 골든셋 expected_pages annotation 정확도에 좌우되지만,
    content recall은 retrieval이 *어느 페이지든* 답을 가진 청크를 잡았는지를
    직접 본다. RAG 측면에서 더 의미 있는 retrieval quality 지표.
    """
    if not ground_truth or not retrieved_docs or k <= 0:
        return 0.0
    norm_gt = normalize_answer(ground_truth)
    for d in retrieved_docs[:k]:
        if _doc_contains_ground_truth(d, ground_truth, norm_gt):
            return 1.0
    return 0.0


def content_mrr(retrieved_docs: list[Document], ground_truth: str) -> float:
    """ground_truth를 담은 첫 청크의 reciprocal rank (1-indexed). hit 없으면 0.0."""
    if not ground_truth or not retrieved_docs:
        return 0.0
    norm_gt = normalize_answer(ground_truth)
    for idx, d in enumerate(retrieved_docs):
        if _doc_contains_ground_truth(d, ground_truth, norm_gt):
            return 1.0 / (idx + 1)
    return 0.0


def content_recall_after_rerank(
    reranked_docs: list[tuple[float, Document]], ground_truth: str
) -> float:
    """rerank 통과 청크 중 ground_truth 를 담은 게 있으면 1.0."""
    if not ground_truth or not reranked_docs:
        return 0.0
    norm_gt = normalize_answer(ground_truth)
    for _, d in reranked_docs:
        if _doc_contains_ground_truth(d, ground_truth, norm_gt):
            return 1.0
    return 0.0


def recall_at_k(retrieved_docs: list[Document], expected_pages: list[int], k: int) -> float:
    """retrieved_docs 상위 k개의 page 중 expected_pages와 겹치는 비율."""
    if not expected_pages:
        return 0.0
    if not retrieved_docs or k <= 0:
        return 0.0
    top_k = retrieved_docs[:k]
    retrieved_pages = set(_extract_pages(top_k))
    expected_set = set(expected_pages)
    hit = retrieved_pages & expected_set
    return len(hit) / len(expected_set)


def mrr(retrieved_docs: list[Document], expected_pages: list[int]) -> float:
    """첫 hit의 reciprocal rank (1-indexed). hit 없으면 0.0."""
    if not expected_pages or not retrieved_docs:
        return 0.0
    expected_set = set(expected_pages)
    for idx, doc in enumerate(retrieved_docs):
        meta = getattr(doc, "metadata", None) or {}
        p = meta.get("page")
        if isinstance(p, str):
            try:
                p = int(p)
            except ValueError:
                continue
        if isinstance(p, bool) or not isinstance(p, int):
            continue
        if p in expected_set:
            return 1.0 / (idx + 1)
    return 0.0


def recall_after_rerank(
    reranked_docs: list[tuple[float, Document]], expected_pages: list[int]
) -> float:
    """rerank 통과 문서들의 page와 expected_pages 겹치는 비율 (동적 top-p 효과 측정)."""
    if not expected_pages:
        return 0.0
    if not reranked_docs:
        return 0.0
    docs = [d for _, d in reranked_docs]
    retrieved_pages = set(_extract_pages(docs))
    expected_set = set(expected_pages)
    hit = retrieved_pages & expected_set
    return len(hit) / len(expected_set)


def expected_sources_match(retrieved_doc: Document, expected_sources: list[str]) -> bool:
    """retrieved_doc.metadata.source의 파일명이 expected_sources 중 하나와 매칭되는지."""
    if retrieved_doc is None or not expected_sources:
        return False
    meta = getattr(retrieved_doc, "metadata", None) or {}
    source = meta.get("source")
    if not source:
        return False
    base = os.path.basename(source)
    if base in expected_sources:
        return True
    return any(source.endswith(es) for es in expected_sources)


def evaluate_ragas(
    qa_results: list[dict],
    llm,
    embeddings,
) -> dict:
    """faithfulness + answer_relevance만 사용한 RAGAS 평가. 평균 점수 dict 반환."""
    # RAGAS 스택은 무겁고 retrieval-only 단계에선 불필요하므로 lazy import.
    import pandas as pd
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevance

    if not qa_results:
        return {"faithfulness": 0.0, "answer_relevance": 0.0}

    ds = Dataset.from_pandas(pd.DataFrame(qa_results))
    result = evaluate(
        ds,
        metrics=[faithfulness, answer_relevance],
        llm=llm,
        embeddings=embeddings,
    )

    # RAGAS Result 객체는 버전별로 to_dict() 형태가 다르다 — per-sample list 또는 scalar.
    # 어느 쪽이든 평균 scalar로 정규화한다.
    raw = result.to_dict() if hasattr(result, "to_dict") else dict(result)

    def _to_scalar(v):
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, list) and v:
            nums = [float(x) for x in v if isinstance(x, (int, float))]
            return sum(nums) / len(nums) if nums else 0.0
        return 0.0

    return {
        "faithfulness": _to_scalar(raw.get("faithfulness", 0.0)),
        "answer_relevance": _to_scalar(raw.get("answer_relevance", 0.0)),
    }
