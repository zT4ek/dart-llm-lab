"""General financial retrieval terms used by the bench BM25 retriever.

The terms here should stay company-agnostic. Dataset- or industry-specific
boosts belong in the experimental profile, not the stable default.
"""

from __future__ import annotations

Bm25Expansions = tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]

_PROFIT_LOSS_HINTS = (
    "연결 기준",
    "연결기준",
    "요약포괄손익",
    "포괄손익",
    "손익계산서",
    "손익",
)

_SEGMENT_CONTEXT_HINTS = (
    "부문",
    "사업부문",
    "내수",
    "수출",
    "비중",
    "지역별",
    "매출 중",
)

_SEGMENT_EXPANSION_HINTS = ("내수", "수출", "지역별")


GENERAL_FINANCIAL_BM25_EXPANSIONS: Bm25Expansions = (
    (("자기주식수", "자기주식", "보유한 보통주"), ("보유수량", "의결권없는 주식수", "발행주식 중 당해 기업")),
    (("유통되고 있는 보통주", "유통주식수"), ("유통주식수", "의결권을 행사할 수 있는 주식수")),
    (("사채",), ("차입금", "채무증권", "재무활동에서 생기는 부채")),
    (("재고자산",), ("총장부금액", "장부금액 합계", "유동제품", "유동상품")),
    (("유형자산",), ("취득원가", "장부금액", "기말")),
    (("이익잉여금",), ("자본", "기말", "잔액")),
    (("당기순이익", "순이익"), ("당기순손익", "포괄손익계산서")),
    (("총자산",), ("자산총계",)),
    (("총부채",), ("부채총계",)),
    (("총자본",), ("자본총계",)),
    (("현금흐름",), ("영업활동", "투자활동", "재무활동", "현금및현금성자산")),
    (("배당",), ("현금배당", "배당금", "주당", "배당성향")),
    (("연결대상 종속회사", "종속회사 총수"), ("연결대상 종속회사 현황", "기말", "상장", "비상장", "합계")),
    (("평균 판매가격", "판매가격"), ("가격변동추이", "제품 가격변동", "평균가격")),
    (("점유율",), ("시장점유율", "시장 점유율")),
    (("연구과제",), ("연구개발실적", "연구개발 활동", "완료")),
    (("설립일", "설립일자"), ("설립", "회사의 개요")),
    (("상장일", "상장일자", "주식 상장"), ("유가증권시장 상장", "코스닥시장 상장", "회사의 개요")),
    (("영문 명칭", "영문명"), ("영문", "회사명", "CO LTD")),
    (("신용등급",), ("평가등급", "한국기업평가", "NICE신용평가", "회사채")),
)


EXPERIMENTAL_BM25_EXPANSIONS: Bm25Expansions = (
    (("대형상용",), ("대형 상용", "상용", "판매가격")),
    (("점유율",), ("미국", "자동차 시장")),
    (("글로벌 판매 목표", "판매 목표"), ("2030", "판매대수", "중장기", "전략")),
    (("미국 조지아", "전기차 전용 공장"), ("HMGMA", "Metaplant", "Motor Group Metaplant America")),
    (("종속기업 재무정보", "종속기업 재무정보 기준"), ("종속기업", "재무정보", "당기말", "자산", "부채", "요약재무정보")),
    (("총 매출액", "연결 기준 총 매출액"), ("요약연결재무정보", "연결 손익계산서", "매출액", "영업실적")),
    (("가동률", "생산설비 가동률"), ("생산실적 및 가동률", "원재료 및 생산설비", "사업장", "가동가능시간", "실제가동시간")),
    (("내수", "국내 매출"), ("매출 및 수주상황", "매출현황", "내수", "수출")),
    (("미주 지역 수출", "미주"), ("매출 및 수주상황", "지역별", "수출", "미주", "해외")),
    (("단일 외부고객", "외부고객"), ("주요 고객", "고객과의 계약", "매출액", "영업부문", "10%")),
    (("대표이사",), ("이사회", "사내이사", "대표이사 및 업무분장")),
    (("특허", "등록한 특허"), ("지식재산권", "특허권", "국내외 특허", "미국")),
    (("신용등급",), ("S&P", "Moody", "Fitch")),
)


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def _conditional_financial_terms(query: str) -> tuple[str, ...]:
    additions: list[str] = []
    has_segment_context = _has_any(query, _SEGMENT_CONTEXT_HINTS)
    has_segment_expansion_hint = _has_any(query, _SEGMENT_EXPANSION_HINTS)
    has_profit_loss_hint = _has_any(query, _PROFIT_LOSS_HINTS)

    if "매출액" in query or "영업수익" in query:
        if has_segment_expansion_hint:
            additions.extend(("매출 및 수주상황", "내수", "수출", "지역별"))
        elif has_segment_context:
            pass
        elif has_profit_loss_hint:
            additions.extend(("수익", "손익계산서", "매출 및 수주상황"))

    if "영업이익" in query:
        if has_segment_context:
            additions.extend(("영업손익", "영업부문", "부문별"))
        else:
            additions.extend(("영업손익", "영업손실", "손익계산서"))

    return tuple(additions)


def bm25_expansion_terms(
    query: str,
    bm25_expansions: Bm25Expansions | None = None,
) -> tuple[str, ...]:
    """Return BM25 query expansion terms for a financial QA query.

    Most expansions are static and conservative. Broad statement terms such as
    sales and operating profit are query-context aware because they can point to
    either financial statements or segment sales tables.
    """
    additions: list[str] = []
    for triggers, expansions in bm25_expansions or GENERAL_FINANCIAL_BM25_EXPANSIONS:
        if any(trigger in query for trigger in triggers):
            additions.extend(expansions)
    additions.extend(_conditional_financial_terms(query))
    return tuple(dict.fromkeys(additions))
