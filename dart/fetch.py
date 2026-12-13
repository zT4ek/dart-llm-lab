#!/usr/bin/env python3
"""
DART 공시 데이터 수집 및 파싱 파이프라인 (품질 개선판)
-------------------------------------------------------
1. dart_target_universe.csv 에서 상장사 목록 로드
2. 사업보고서 원문 HTML 다운로드 → 섹션별 텍스트 추출
3. dart.finstate() 로 구조화 재무 수치 추출
4. 단일 .jsonl 파일로 저장 (한 줄 = 한 레코드)

출력 경로: ./dart_reports.jsonl
"""

import json
import os
import re
import time
from datetime import datetime

import warnings

import OpenDartReader
import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# ─────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────
OUTPUT_FILE = "./dart_reports.jsonl"
UNIVERSE_CSV = "./dart_target_universe.csv"

# 최신 3개년 동적 계산 (현재 연도 기준)
_CURRENT_YEAR = datetime.now().year
TARGET_YEARS = [str(_CURRENT_YEAR - i) for i in range(1, 4)]  # ex) ["2025","2024","2023"]

# 수집할 기업 이름 목록 (전체 상장사: 빈 리스트 [] )
TARGET_COMPANIES = ["삼성전자"]

# API 호출 간격 (초) — DART 서버 차단 방지
API_SLEEP = 0.7

# 섹션 키워드 매칭 실패 시 "전체" fallback에만 적용되는 제한
# 매칭된 섹션은 제한 없이 전체 수집
MAX_FALLBACK_CHARS = 100_000

# ── 섹션 키워드 (확장) ─────────────────────────
# 사업보고서 목차에서 추출할 섹션 키워드 목록
# 키워드가 헤더에 포함되면 해당 섹션 전체를 수집
SECTION_KEYWORDS = [
    # 사업 내용 (실제 헤더 변형 모두 커버)
    "사업의 개요",
    "사업의 내용",
    "주요 제품 및 서비스",
    "매출 및 수주상황",
    "영업의 현황",
    # 재무 / 위험
    "재무에 관한 사항",
    "위험관리",
    # 회사 현황
    "회사의 개요",
    "주주에 관한 사항",
    "임원의 현황",          # 소형사 형식
    "임원 및 직원",         # 대형사 형식 (임원 및 직원 등의 현황)
    "배당에 관한 사항",
    # 연구개발 / 계열
    "연구개발",             # 연구개발 활동 / 연구개발실적 모두 커버
    "계열회사",             # 계열회사 등의 현황 / 계열회사 등에 관한 사항 모두 커버
]

# 재무제표에서 추출할 계정과목 키워드
FINANCIAL_ACCOUNTS = [
    "매출액", "영업수익",           # 매출
    "영업이익", "영업손실",         # 영업이익
    "당기순이익", "당기순손실",     # 순이익
    "자산총계",                     # 총자산
    "부채총계",                     # 총부채
    "자본총계",                     # 자본
]


# ─────────────────────────────────────────────
# HTML 파싱
# ─────────────────────────────────────────────

# 노이즈 라인 패턴 (제거 대상)
_NOISE_PATTERNS = [
    re.compile(r"^[\s\-=_*#/\\|]{0,3}$"),          # 구분선·공백만
    re.compile(r"^\d+$"),                            # 숫자만 (페이지 번호)
    re.compile(r"^[①②③④⑤⑥⑦⑧⑨⑩\-\·\.\s]+$"),  # 특수문자·목록기호만
    re.compile(r"^.{1,4}$"),                         # 4자 이하 극단적 단편
]


def _is_noise(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    for pat in _NOISE_PATTERNS:
        if pat.match(stripped):
            return True
    return False


def _add_line(text: str, lines: list, seen: set):
    text = text.strip()
    if text and text not in seen and not _is_noise(text):
        seen.add(text)
        lines.append(text)


def _extract_table(table_elem) -> list[str]:
    """테이블 → '헤더: 값' 형태 라인 목록."""
    result = []
    headers: list[str] = []
    for tr in table_elem.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c]
        if not cells:
            continue
        if tr.find("th") and not headers:
            headers = cells
            result.append(" | ".join(cells))
        elif headers:
            pairs = [f"{h}: {v}" for h, v in zip(headers, cells) if v]
            if pairs:
                result.append("  " + ", ".join(pairs))
        else:
            result.append(" | ".join(cells))
    return result


def _walk(element, lines: list, seen: set):
    """DOM 재귀 탐색. DART 커스텀 태그(section-1/2/3, title)를 인식."""
    if not hasattr(element, "name") or element.name is None:
        return

    tag = element.name

    # 완전히 건너뛸 태그
    if tag in ("script", "style", "meta", "link", "noscript",
               "pgbrk", "library", "extraction", "col", "colgroup"):
        return

    # ── DART 커스텀 섹션 태그 ───────────────────────
    if tag in ("section-1", "section-2", "section-3", "section-4"):
        title_tag = element.find("title")
        if title_tag:
            title_text = title_tag.get_text(strip=True)
            if title_text and len(title_text) > 2:
                lines.append("")
                lines.append(f"[{title_text}]")
        # 자식 순회 (title은 이미 처리했으니 건너뜀)
        for child in element.children:
            if hasattr(child, "name") and child.name and child.name != "title":
                _walk(child, lines, seen)
        return

    # 독립 title 태그 (section 밖에서 나올 경우)
    if tag == "title":
        text = element.get_text(strip=True)
        if text and len(text) > 2:
            lines.append("")
            lines.append(f"[{text}]")
        return

    # ── 일반 HTML 헤딩 ──────────────────────────────
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        text = element.get_text(strip=True)
        if text and len(text) > 2:
            lines.append("")
            lines.append(f"[{text}]")
        return

    # ── 테이블 ──────────────────────────────────────
    if tag == "table":
        for line in _extract_table(element):
            _add_line(line, lines, seen)
        return

    # ── 단락·리스트 ──────────────────────────────────
    if tag in ("p", "li"):
        text = element.get_text(" ", strip=True)
        if text:
            _add_line(text, lines, seen)
        return

    # ── leaf 텍스트 노드 ─────────────────────────────
    if tag in ("div", "span", "te", "tu"):
        if not element.find(True):
            text = element.get_text(strip=True)
            if text:
                _add_line(text, lines, seen)
            return

    # 그 외: 자식 순회
    for child in element.children:
        if hasattr(child, "name") and child.name:
            _walk(child, lines, seen)


def parse_html_to_text(html: str) -> str:
    """
    DART 원문 HTML → 정제된 텍스트 변환
    - DART 커스텀 태그(section-1/2/3, title) 인식 → [섹션명] 마킹
    - 테이블은 '헤더: 값' 형태로 변환
    - 노이즈·중복 라인 제거
    """
    soup = BeautifulSoup(html, "lxml")

    lines: list[str] = []
    seen: set[str] = set()

    for child in soup.children:
        _walk(child, lines, seen)

    raw = "\n".join(lines)
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw.strip()


# ─────────────────────────────────────────────
# 섹션 추출
# ─────────────────────────────────────────────

def extract_sections(full_text: str, keywords: list[str]) -> dict[str, str]:
    """
    [섹션명] 헤더를 기준으로 텍스트를 분할하고,
    SECTION_KEYWORDS 에 매칭되는 섹션만 dict 로 반환.
    매칭 없으면 {"전체": full_text} 반환.
    """
    header_pattern = re.compile(r"^\[(.+?)\]$", re.MULTILINE)
    splits = header_pattern.split(full_text)

    if len(splits) <= 1:
        return {"전체": full_text}

    sections: dict[str, str] = {}
    i = 1
    while i < len(splits) - 1:
        header = splits[i].strip()
        content = splits[i + 1].strip()
        for kw in keywords:
            if kw in header:
                # 직접 내용이 없으면 하위 섹션 내용을 다음 키워드 헤더 전까지 합산
                if not content:
                    j = i + 2
                    parts = []
                    while j < len(splits) - 1:
                        next_header = splits[j].strip()
                        next_content = splits[j + 1].strip() if j + 1 < len(splits) else ""
                        if any(k in next_header for k in keywords):
                            break
                        if next_content:
                            parts.append(next_content)
                        j += 2
                    content = "\n\n".join(parts)
                if content:
                    if kw not in sections or len(content) > len(sections[kw]):
                        sections[kw] = content
                break
        i += 2

    if sections:
        return sections
    # 섹션 분리 실패 시 전체 텍스트로 fallback (수백MB 방지용 제한 적용)
    return {"전체": full_text[:MAX_FALLBACK_CHARS]}


def build_plain_text(corp_name: str, year: str, report_name: str,
                     sections: dict[str, str], financials: dict) -> str:
    """
    RAG 청킹에 바로 쓸 수 있는 평문 텍스트 생성.
    메타 헤더 + 재무 요약 + 섹션 본문 순으로 구성.
    """
    parts = [
        f"기업명: {corp_name}",
        f"보고서: {report_name} ({year}년)",
    ]

    if financials:
        fin_lines = ["[재무 주요 지표]"]
        for k, v in financials.items():
            fin_lines.append(f"  {k}: {v}")
        parts.append("\n".join(fin_lines))

    for section_name, content in sections.items():
        parts.append(f"[{section_name}]\n{content}")

    return "\n\n".join(parts)


# ─────────────────────────────────────────────
# 재무 데이터
# ─────────────────────────────────────────────

def extract_financials_from_text(full_text: str) -> dict:
    """
    XBRL 데이터 없을 때 파싱된 HTML 텍스트에서 재무 수치를 regex로 추출하는 fallback.
    테이블 파싱 결과('헤더: 값' 형태)와 인접 숫자 패턴을 모두 탐색.
    """
    result: dict[str, str] = {}
    # 숫자 패턴: 콤마 포함 정수 (예: 1,234,567 또는 -1,234,567)
    num_pat = re.compile(r"-?[\d,]{3,}")

    for kw in FINANCIAL_ACCOUNTS:
        if kw in result:
            continue
        # '키워드: 숫자' 또는 '키워드 숫자' 패턴 탐색
        pattern = re.compile(
            rf"{re.escape(kw)}\s*[:\|]?\s*({num_pat.pattern})", re.MULTILINE
        )
        m = pattern.search(full_text)
        if m:
            result[kw] = m.group(1)

    if result:
        result["재무제표구분"] = "TEXT"
    return result


def fetch_financials(dart: OpenDartReader, corp_code: str, year: str,
                     reprt_code: str = "11011",
                     full_text: str = "") -> dict:
    """
    1차: dart.finstate() 로 연결재무제표(CFS) → 없으면 별도(OFS) 주요 수치 추출.
    2차: XBRL 없는 기업은 파싱된 HTML 텍스트에서 regex fallback.
    reprt_code: 11011=사업보고서, 11014=3분기, 11012=반기, 11013=1분기
    반환: {"매출액": "1,234억", "영업이익": "567억", ...}
    """
    result: dict[str, str] = {}

    try:
        df = dart.finstate(corp_code, year, reprt_code=reprt_code)
        time.sleep(API_SLEEP)

        if df is None or df.empty:
            return extract_financials_from_text(full_text) if full_text else result

        # fs_div 컬럼으로 연결(CFS) 우선, 없으면 별도(OFS) 사용
        fs_div_used = "CFS" if "CFS" in df["fs_div"].values else "OFS"
        df = df[df["fs_div"] == fs_div_used]

        for _, frow in df.iterrows():
            acct = str(frow.get("account_nm", ""))
            amount = str(frow.get("thstrm_amount", ""))
            if not amount or amount == "nan":
                continue
            for kw in FINANCIAL_ACCOUNTS:
                if kw in acct and kw not in result:
                    result[kw] = amount
                    break

        if result:
            result["재무제표구분"] = fs_div_used

    except Exception:
        if full_text:
            return extract_financials_from_text(full_text)

    return result


# ─────────────────────────────────────────────
# 보고서 선택
# ─────────────────────────────────────────────

def select_best_report(report_list: pd.DataFrame, year: str):
    """
    우선순위: 사업보고서 > 3분기 분기보고서 > 반기보고서 > 1분기 분기보고서 > 최신순
    반환: (rcept_no, report_nm, reprt_code)
    """
    year_reports = report_list[report_list["report_nm"].str.contains(year, na=False)]
    if year_reports.empty:
        return None, None, None

    # [첨부정정]은 본문 문서가 없으므로 제외 (014 에러)
    # [첨부추가]는 본문 전체를 포함하므로 수집 대상에 포함
    year_reports = year_reports[~year_reports["report_nm"].str.startswith("[첨부정정]", na=False)]
    if year_reports.empty:
        return None, None, None

    candidates = [
        ("사업보고서",              "11011"),
        (r"분기보고서.*(?:09|3분기)", "11014"),
        ("반기보고서",              "11012"),
        (r"분기보고서.*(?:03|1분기)", "11013"),
    ]
    for pattern, reprt_code in candidates:
        matched = year_reports[year_reports["report_nm"].str.contains(pattern, na=False, regex=True)]
        if not matched.empty:
            r = matched.iloc[0]
            return r["rcept_no"], r["report_nm"], reprt_code

    r = year_reports.iloc[0]
    return r["rcept_no"], r["report_nm"], "11011"


# ─────────────────────────────────────────────
# 메인 파이프라인
# ─────────────────────────────────────────────

def main():
    dart = OpenDartReader(os.environ["DART_API_KEY"])

    # 이미 수집된 (corp_code, year) 쌍 로드 → 재실행 시 중복 방지
    done: set[tuple[str, str]] = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    done.add((obj["corp_code"], obj["year"]))
                except json.JSONDecodeError:
                    pass

    df = pd.read_csv(UNIVERSE_CSV, dtype={"corp_code": str, "stock_code": str})
    if TARGET_COMPANIES:
        df = df[df["corp_name"].isin(TARGET_COMPANIES)].copy()
    df.reset_index(drop=True, inplace=True)

    total = len(df)
    print(f"대상 기업: {total}개 / 연도: {TARGET_YEARS}")
    print(f"출력 파일: {os.path.abspath(OUTPUT_FILE)}")
    print("=" * 60)

    success_count = 0
    skip_count = 0
    delisted_count = 0
    error_count = 0

    with open(OUTPUT_FILE, "a", encoding="utf-8") as out_f:
        for idx, row in df.iterrows():
            corp_code = row["corp_code"]
            corp_name = row["corp_name"]
            print(f"\n[{idx + 1}/{total}] {corp_name} ({corp_code})")

            # ── 상장폐지 빠른 감지 ──────────────────────────────
            # 대상 연도 전체 범위로 조회 (최신 연도만 보면 미제출 기업을 오판할 수 있음)
            # 예) 2025 사업보고서는 2026년 3~4월 제출 → 3월 중순엔 아직 없는 기업 다수
            try:
                probe_start = f"{TARGET_YEARS[-1]}0101"          # 가장 오래된 연도 1월
                probe_end   = f"{int(TARGET_YEARS[0]) + 1}0531"  # 최신 연도 다음 해 5월
                probe = dart.list(
                    corp_code,
                    start=probe_start,
                    end=probe_end,
                    kind="A",
                )
                time.sleep(API_SLEEP)
            except Exception as probe_err:
                print(f"  └── [probe 에러] {probe_err}")
                probe = None

            if probe is None or (hasattr(probe, "empty") and probe.empty):
                print(f"  └── {TARGET_YEARS[-1]}~{TARGET_YEARS[0]} 공시 없음 → 상장폐지 추정, 전체 스킵")
                delisted_count += 1
                continue
            # ────────────────────────────────────────────────────

            for year in TARGET_YEARS:
                if (corp_code, year) in done:
                    print(f"  └── {year}: 이미 수집됨, 스킵")
                    skip_count += 1
                    continue

                try:
                    # probe 결과에서 해당 연도 보고서가 있으면 재사용, 없으면 새로 조회
                    # 2025 사업보고서는 2026년 초에 제출되므로
                    # rcept_dt가 해당 연도 또는 다음 연도 초를 포함하도록 확인
                    next_year = str(int(year) + 1)
                    year_in_probe = (
                        probe is not None
                        and hasattr(probe, "empty")
                        and not probe.empty
                        and (
                            probe["rcept_dt"].str.startswith(year).any()
                            or probe[probe["rcept_dt"].str.startswith(next_year)]["report_nm"].str.contains(year, na=False).any()
                        )
                    )
                    report_list = probe if year_in_probe else dart.list(
                        corp_code,
                        start=f"{year}0101",
                        end=f"{int(year) + 1}0531",
                        kind="A",
                    )
                    if not year_in_probe:
                        time.sleep(API_SLEEP)

                    if report_list is None or report_list.empty:
                        print(f"  └── {year}: 공시 없음 (스킵)")
                        skip_count += 1
                        continue

                    rcept_no, report_nm, reprt_code = select_best_report(report_list, year)
                    if rcept_no is None:
                        print(f"  └── {year}: 해당 연도 보고서 없음 (스킵)")
                        skip_count += 1
                        continue

                    print(f"  └── {year}: {report_nm} 다운로드 중...", end=" ", flush=True)

                    raw_html = dart.document(rcept_no)
                    time.sleep(API_SLEEP)

                    if not raw_html:
                        print("원문 비어있음 (스킵)")
                        skip_count += 1
                        continue

                    # 텍스트 파싱 및 섹션 추출
                    full_text = parse_html_to_text(raw_html)
                    sections = extract_sections(full_text, SECTION_KEYWORDS)

                    # 구조화 재무 수치 수집 (XBRL 없으면 HTML 텍스트 fallback)
                    financials = fetch_financials(dart, corp_code, year, reprt_code, full_text)

                    # RAG 청킹용 평문
                    plain_text = build_plain_text(corp_name, year, report_nm, sections, financials)

                    record = {
                        "corp_name":   corp_name,
                        "corp_code":   corp_code,
                        "stock_code":  str(row.get("stock_code", "")),
                        "report_name": report_nm,
                        "rcept_no":    rcept_no,
                        "year":        year,
                        "collected_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "sections":    sections,     # 섹션별 텍스트 dict
                        "financials":  financials,   # 구조화 재무 수치
                        "plain_text":  plain_text,   # RAG 청킹용 평문
                    }

                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_f.flush()

                    size_kb = len(json.dumps(record, ensure_ascii=False)) / 1024
                    fin_ok = "재무O" if financials else "재무X"
                    sec_cnt = len(sections)
                    print(f"완료 ({size_kb:.1f}KB | 섹션 {sec_cnt}개 | {fin_ok})")
                    success_count += 1

                except Exception as e:
                    print(f"\n  └── [에러] {year}년 수집 실패: {e}")
                    error_count += 1

            print("-" * 60)

    print("\n" + "=" * 60)
    print(f"완료 | 성공: {success_count}  스킵: {skip_count}  상장폐지 스킵: {delisted_count}  에러: {error_count}")
    print(f"저장 경로: {os.path.abspath(OUTPUT_FILE)}")


if __name__ == "__main__":
    main()
