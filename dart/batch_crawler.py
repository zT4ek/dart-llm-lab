import os
import time
import pandas as pd
import OpenDartReader

# 1. API 설정
API_KEY = os.environ["DART_API_KEY"]
dart = OpenDartReader(API_KEY)

# 2. 1단계에서 만든 마스터 리스트(CSV) 불러오기
# (corp_code 앞의 '0'이 날아가지 않도록 문자로 읽어옵니다)
print("1. 상장사 마스터 리스트 호출")
df_listed = pd.read_csv("dart_target_universe.csv", dtype={'corp_code': str})

# 테스트를 위해 3개 기업만 추출(실제 가동 시에는 test_companies = df_listed 로 변경)
target_names = ['삼성전자', '카카오', 'NAVER']
test_companies = df_listed[df_listed['corp_name'].isin(target_names)]
target_years = ['2023', '2024', '2025']

print(f"총 {len(test_companies)}개 기업을 대상으로 가동을 시작\n")
print("=" * 60)

# 3. 이중 루프: 기업 순회 -> 연도 순회
for index, row in test_companies.iterrows():
    corp_code = row['corp_code']
    corp_name = row['corp_name']

    print(f"[{index+1}/{len(test_companies)}] {corp_name} ({corp_code}) 수집 중")

    for year in target_years:
        try: # 에러가 나도 다음 연도/기업으로 넘어감
            # 1. 검색 기간 설정
            search_start = year + '0101'
            search_end = str(int(year) + 1) + '0531'

            report_list = dart.list(corp_code, start=search_start, end=search_end, kind='A', final=True)

            if report_list.empty:
                print(f"  └── {year}년: 공시된 정기보고서 없음 (스킵)")
                continue

            # =======================================================================
            # 보고서 제목에 해당 '연도(year)' 글자가 반드시 포함된 것만 1차 필터링
            # (예: 2025년을 찾을 땐 '분기보고서 (2025.09)' 처럼 2025가 제목에 있어야 함)
            # =======================================================================
            year_reports = report_list[report_list['report_nm'].str.contains(year)]

            if year_reports.empty:
                print(f"  └── {year}년: 해당 연도의 보고서가 아직 공시되지 않았습니다 (스킵)")
                continue

            # 2. 타겟 연도의 보고서들 중에서 '사업보고서'를 1순위로 찾음
            business_reports = year_reports[year_reports['report_nm'].str.contains('사업보고서')]

            if not business_reports.empty:
                # 완벽하게 일치하는 사업보고서 채택
                rcept_no = business_reports.iloc[0]['rcept_no']
                report_nm = business_reports.iloc[0]['report_nm']
            else:
                # 사업보고서가 아직 안 나왔다면 타겟 연도의 3분기/반기 보고서 중 가장 최신 것 채택
                rcept_no = year_reports.iloc[0]['rcept_no']
                report_nm = year_reports.iloc[0]['report_nm']

            print(f"  └── {year}년: {report_nm} (접수번호: {rcept_no}) 다운로드 중...")

            # 원문(XML/HTML) 텍스트 다운로드
            raw_xml_text = dart.document(rcept_no)

            if raw_xml_text:
                # =====================================================================
                # 이 부분에서 다음 과제인 "사업의 내용 추출 함수"가 호출
                # 지금은 텍스트를 무사히 가져왔는지 길이만 확인
                # =====================================================================
                print(f"      다운로드 성공 (문서 크기: {len(raw_xml_text):,}자)")
                # =====================================================================
                # [메모리 확인용 코드]
                # 변수의 타입이 정말 문자열인지 확인하고, 앞 300글자만 잘라서 출력
                """
                print(f"      데이터 타입: {type(raw_xml_text)}")
                print(f"      메모리 속 데이터 미리보기 (앞 300자):")
                print("      " + "-" * 50)

                # raw_xml_text 변수의 처음(0)부터 300번째 글자까지만 터미널에 출력
                preview_text = raw_xml_text[:300]
                print(preview_text)

                print("      " + "-" * 50 + "\n")
                """
                # =====================================================================
            else:
                print(f"      원문 데이터가 비어있습니다.")

        except Exception as e:
            # 예상치 못한 통신 에러나 파싱 에러 발생 시 로그만 남기고 생존
            print(f"  └── [에러 발생] {year}년 수집 실패: {e}")
            # 실무에서는 이 내용을 error_log.txt 파일에 기록되도록 작성

        finally:
            # DART API 서버 차단을 피하기 위한 0.5초 휴식
            time.sleep(0.5)

    print("-" * 60)

print("봇 가동 테스트 완료")
