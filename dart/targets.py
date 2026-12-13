import os
import OpenDartReader
import pandas as pd

# 1. API 키 설정
dart = OpenDartReader(os.environ["DART_API_KEY"])

print("1. DART 고유번호 마스터 데이터 다운로드")

# dart.corp_codes는 DART에 등록된 전체 기업의 고유번호 딕셔너리를 DataFrame으로 가져옴
corp_list = dart.corp_codes
print(f"DART에 등록된 전체 기업 수: {len(corp_list):,}개")

# 2. 상장사 필터링
# 비상장사는 stock_code가 없거나 빈 문자열, 종목코드가 있는 진짜 상장사만 걸러냄
# 종목코드가 빈칸이 아니고, 결측치가 아닌 데이터만 추출
listed_companies = corp_list[
    corp_list['stock_code'].notna() &
    (corp_list['stock_code'].str.strip() != '')
].copy()

# 인덱스 초기화
listed_companies.reset_index(drop=True, inplace=True)

print(f"주식시장에 상장된 타겟 기업 수: {len(listed_companies):,}개")

# 3. 마스터 리스트 CSV 파일로 저장
# 엑셀에서 열 때 한글이 깨지지 않도록 encoding='utf-8-sig'를 사용
file_name = "dart_target_universe.csv"
listed_companies.to_csv(file_name, index=False, encoding='utf-8-sig')

print(f"마스터 리스트 현재 폴더의 [{file_name}]에 저장")

# 데이터가 어떻게 생겼는지 상위 5개만 확인
print("\n--- 상장사 리스트 미리보기 ---")
print(listed_companies.head())
