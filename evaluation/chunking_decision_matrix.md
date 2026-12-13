# 청킹 전략 선정 근거 — 의사결정 매트릭스

> 후보 청킹 전략을 200문항 골든셋으로 비교해 `recursive`를 채택한 근거.
> 구성: **A.검색 품질 → B.최종 답변 → C.견고성** 3블록. 동률 시 tiebreak는 C로 결정.

## 표 1 — 주 매트릭스 (Qwen3-8B 단일 실행, 검색·답변 정합)

> 한 run에서 검색·답변을 동시 측정. 전략 간 직접 비교용. (출처: `stage_a__Qwen_Qwen3-8B.csv`, n=200/전략)

| 전략 | CR@k | content_MRR | CR_rerank | answer_match | numeric_AM | 외부 의존성 | 절단 리스크 |
|---|:--:|:--:|:--:|:--:|:--:|---|---|
| **recursive** ✅ | 0.570 | 0.468 | **0.580** | 47.0% | 47.4% | **없음** | 낮음(표 보존) |
| markdown | 0.555 | 0.459 | 0.565 | 47.5% | 48.9% | serializer fallback | 낮음 |
| fixed | 0.570 | 0.468 | 0.580 | 46.0% | 45.9% | 없음 | **높음(글자수 절단)** |
| section | 0.530 | 0.443 | 0.555 | 44.0% | 44.4% | heading/section 메타 | 중간 |
| current | 0.520 | 0.434 | 0.540 | 45.0% | 45.9% | legacy 운영 | 중간 |

## 표 2 — 보조: 7전략 검색 ablation (강한 retriever, 검색 전용)

> recursive 파생 변형 포함. 더 강한 retriever 프로파일이라 절대값이 표1과 다름 → **수치 직접 비교 금지**, 순위·상한만 참고. (출처: `chunker_rerank_summary.csv`)

| 전략 | CR@k | content_MRR | CR_rerank |
|---|:--:|:--:|:--:|
| fixed | 0.730 | 0.604 | **0.740** |
| markdown | 0.730 | 0.606 | **0.740** |
| **recursive** ✅ | 0.730 | 0.604 | **0.740** |
| recursive_context | 0.730 | 0.619 | 0.735 |
| recursive_table_context | 0.730 | 0.609 | 0.730 |
| section | 0.720 | 0.603 | 0.725 |
| current | 0.715 | 0.606 | 0.700 |

## 결론 (수치 → 판단)
1. **검색·답변 모두 recursive는 top-cluster**: CR_rerank 0.580(공동 1위), answer_match 47.0%(2위, 1위 markdown과 0.5%p 차).
2. **숫자만으론 동률** → tiebreak를 견고성에서: markdown은 serializer fallback, section은 heading 메타, fixed는 글자수 절단에 의존/취약. **recursive만 외부 메타·serializer 의존이 없고 절단 리스크도 낮음(표 통째 보존)**.
3. **파생 변형은 이득 없음**(표2): recursive_context/_table_context가 plain recursive(0.740)를 못 넘김 → 복잡도만 증가.
4. 따라서 **"동률 성능 중 가장 의존성이 적고 견고한" recursive를 디폴트로 채택**.

## 재현용 데이터
- 표1: `chunking_decision_matrix__qwen3_8b.csv`
- 표2: `chunking_retrieval_ablation__7strategies.csv`
