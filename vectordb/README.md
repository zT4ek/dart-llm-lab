# 검색 엔진과 벤치마크

이 디렉터리는 실험용 엔진과 [DB 관리 화면](pages/admin_db.py)을 포함합니다. 배포용 앱은 [model_pipeline](../model_pipeline/)에서 자체 내장한 엔진을 사용하므로 두 디렉터리의 설정이 자동 동기화되지는 않습니다.

- [PDF 추출](pdf_extractor.py) → [청킹과 FAISS](vector_store.py) → [질문 재작성](query_rewrite.py) → [검색과 생성](bench/runner.py)
- [청킹 전략 비교](bench/chunkers.py) · [검색 및 답변 지표](bench/metrics.py) · [LLM 단독 기준선](bench/ollama_llm_baseline.py)
- [실험 설계](bench/README.md) · [권장 설정](RAG_PIPELINE_HANDOFF.md) · [결과 보고서](RAG_RESULT_REPORT.md) · [참고 자료](REFERENCES.md)

## 새 데이터로 실행

Python 3.11, Java, 모델을 실행할 메모리와 디스크가 필요합니다. 아래 명령은 저장소 루트에서 시작합니다. [예시 질문](bench/example.jsonl)에 맞춰 첫 페이지에 ‘가상기업의 2025년 매출액은 10억 원’이 들어 있는 PDF를 준비해 `vectordb/pdf/가상기업_사업보고서.pdf`로 저장하세요. 실제 평가에는 PDF와 질문, 정답, 페이지를 함께 교체합니다.

```bash
cd vectordb
pip install -r requirements.txt
python bench/run_pipeline.py --help
python bench/run_pipeline.py --llm Qwen/Qwen3-8B \
  --dataset-path bench/example.jsonl --pdf-folder ./pdf \
  --output-dir bench/results_demo --strategies recursive \
  --reranker Qwen/Qwen3-Reranker-4B --retrieval-mode hybrid_hierarchical \
  --use-dataset-company --use-dataset-qtype
```

이 예시는 회사명과 질문 유형을 정답 데이터에서 제공합니다. 서비스에서는 질문에서 추출하므로 결과가 달라질 수 있습니다. 다른 PDF로 바꾸면 기존 실험 캐시를 재사용하지 않도록 별도 작업 폴더를 사용하세요. 초기 evaluator.py 및 chunk_evaluator.py의 외부 평가 기능에는 datasets와 ragas가 추가로 필요합니다.

실험 문서의 파일명은 당시 환경 기준입니다. 200문항 원문과 모델 출력, PDF, 인덱스는 배포하지 않습니다. [저장된 점수 재집계](../evaluation/)는 모델 없이 실행할 수 있습니다.
