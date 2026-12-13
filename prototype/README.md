# 초기 PDF 처리 파이프라인

팀의 초기 구현을 보존한 디렉터리입니다. [문서 추출](dart_pdf_extractor.py), [청킹과 FAISS 저장](dart_vector_store.py), [로컬 질의응답](dart_rag_pipeline.py)을 분리했습니다. 새 서비스는 [model_pipeline](../model_pipeline/)에서 실행하세요.

아래 검사는 합성 문서로 함수 시그니처와 청킹 결과를 확인합니다. 모델 다운로드가 필요하지 않습니다.

```bash
cd prototype
pip install -r requirements.txt
python -m tests.test_signatures
python -m tests.test_chunking_invariance
```

기존 GGUF 모델 경로를 사용할 경우 별도로 llama-cpp-python이 필요합니다.
