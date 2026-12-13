from pathlib import Path

import torch

# 기본 모델 설정
DEFAULT_LLM_MODEL_ID = "Qwen/Qwen3-8B"
DEFAULT_EMBEDDING_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_RERANKER_MODEL_ID = "Qwen/Qwen3-Reranker-4B"

# 하드웨어 설정
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 생성 파라미터
GEN_CONFIG = {
    "max_new_tokens": 32768,
    "temperature": 0.1,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
}

# FAISS 벡터 DB 저장 경로. 절대경로로 고정해 import 시점의 cwd 의존을 제거한다.
# 디렉토리 생성은 실제 인덱스를 빌드/저장하는 시점에 수행한다.
FAISS_INDEX_PATH = str((Path(__file__).resolve().parent / "faiss_db_store"))

# 검색 파라미터
MMR_LAMBDA = 0.7

# 질문 유형별 retrieval + reranker top-p 동적 파라미터.
# query_rewrite._get_dynamic_top_p()가 참조하는 단일 진리 원천(SoT).
RERANK_BY_TYPE = {
    "numeric":     {"k": 5, "fetch_k": 15, "score_threshold": 0.7, "min_keep": 2, "max_keep": 6},
    "compare":     {"k": 7, "fetch_k": 20, "score_threshold": 0.4, "min_keep": 4, "max_keep": 10},
    "descriptive": {"k": 5, "fetch_k": 15, "score_threshold": 0.5, "min_keep": 3, "max_keep": 8},
    "string":      {"k": 5, "fetch_k": 15, "score_threshold": 0.5, "min_keep": 3, "max_keep": 8},
}

# Ingest 시 사용할 opendataloader-pdf 중간 출력 경로
PDF_OUTPUT_DIR = str((Path(__file__).resolve().parent / "pdf_output"))
