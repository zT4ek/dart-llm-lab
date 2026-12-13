"""
HuggingFace 모델 사전 다운로드 스크립트
다른 코드 실행 전 모델을 미리 캐시에 받아두는 용도

대상 모델:
  - Qwen/Qwen3.5-4B  (LLM)
  - Qwen/Qwen3-80B-A3B  (MoE LLM, Thinking)
  - Qwen/Qwen3-Reranker-4B  (Reranker)
  - Qwen/Qwen3-Embedding-0.6B  (Embedding)
"""

import os
from huggingface_hub import snapshot_download

# ── 설정 ──────────────────────────────────────────────────────────────────────
# HF 토큰이 필요한 경우 아래 줄의 주석을 해제하거나
# 환경변수 HF_TOKEN 을 미리 설정하세요.


HF_TOKEN = os.environ.get("HF_TOKEN", None)

# 다운로드 경로 (None 이면 기본 HF 캐시 ~/.cache/huggingface/hub 사용)
LOCAL_DIR_BASE = None  # 예: "/data/models"

MODELS = [
    {
        "repo_id": "google/gemma-3-12b-it-qat-int4-unquantized",
        "description": "gemma-3-12b-it-qat-int4-unquantized",
    },
    {
        "repo_id": "google/datagemma-rag-27b-it",
        "description": "gemma2-datagemma-rag",
    },
    {
        "repo_id": "openai/gpt-oss-20b",
        "description": "openai/gpt-oss-20b",
    },
    {
        "repo_id": "Qwen/Qwen3.5-35B-A3B-FP8",
        "description": "Qwen3.5 quentization MoE 35B-A3B",
    },
    {
        "repo_id": "google/gemma-4-31B-it",
        "description": "",
    },
    {
        "repo_id": "meta-llama/Llama-3.1-8B-Instruct",
        "description": "",
    },


]
# ─────────────────────────────────────────────────────────────────────────────


def download_model(repo_id: str, description: str) -> None:
    print(f"\n{'='*60}")
    print(f"  다운로드 시작: {description}")
    print(f"  repo_id      : {repo_id}")
    print(f"{'='*60}")

    kwargs = dict(
        repo_id=repo_id,
        repo_type="model",
        token=HF_TOKEN,
    )
    if LOCAL_DIR_BASE:
        kwargs["local_dir"] = os.path.join(LOCAL_DIR_BASE, repo_id.replace("/", "--"))

    try:
        path = snapshot_download(**kwargs)
        print(f"  ✅ 완료: {path}")
    except Exception as e:
        print(f"  ❌ 실패: {e}")
        raise


def main() -> None:
    print("HuggingFace 모델 사전 다운로드를 시작합니다.")
    print(f"저장 위치: {LOCAL_DIR_BASE or '기본 HF 캐시 (~/.cache/huggingface/hub)'}")

    failed = []
    for model in MODELS:
        try:
            download_model(**model)
        except Exception:
            failed.append(model["repo_id"])

    print(f"\n{'='*60}")
    if failed:
        print(f"⚠️  다운로드 실패 모델 ({len(failed)}개):")
        for repo in failed:
            print(f"   - {repo}")
    else:
        print(f"✅ 전체 {len(MODELS)}개 모델 다운로드 완료!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
