import os
from huggingface_hub import snapshot_download
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

# ==========================================
# 실습 과제 모델 리스트
# ==========================================
target_models = [
    #용량 부족
    #"openai/gpt-oss-120b",
    "google/gemma-3-27b-it",
]

# 모델을 저장할 폴더
BASE_DIR = "."

def main():
    print("모델 다운로드 시작")
    print(f"저장 경로: {os.path.abspath(BASE_DIR)}\n")

    for model_id in target_models:
        print(f"--------------\nTarget: {model_id}")

        # 저장될 하위 폴더 경로 생성 (예: ./model_down/gemma-3-27b-it)
        save_path = os.path.join(BASE_DIR, model_id.split('/')[-1])

        try:
            print("다운로드 중... (시간이 걸릴 수 있습니다)")

            # 다운로드 실행
            snapshot_download(
                repo_id=model_id,
                local_dir=save_path,
                local_dir_use_symlinks=False  # 실제 파일로 다운로드
            )
            print(f"[성공] 다운로드 완료")

        except GatedRepoError:
            print(f"[권한 오류] Hugging Face 토큰이 필요하거나, 사용 동의가 필요한 모델입니다.")
        except RepositoryNotFoundError:
            print(f"[찾기 실패] Hugging Face Hub에서 해당 모델명을 찾을 수 없습니다.")
        except Exception as e:
            print(f"[오류 발생] {e}")


if __name__ == "__main__":
    main()
