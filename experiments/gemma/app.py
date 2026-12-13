import torch
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration, TextStreamer

# 1. 폴더 경로
local_model_path = "./gemma-3-27b-it"


print(f"모델 로딩 중... (경로: {local_model_path})")

try:
    # 2. 토크나이저 로드
    tokenizer = AutoTokenizer.from_pretrained(local_model_path, local_files_only=True)

    # 3. 모델 로드
    # device_map="auto": GPU가 있으면 쓰고, 없으면 CPU 사용
    model = Gemma3ForConditionalGeneration.from_pretrained(
        local_model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    streamer = TextStreamer(tokenizer, skip_prompt=True)

    print("모델 로드 완료. 질문을 입력하세요.")

    # 4. 대화 루프
    model.eval()
    while True:
        user_input = input("\nUser: ")
        if user_input.lower() in ["exit", "quit"]:
            break

        # 입력 변환 및 생성
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": user_input}], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)

        # 답변 생성
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            streamer = streamer
        )


except OSError:
    print(f"오류: '{local_model_path}' 폴더를 찾을 수 없습니다.")
except Exception as e:
    print(f"오류 발생: {e}")
