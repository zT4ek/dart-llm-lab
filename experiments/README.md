# 로컬 언어 모델 실습

[LLM과 RAG 개요](notes/LLM.md)와 [학습 기록](notes/Study.md)은 초기 설계 배경을 정리한 문서입니다. [Qwen 앱](../qwen/app.py)은 단독 질의응답을, Gemma 실습은 로컬 가중치로 터미널에서 대화하는 과정을 다룹니다.

Gemma 실습은 별도 Python 환경에서 실행합니다. 모델 접근 승인을 받은 Hugging Face 계정으로 로그인하고 충분한 디스크와 메모리를 확보하세요. 27B 모델의 BF16 가중치만 약 54GB입니다.

```bash
cd experiments/gemma
pip install -r requirements.txt
python model.py
python app.py
```

실습 모델은 Gemma 3입니다. 팀 평가의 Gemma 4와 버전이 다릅니다. 가중치는 저장소에서 제외했습니다.
