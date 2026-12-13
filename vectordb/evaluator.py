import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevance,
    context_precision,
    context_recall,
)
import config
from model_loader import load_llm_pipeline
from vector_store import build_embeddings

# 평가자 모델 로드
evaluator_llm = load_llm_pipeline(config.DEFAULT_LLM_MODEL_ID)
evaluator_embeddings = build_embeddings(config.DEFAULT_EMBEDDING_MODEL_ID)

def run_ragas_evaluation(test_dataset: pd.DataFrame):
    """
    test_dataset 구성:
    - question: 질문 리스트
    - contexts: 검색된 문서 조각 리스트 (List[List[str]])
    - answer: 모델이 생성한 답변 리스트
    - ground_truth: 실제 정답 리스트
    """

    # Pandas DataFrame을 HuggingFace Dataset으로 변환
    dataset = Dataset.from_pandas(test_dataset)

    # 메트릭 설정 및 평가 실행
    result = evaluate(
        dataset=dataset,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevance
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings
    )

    return result

# 모델 조합 테스트 예시
if __name__ == "__main__":
    # JSONL 형식의 Golden Dataset (예시 데이터) 로드
    data_samples = {
        'question': ['삼성전자의 2025년 영업이익은 얼마인가요?'],
        'contexts': [['삼성전자의 2025년 연결 기준 영업이익은 50조 원을 기록하였습니다.']],
        'answer': ['2025년 삼성전자의 영업이익은 50조 원입니다.'],
        'ground_truth': ['50조 원']
    }

    df = pd.DataFrame(data_samples)

    print("평가 시작...")
    eval_result = run_ragas_evaluation(df)

    # 결과 출력 및 저장
    print(eval_result)
    eval_result.to_pandas().to_csv("model_comparison_results.csv", index=False)
