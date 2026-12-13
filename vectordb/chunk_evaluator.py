import json
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevance, context_precision, context_recall
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from model_loader import load_llm_pipeline, load_embedding_model
from data_processor import create_vector_db

# 평가자 모델 로드
llm = load_llm_pipeline(config.DEFAULT_LLM_MODEL_ID)
embeddings = load_embedding_model(config.DEFAULT_EMBEDDING_MODEL_ID)

# 청킹 방식
def get_chunks(strategy_name, raw_data):
    docs = []

    if strategy_name == "Fixed-size":
        # Fixed-size Chunking
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=[""])
        for item in raw_data:
            full_text = " ".join(item['sections'].values())
            docs.extend(splitter.create_documents([full_text], metadatas=[{"corp": item['corp_name']}]))

    elif strategy_name == "Recursive":
        # Recursive Character Splitting
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        for item in raw_data:
            full_text = " ".join(item['sections'].values())
            docs.extend(splitter.create_documents([full_text], metadatas=[{"corp": item['corp_name']}]))

    elif strategy_name == "Section-based":
        # Section-based Chunking
        for item in raw_data:
            for title, content in item['sections'].items():
                docs.append(Document(page_content=f"[{title}]\n{content}", metadata={"corp": item['corp_name'], "section": title}))

    elif strategy_name == "Markdown-aware":
        # Markdown-aware Chunking
        splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=100, separators=["\n\n", "\n|", "\n", " "])
        for item in raw_data:
            for title, content in item['sections'].items():
                docs.extend(splitter.create_documents([content], metadatas=[{"corp": item['corp_name'], "section": title}]))

    return docs

def run_evaluation(jsonl_path, golden_dataset_path):
    # 데이터 로드
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        raw_data = [json.loads(line) for line in f]

    golden_df = pd.read_csv(golden_dataset_path)
    strategies = ["Fixed-size", "Recursive", "Section-based", "Markdown-aware"]
    final_results = []

    for strategy in strategies:
        print(f"--- Strategy: {strategy} 테스트 시작 ---")

        # 청킹 및 벡터 DB 구축
        chunks = get_chunks(strategy, raw_data)
        vector_db = create_vector_db(chunks, embeddings)
        retriever = vector_db.as_retriever(search_kwargs={"k": 5})

        # 추론 결과 수집
        results = []
        for _, row in golden_df.iterrows():
            query = row['question']
            retrieved_docs = retriever.get_relevant_documents(query)
            context = [doc.page_content for doc in retrieved_docs]

            # 모델 답변 생성
            answer = llm.invoke(query)

            results.append({
                "question": query,
                "contexts": context,
                "answer": answer,
                "ground_truth": row['ground_truth']
            })

        # RAGAS 평가
        eval_ds = Dataset.from_pandas(pd.DataFrame(results))
        score = evaluate(eval_ds, metrics=[context_precision, context_recall, faithfulness, answer_relevance], llm=llm, embeddings=embeddings)

        score_dict = score.to_dict()
        score_dict['strategy'] = strategy
        final_results.append(score_dict)

    # 결과 저장
    pd.DataFrame(final_results).to_csv("chunking_performance_report.csv", index=False)
    print("테스트 완료. 결과가 chunking_performance_report.csv에 저장되었습니다.")

if __name__ == "__main__":
    run_evaluation("dataset.jsonl", "golden_dataset.csv")
