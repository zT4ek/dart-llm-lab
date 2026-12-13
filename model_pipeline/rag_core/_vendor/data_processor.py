"""
Reranker top-p 선택 로직.

기존 vectordb는 reranker가 top-k(고정 5개)를 반환했지만, 이제는 질문 유형별로
score_threshold/min_keep/max_keep을 받아 동적 개수를 반환한다.
파라미터는 query_rewrite._get_dynamic_top_p()의 출력에서 흘러온다.
"""

from typing import List

import torch
from langchain_core.documents import Document


def rerank_documents(
    query: str,
    docs: List[Document],
    reranker: dict,
    *,
    score_threshold: float,
    min_keep: int,
    max_keep: int,
    return_scores: bool = False,
    batch_size: int = 4,
):
    """
    Qwen reranker로 문서를 점수화한 뒤 top-p(score 임계값) 방식으로 동적 개수만큼 반환한다.

    선택 로직
    ---------
    1. score 내림차순 정렬
    2. score >= score_threshold 인 docs를 모두 선택
    3. 선택 결과가 min_keep 미만이면 상위 min_keep개로 보강
    4. 선택 결과가 max_keep 초과면 상위 max_keep개로 절단
    5. return_scores=True 면 [(score, doc), ...]

    OOM 방지를 위해 batch_size 단위로 처리하며 동적 패딩을 사용.
    """
    if not docs:
        return []

    kind = reranker.get("kind", "qwen_yes_no")
    model = reranker["model"]
    tokenizer = reranker["tokenizer"]
    if kind == "sequence_classification":
        pairs = [[query, doc.page_content] for doc in docs]
        all_scores: list = []
        max_length = int(reranker.get("max_length", 512))
        for batch_start in range(0, len(pairs), batch_size):
            batch_pairs = pairs[batch_start : batch_start + batch_size]
            inputs = tokenizer(
                batch_pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=max_length,
            )
            for key in inputs:
                inputs[key] = inputs[key].to(model.device)

            with torch.no_grad():
                logits = model(**inputs, return_dict=True).logits.view(-1).float()
                all_scores.extend(torch.sigmoid(logits).tolist())

            del inputs, logits
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        ranked = sorted(zip(all_scores, docs), key=lambda x: x[0], reverse=True)
        above = [pair for pair in ranked if pair[0] >= score_threshold]
        if len(above) < min_keep:
            selected = ranked[:min_keep]
        elif len(above) > max_keep:
            selected = above[:max_keep]
        else:
            selected = above

        if return_scores:
            return [(score, doc) for score, doc in selected]
        return [doc for _, doc in selected]

    token_true_id = reranker["token_true_id"]
    token_false_id = reranker["token_false_id"]
    prefix_tokens = reranker["prefix_tokens"]
    suffix_tokens = reranker["suffix_tokens"]

    max_length = 8192
    instruction = "Given a user query, retrieve relevant passages that answer the query"

    def format_input(query, doc):
        return "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
            instruction=instruction, query=query, doc=doc
        )

    pairs = [format_input(query, doc.page_content) for doc in docs]

    all_scores: list = []
    for batch_start in range(0, len(pairs), batch_size):
        batch_pairs = pairs[batch_start : batch_start + batch_size]

        inputs = tokenizer(
            batch_pairs,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=max_length - len(prefix_tokens) - len(suffix_tokens),
        )
        for i, ele in enumerate(inputs["input_ids"]):
            inputs["input_ids"][i] = prefix_tokens + ele + suffix_tokens

        inputs = tokenizer.pad(
            inputs,
            padding="longest",
            return_tensors="pt",
        )
        for key in inputs:
            inputs[key] = inputs[key].to(model.device)

        with torch.no_grad():
            batch_scores = model(**inputs).logits[:, -1, :]
            true_vector = batch_scores[:, token_true_id]
            false_vector = batch_scores[:, token_false_id]
            batch_scores = torch.stack([false_vector, true_vector], dim=1)
            batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
            all_scores.extend(batch_scores[:, 1].exp().tolist())

        del inputs, batch_scores, true_vector, false_vector
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ranked = sorted(zip(all_scores, docs), key=lambda x: x[0], reverse=True)

    above = [pair for pair in ranked if pair[0] >= score_threshold]
    if len(above) < min_keep:
        selected = ranked[:min_keep]
    elif len(above) > max_keep:
        selected = above[:max_keep]
    else:
        selected = above

    if return_scores:
        return [(score, doc) for score, doc in selected]
    return [doc for _, doc in selected]
