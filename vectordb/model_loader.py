import streamlit as st
import torch
from config import DEVICE, GEN_CONFIG
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, pipeline


@st.cache_resource
def load_llm_pipeline(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype="auto",
        device_map=DEVICE,
        # trust_remote_code=True
    )

    # pipeline() 인자로 generation_config를 넘기면 내부에서 중복 충돌 발생
    # 모델 객체에 직접 설정하면 pipeline이 단일 소스로 참조
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    model.generation_config = GenerationConfig(
        max_new_tokens=GEN_CONFIG["max_new_tokens"],
        max_length=GEN_CONFIG["max_new_tokens"] + 2048,
        temperature=GEN_CONFIG["temperature"],
        top_p=GEN_CONFIG["top_p"],
        repetition_penalty=GEN_CONFIG["repetition_penalty"],
        do_sample=True,
        eos_token_id=[tokenizer.eos_token_id, im_end_id],
        pad_token_id=tokenizer.eos_token_id,
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
    )

    return HuggingFacePipeline(pipeline=pipe)


@st.cache_resource
def load_reranker_model(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        device_map=DEVICE,
        trust_remote_code=True,
    ).eval()

    token_true_id = tokenizer.convert_tokens_to_ids("yes")
    token_false_id = tokenizer.convert_tokens_to_ids("no")

    prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "token_true_id": token_true_id,
        "token_false_id": token_false_id,
        "prefix_tokens": prefix_tokens,
        "suffix_tokens": suffix_tokens,
    }
