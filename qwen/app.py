import os
import time

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


MODEL_NAME = os.environ.get("QWEN_MODEL", "Qwen/Qwen1.5-1.8B-Chat")


@st.cache_resource
def load_model(name: str):
    tokenizer = AutoTokenizer.from_pretrained(name)

    # 애플 실리콘 MPS 디바이스 우선 사용
    if torch.backends.mps.is_available():
        model = AutoModelForCausalLM.from_pretrained(name)
        model = model.to("mps")
        generator = pipeline("text-generation", model=model, tokenizer=tokenizer, device="mps")
    else:
        # 기존 CUDA 또는 CPU 사용
        model = AutoModelForCausalLM.from_pretrained(name, device_map="auto")
        generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

    return generator


st.set_page_config(page_title="Qwen Q&A")
st.title("Qwen 로컬 질의응답")
st.caption(MODEL_NAME)
if torch.cuda.is_available():
    st.caption("GPU · " + ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())))
else:
    st.caption("Apple Silicon · MPS" if torch.backends.mps.is_available() else "CPU")

with st.form("question"):
    prompt = st.text_area("질문")
    submitted = st.form_submit_button("답변 생성")

if submitted and prompt.strip():
    with st.spinner("모델 준비 중 · 처음 실행하면 가중치를 다운로드합니다."):
        generator = load_model(MODEL_NAME)
    with st.spinner("답변 생성 중"):
        start = time.perf_counter()
        messages = [{"role": "user", "content": prompt.strip()}]
        result = generator(messages, max_new_tokens=512, do_sample=True, return_full_text=False)
        elapsed = time.perf_counter() - start
    st.write(result[0]["generated_text"].strip())
    st.caption(f"생성 시간 {elapsed:.2f}초")
