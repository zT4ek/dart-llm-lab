"""로컬 Qwen judge 기반 RAGAS형 평가 — Faithfulness + Answer Relevance.

빠른 동등 경로:
  - 답변: 헤드라인 Qwen3.5-27B 결과 CSV를 그대로 재사용(20h 재생성 회피).
  - 컨텍스트: 동일 최종조건(recursive + Qwen3-Embedding-0.6B FAISS + hybrid_hierarchical
    stable + Qwen3-Reranker-4B)을 LLM 없이 retrieve_only + rerank_documents로 결정적 재현.
    (※ 헤드라인의 query_rewrite(27B) 단계와 retriever-head 보존은 생략 — 보고서 caveat 참조)
  - judge: Qwen3-8B(로컬), enable_thinking=False, greedy.

증분 저장 + resume 지원(중단돼도 같은 명령 재실행 시 이어감).
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

_DEBUG = os.environ.get("RAGAS_DEBUG") == "1"

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import config  # noqa: E402
from vector_store import build_embeddings  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402
from data_processor import rerank_documents  # noqa: E402
from bench.runner import HeadlessRagRunner, _load_reranker_uncached  # noqa: E402

_BENCH = Path(__file__).resolve().parent
DATASET = _BENCH / "dataset_qtyped.jsonl"
ANSWERS_CSV = _BENCH / "results" / "stage_a__Qwen_Qwen3.5-27B__qwen3_reranker.csv"
CTX_CACHE = _BENCH / "results" / "ragas_contexts.json"
OUT_CSV = _BENCH / "results" / "ragas_local_qwen3_8b.csv"
JUDGE_ID = "Qwen/Qwen3-8B"
EMB_ID = config.DEFAULT_EMBEDDING_MODEL_ID
RR_ID = config.DEFAULT_RERANKER_MODEL_ID
N_GEN_Q = 3  # answer relevance: 답변에서 역생성할 질문 수


# ──────────────────────────────────────────────────────────────────────────
# 데이터 로드
# ──────────────────────────────────────────────────────────────────────────
def read_dataset() -> list[dict]:
    out = []
    with open(DATASET, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def read_answers() -> dict[str, str]:
    ans = {}
    with open(ANSWERS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ans[str(r["qid"])] = (r.get("answer") or "").strip()
    return ans


# ──────────────────────────────────────────────────────────────────────────
# Phase 1 — 컨텍스트 재현 (LLM 없이 결정적)
# ──────────────────────────────────────────────────────────────────────────
def reproduce_contexts(dataset: list[dict], embeddings, reranker) -> dict[str, list[str]]:
    if CTX_CACHE.exists():
        print(f"[ctx] 캐시 로드: {CTX_CACHE}")
        return json.loads(CTX_CACHE.read_text(encoding="utf-8"))

    key = "4566f3cf2870"  # sha1(recursive|800|100|Qwen/Qwen3-Embedding-0.6B)[:12]
    persist = _BENCH / "faiss_cache" / key
    print(f"[ctx] FAISS 로드: {persist}")
    vector_db = FAISS.load_local(
        folder_path=str(persist), embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )
    runner = HeadlessRagRunner(
        llm=None, reranker=reranker, vector_db=vector_db, parent_map=None,
        retrieval_mode="hybrid_hierarchical", retriever_profile="stable",
    )

    contexts: dict[str, list[str]] = {}
    for i, entry in enumerate(dataset, 1):
        qid = str(entry.get("qid"))
        q = entry["question"]
        qtype = entry.get("qtype")
        company = entry.get("company")
        params = config.RERANK_BY_TYPE.get(qtype, config.RERANK_BY_TYPE["descriptive"])
        merged = runner.retrieve_only(
            q, k=params["k"], fetch_k=params["fetch_k"],
            company_filter=company, question_type=qtype,
        )
        ranked = rerank_documents(
            q, merged, reranker,
            score_threshold=params["score_threshold"],
            min_keep=params["min_keep"], max_keep=params["max_keep"],
            return_scores=True,
        )
        contexts[qid] = [(doc.page_content or "")[:1200] for _, doc in ranked]
        if i % 20 == 0:
            print(f"[ctx] {i}/{len(dataset)}")
    CTX_CACHE.write_text(json.dumps(contexts, ensure_ascii=False), encoding="utf-8")
    print(f"[ctx] 저장: {CTX_CACHE} ({len(contexts)} q)")
    return contexts


# ──────────────────────────────────────────────────────────────────────────
# Phase 2 — Qwen3-8B judge
# ──────────────────────────────────────────────────────────────────────────
class Judge:
    def __init__(self, model_id: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"[judge] 로드: {model_id}")
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype="auto", device_map=config.DEVICE, trust_remote_code=True,
        ).eval()

    @torch.no_grad()
    def gen(self, user_prompt: str, max_new_tokens: int = 700) -> str:
        msgs = [{"role": "user", "content": user_prompt}]
        try:
            text = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        except TypeError:
            text = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
            )
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
        )
        gen = out[0][inputs["input_ids"].shape[1]:]
        txt = self.tok.decode(gen, skip_special_tokens=True)
        # enable_thinking=False가 무시될 경우 대비해 <think> 제거
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL)
        return txt.strip()


def _extract_json(text: str, prefer: str = "array"):
    """응답에서 JSON 배열/객체를 파싱. prefer로 우선 컨테이너 지정. 실패 시 None.

    주의: 객체가 배열을 품은 경우({"questions":[...]}) "[" 를 먼저 찾으면 내부
    배열만 떼어내므로, prefer="object"면 중괄호를 먼저 시도한다.
    """
    order = [("{", "}"), ("[", "]")] if prefer == "object" else [("[", "]"), ("{", "}")]
    for opener, closer in order:
        s = text.find(opener)
        e = text.rfind(closer)
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(text[s:e + 1])
            except Exception:
                continue
    return None


def faithfulness(judge: Judge, answer: str, contexts: list[str]) -> tuple[float, int, int]:
    """(score, n_supported, n_total). 주장이 0개면 (nan,0,0)."""
    ctx = "\n\n".join(f"[문서{i}] {c}" for i, c in enumerate(contexts, 1)) or "(컨텍스트 없음)"
    # 1) 주장 추출
    p1 = (
        "다음 [답변]을 검증 가능한 개별 사실 단위(claim)로 분해하라. "
        "각 claim은 독립적으로 참/거짓 판단이 가능한 한 문장이어야 한다.\n"
        f"[답변]\n{answer}\n\n"
        '출력은 JSON 배열(문자열 리스트)만. 예: ["주장1","주장2"]'
    )
    claims = _extract_json(judge.gen(p1, max_new_tokens=500))
    if not isinstance(claims, list):
        claims = [c.strip() for c in answer.split("\n") if c.strip()]
    claims = [str(c).strip() for c in claims if str(c).strip()][:12]
    if not claims:
        return float("nan"), 0, 0
    # 2) 컨텍스트 근거 검증 — claim별 개별 판정(정렬 오류 회피)
    sup = 0
    verdicts = []
    for claim in claims:
        vp = (
            "아래 [컨텍스트]만을 근거로 [주장]의 진위를 판단하라. "
            "컨텍스트에서 직접 확인되거나 논리적으로 도출되면 1, "
            "근거가 없거나 모순되면 0. 숫자 하나(0 또는 1)만 출력하라.\n"
            f"[컨텍스트]\n{ctx}\n\n[주장] {claim}"
        )
        out = judge.gen(vp, max_new_tokens=8)
        m = re.search(r"[01]", out)
        v = 1 if (m and m.group() == "1") else 0
        verdicts.append(v)
        sup += v
    if _DEBUG:
        print(f"\n[DEBUG F claims]={claims}\n[DEBUG F verdicts]={verdicts}\n---")
    return sup / len(claims), sup, len(claims)


def answer_relevance(judge: Judge, embeddings, question: str, answer: str) -> tuple[float, int]:
    """(score, noncommittal). noncommittal=1이면 score=0."""
    p = (
        "아래 [답변]을 보고, 이 답변이 정확히 대답하는 질문을 한국어로 "
        f"{N_GEN_Q}개 생성하라. 또한 답변이 회피적이거나 정보가 불충분한지"
        "(noncommittal) 판단하라. '확인 불가', '알 수 없음' 류는 noncommittal=1.\n"
        f"[답변]\n{answer}\n\n"
        '출력은 JSON 객체만. 예: {"questions":["q1","q2","q3"],"noncommittal":0}'
    )
    raw = judge.gen(p, max_new_tokens=400)
    if _DEBUG:
        print(f"\n[DEBUG AR raw]\n{raw}\n---")
    obj = _extract_json(raw, prefer="object")
    if not isinstance(obj, dict):
        return float("nan"), 0
    noncommittal = 1 if str(obj.get("noncommittal", 0)).strip() in ("1", "true", "True") else 0
    if noncommittal:
        return 0.0, 1
    gen_qs = [str(x).strip() for x in (obj.get("questions") or []) if str(x).strip()]
    if not gen_qs:
        return float("nan"), 0
    qv = np.array(embeddings.embed_query(question), dtype=np.float32)
    sims = []
    for gq in gen_qs[:N_GEN_Q]:
        gv = np.array(embeddings.embed_query(gq), dtype=np.float32)
        denom = (np.linalg.norm(qv) * np.linalg.norm(gv)) or 1.0
        sims.append(float(np.dot(qv, gv) / denom))
    return float(np.mean(sims)), 0


# ──────────────────────────────────────────────────────────────────────────
def load_done() -> set[str]:
    done = set()
    if OUT_CSV.exists():
        with open(OUT_CSV, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add(str(r["qid"]))
    return done


FIELDS = ["qid", "qtype", "company", "faithfulness", "n_supported", "n_claims",
          "answer_relevance", "noncommittal"]


def append_row(row: dict):
    new = not OUT_CSV.exists()
    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main(limit: int | None = None):
    global CTX_CACHE, OUT_CSV
    dataset = read_dataset()
    answers = read_answers()
    if limit:
        dataset = dataset[:limit]
        CTX_CACHE = CTX_CACHE.with_suffix(".smoke.json")
        OUT_CSV = OUT_CSV.with_name("ragas_local_qwen3_8b.smoke.csv")
        print(f"[SMOKE] limit={limit} → {OUT_CSV.name}")
    print(f"[데이터] {len(dataset)} Q, 답변 {len(answers)}개")

    embeddings = build_embeddings(EMB_ID)
    reranker = _load_reranker_uncached(RR_ID)
    contexts = reproduce_contexts(dataset, embeddings, reranker)

    # reranker는 이후 불필요 — 메모리 회수
    del reranker
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    judge = Judge(JUDGE_ID)
    done = load_done()
    print(f"[resume] 완료 {len(done)}개 skip")

    for i, entry in enumerate(dataset, 1):
        qid = str(entry.get("qid"))
        if qid in done:
            continue
        ans = answers.get(qid, "")
        ctx = contexts.get(qid, [])
        if not ans:
            append_row({"qid": qid, "qtype": entry.get("qtype"), "company": entry.get("company"),
                        "faithfulness": "", "n_supported": 0, "n_claims": 0,
                        "answer_relevance": "", "noncommittal": ""})
            continue
        try:
            f_score, sup, tot = faithfulness(judge, ans, ctx)
            ar_score, nc = answer_relevance(judge, embeddings, entry["question"], ans)
        except Exception as exc:  # noqa: BLE001
            print(f"[오류] {qid}: {exc}")
            continue
        append_row({
            "qid": qid, "qtype": entry.get("qtype"), "company": entry.get("company"),
            "faithfulness": "" if f_score != f_score else round(f_score, 4),
            "n_supported": sup, "n_claims": tot,
            "answer_relevance": "" if ar_score != ar_score else round(ar_score, 4),
            "noncommittal": nc,
        })
        if i % 10 == 0:
            print(f"[judge] {i}/{len(dataset)} (qid={qid} F={f_score:.2f} AR={ar_score:.2f})")

    print(f"\n[완료] {OUT_CSV}")
    aggregate()


def aggregate():
    rows = list(csv.DictReader(open(OUT_CSV, encoding="utf-8")))
    def fmean(key, sel=lambda r: True):
        v = [float(r[key]) for r in rows if r.get(key) not in ("", None) and sel(r)]
        return (sum(v) / len(v), len(v)) if v else (float("nan"), 0)
    print("\n========== RAGAS (local Qwen3-8B judge) ==========")
    m, n = fmean("faithfulness");      print(f"Faithfulness     : {m:.3f} (n={n})")
    m, n = fmean("answer_relevance");  print(f"Answer Relevance : {m:.3f} (n={n})")
    for t in ("numeric", "descriptive", "compare"):
        mf, nf = fmean("faithfulness", lambda r, t=t: r["qtype"] == t)
        ma, na = fmean("answer_relevance", lambda r, t=t: r["qtype"] == t)
        print(f"  [{t:11}] F={mf:.3f}(n={nf})  AR={ma:.3f}(n={na})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--aggregate":
        aggregate()
    elif len(sys.argv) > 2 and sys.argv[1] == "--limit":
        main(limit=int(sys.argv[2]))
    else:
        main()
