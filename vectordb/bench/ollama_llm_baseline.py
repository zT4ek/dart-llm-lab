"""Ollama로 LLM 자체 QA 성능(no-context baseline)을 측정한다.

RAG 검색 결과나 ground-truth 문맥을 주입하지 않고 dataset.jsonl의 질문만
모델에 전달한다. 따라서 결과는 "모델 기본 지식/추론만으로 맞힌 비율"이다.

사용 예:
    ollama serve
    ollama pull qwen3.5:27b

    python bench/ollama_llm_baseline.py \
        --model qwen3.5:27b \
        --dataset-path bench/dataset.jsonl \
        --output-csv bench/results/ollama_baseline__qwen3.5_27b.csv
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from bench.metrics import answer_match  # noqa: E402


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_PREFIX_RE = re.compile(r"^\s*(?:정답|답변|answer)\s*[:：]\s*", re.IGNORECASE)


def _read_dataset(dataset_path: str) -> list[dict[str, Any]]:
    path = Path(dataset_path)
    if not path.is_absolute():
        path = _PROJECT_ROOT / dataset_path

    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _post_json(url: str, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body)


def _check_ollama(base_url: str, *, timeout: float) -> None:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=timeout) as resp:
            resp.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Ollama 서버에 연결할 수 없습니다: {base_url}\n"
            "먼저 별도 터미널에서 `ollama serve`를 실행하세요."
        ) from exc


def _clean_answer(text: str) -> str:
    text = _THINK_RE.sub("", text or "")
    text = text.strip()
    text = _ANSWER_PREFIX_RE.sub("", text)
    return text.strip()


def _ask_ollama(
    *,
    base_url: str,
    model: str,
    question: str,
    temperature: float,
    num_predict: int,
    timeout: float,
) -> tuple[str, float]:
    system = (
        "당신은 한국 기업 공시 QA를 푸는 평가 대상 LLM입니다. "
        "외부 문맥은 제공되지 않습니다. 모델의 사전 지식과 추론만 사용해 가능한 한 구체적인 답을 제시하세요. "
        "답은 한국어로, 한 문장 안에서 핵심 값만 간결하게 쓰세요."
    )
    prompt = f"질문: {question}\n\n정답:"
    payload = {
        "model": model,
        "system": system,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    t0 = time.perf_counter()
    data = _post_json(f"{base_url.rstrip('/')}/api/generate", payload, timeout=timeout)
    elapsed = time.perf_counter() - t0
    return str(data.get("response", "")), elapsed


def _summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = [
        {
            "group": "overall",
            "n": len(df),
            "answer_match": df["answer_match"].mean(skipna=True),
            "avg_latency_sec": df["latency_sec"].mean(skipna=True),
        }
    ]
    if "qtype" in df.columns:
        for qtype, sub in df.groupby("qtype", dropna=False):
            rows.append(
                {
                    "group": str(qtype),
                    "n": len(sub),
                    "answer_match": sub["answer_match"].mean(skipna=True),
                    "avg_latency_sec": sub["latency_sec"].mean(skipna=True),
                }
            )
    return pd.DataFrame(rows)


def run(
    *,
    model: str,
    dataset_path: str,
    output_csv: str,
    base_url: str,
    temperature: float,
    num_predict: int,
    timeout: float,
    limit: int | None,
    overwrite: bool,
) -> pd.DataFrame:
    _check_ollama(base_url, timeout=min(timeout, 10.0))

    output_path = Path(output_csv)
    if not output_path.is_absolute():
        output_path = _PROJECT_ROOT / output_csv
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = _read_dataset(dataset_path)
    if limit is not None:
        dataset = dataset[:limit]
    print(f"[dataset] {len(dataset)} questions")
    print(f"[ollama] model={model} url={base_url}")

    rows: list[dict[str, Any]] = []
    done_qids: set[str] = set()
    if output_path.exists() and not overwrite:
        prev = pd.read_csv(output_path)
        rows = prev.to_dict("records")
        done_qids = {str(r.get("qid", "")) for r in rows}
        print(f"[resume] {len(rows)} rows loaded from {output_path}")

    for i, entry in enumerate(dataset, start=1):
        qid = str(entry.get("qid", i))
        if qid in done_qids:
            continue

        question = str(entry["question"])
        gt = str(entry.get("ground_truth", ""))
        row = {
            "qid": qid,
            "qtype": entry.get("qtype"),
            "company": entry.get("company"),
            "question": question,
            "ground_truth": gt,
            "raw_answer": "",
            "answer": "",
            "answer_match": float("nan"),
            "latency_sec": float("nan"),
            "error": "",
        }
        try:
            raw, latency = _ask_ollama(
                base_url=base_url,
                model=model,
                question=question,
                temperature=temperature,
                num_predict=num_predict,
                timeout=timeout,
            )
            answer = _clean_answer(raw)
            row["raw_answer"] = raw
            row["answer"] = answer
            row["answer_match"] = float(answer_match(answer, gt)) if gt else float("nan")
            row["latency_sec"] = latency
            print(f"[{i}/{len(dataset)}] {qid} match={row['answer_match']:.0f} answer={answer[:80]}")
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)
            print(f"[{i}/{len(dataset)}] {qid} error={exc}")

        rows.append(row)
        done_qids.add(qid)
        pd.DataFrame(rows).to_csv(output_path, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)

    summary = _summary(df)
    summary_path = output_path.with_name(output_path.stem + "__summary.csv")
    summary.to_csv(summary_path, index=False)

    print(f"\n[results] {output_path}")
    print(f"[summary] {summary_path}")
    print(summary.to_string(index=False))
    return df


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ollama no-context LLM QA baseline")
    p.add_argument("--model", default="qwen3.5:27b", help="Ollama model name")
    p.add_argument("--dataset-path", default="bench/dataset.jsonl")
    p.add_argument("--output-csv", default="bench/results/ollama_baseline__qwen3.5_27b.csv")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--num-predict", type=int, default=256)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--limit", type=int, default=None, help="앞 N개만 실행하는 smoke test")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(
        model=args.model,
        dataset_path=args.dataset_path,
        output_csv=args.output_csv,
        base_url=args.ollama_url,
        temperature=args.temperature,
        num_predict=args.num_predict,
        timeout=args.timeout,
        limit=args.limit,
        overwrite=args.overwrite,
    )
