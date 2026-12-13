"""Context Precision + Context Recall (RAGAS형) — eval_ragas_local과 동일 judge/컨텍스트.

이미 만들어둔 재현 컨텍스트(results/ragas_contexts.json) + dataset GT 로
Faithfulness/Answer Relevance와 동일한 Qwen3-8B judge로 두 검색 지표를 채점한다.
→ 4지표(Context Precision/Recall + Faithfulness/Answer Relevance)를 같은 방법론으로 통일.

증분 저장 + resume 지원.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from bench.eval_ragas_local import Judge, _extract_json, read_dataset, JUDGE_ID, CTX_CACHE  # noqa: E402

_BENCH = Path(__file__).resolve().parent
OUT_CSV = _BENCH / "results" / "ragas_context_qwen3_8b.csv"
FIELDS = ["qid", "qtype", "company", "context_recall", "cr_supported", "cr_total",
          "context_precision", "n_relevant", "n_ctx"]


def _verify(judge: Judge, ctx: str, statement: str) -> int:
    vp = (
        "아래 [컨텍스트]만을 근거로 [주장]의 진위를 판단하라. "
        "컨텍스트에서 직접 확인되거나 논리적으로 도출되면 1, 근거가 없거나 모순이면 0. "
        "숫자 하나(0 또는 1)만 출력하라.\n"
        f"[컨텍스트]\n{ctx}\n\n[주장] {statement}"
    )
    out = judge.gen(vp, max_new_tokens=8)
    m = re.search(r"[01]", out)
    return 1 if (m and m.group() == "1") else 0


def context_recall(judge: Judge, gt: str, contexts: list[str]) -> tuple[float, int, int]:
    """정답(GT)을 statement로 분해 → 각 statement가 검색 컨텍스트로 설명되는 비율."""
    ctx = "\n\n".join(f"[문서{i}] {c}" for i, c in enumerate(contexts, 1)) or "(컨텍스트 없음)"
    p = (
        "다음 [정답]을 검증 가능한 개별 사실 단위(claim)로 분해하라. "
        "각 claim은 독립적으로 판단 가능한 한 문장이어야 한다.\n"
        f"[정답]\n{gt}\n\n"
        '출력은 JSON 배열(문자열 리스트)만. 예: ["사실1","사실2"]'
    )
    stmts = _extract_json(judge.gen(p, max_new_tokens=400))
    if not isinstance(stmts, list):
        stmts = [gt]
    stmts = [str(s).strip() for s in stmts if str(s).strip()][:12]
    if not stmts:
        return float("nan"), 0, 0
    sup = sum(_verify(judge, ctx, s) for s in stmts)
    return sup / len(stmts), sup, len(stmts)


def context_precision(judge: Judge, gt: str, question: str, contexts: list[str]) -> tuple[float, int, int]:
    """각 청크(순위 순) 관련성 판정 → 순위 가중 평균 정밀도.

    CP = Σ_k (Precision@k × rel_k) / (관련 청크 수)
    """
    if not contexts:
        return float("nan"), 0, 0
    rels: list[int] = []
    for c in contexts:
        rp = (
            "아래 [문서]가 [질문]에 답하는 데(=[정답]을 뒷받침하는 데) 관련 있으면 1, "
            "관련 없으면 0. 숫자 하나(0 또는 1)만 출력하라.\n"
            f"[질문] {question}\n[정답] {gt}\n[문서] {c}"
        )
        out = judge.gen(rp, max_new_tokens=8)
        m = re.search(r"[01]", out)
        rels.append(1 if (m and m.group() == "1") else 0)
    total_rel = sum(rels)
    if total_rel == 0:
        return 0.0, 0, len(contexts)
    cum = 0
    acc = 0.0
    for k, r in enumerate(rels, 1):
        cum += r
        if r:
            acc += cum / k
    return acc / total_rel, total_rel, len(contexts)


def load_done() -> set[str]:
    done = set()
    if OUT_CSV.exists():
        for r in csv.DictReader(open(OUT_CSV, encoding="utf-8")):
            done.add(str(r["qid"]))
    return done


def append_row(row: dict):
    new = not OUT_CSV.exists()
    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main(limit: int | None = None):
    global OUT_CSV
    dataset = read_dataset()
    if limit:
        dataset = dataset[:limit]
        OUT_CSV = OUT_CSV.with_name("ragas_context_qwen3_8b.smoke.csv")
        print(f"[SMOKE] limit={limit} → {OUT_CSV.name}")
    contexts = json.loads(Path(CTX_CACHE).read_text(encoding="utf-8"))
    judge = Judge(JUDGE_ID)
    done = load_done()
    print(f"[resume] {len(done)} skip")

    for i, e in enumerate(dataset, 1):
        qid = str(e.get("qid"))
        if qid in done:
            continue
        gt = (e.get("ground_truth") or "").strip()
        q = e["question"]
        ctx = contexts.get(qid, [])
        try:
            cr, crs, crt = context_recall(judge, gt, ctx)
            cp, nrel, nctx = context_precision(judge, gt, q, ctx)
        except Exception as ex:  # noqa: BLE001
            print(f"[err] {qid}: {ex}")
            continue
        append_row({
            "qid": qid, "qtype": e.get("qtype"), "company": e.get("company"),
            "context_recall": "" if cr != cr else round(cr, 4), "cr_supported": crs, "cr_total": crt,
            "context_precision": "" if cp != cp else round(cp, 4), "n_relevant": nrel, "n_ctx": nctx,
        })
        if i % 10 == 0:
            print(f"[ctx-eval] {i}/{len(dataset)} qid={qid} CR={cr:.2f} CP={cp:.2f}")
    aggregate()


def aggregate():
    rows = list(csv.DictReader(open(OUT_CSV, encoding="utf-8")))
    def fm(k, sel=lambda r: True):
        v = [float(r[k]) for r in rows if r.get(k) not in ("", None) and sel(r)]
        return (sum(v) / len(v), len(v)) if v else (float("nan"), 0)
    print("\n===== Context metrics (local Qwen3-8B judge) =====")
    m, n = fm("context_precision"); print(f"Context Precision: {m:.3f} (n={n})")
    m, n = fm("context_recall");    print(f"Context Recall   : {m:.3f} (n={n})")
    for t in ("numeric", "descriptive", "compare"):
        mp, npc = fm("context_precision", lambda r, t=t: r["qtype"] == t)
        mr, nr = fm("context_recall", lambda r, t=t: r["qtype"] == t)
        print(f"  [{t:11}] CP={mp:.3f}(n={npc})  CR={mr:.3f}(n={nr})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--aggregate":
        aggregate()
    elif len(sys.argv) > 2 and sys.argv[1] == "--limit":
        main(limit=int(sys.argv[2]))
    else:
        main()
