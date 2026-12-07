"""Blinded human audit of the E10 verifier's support verdicts (paper 3, post hoc).

Samples confirmatory (question, arm) cells stratified by arm x verifier verdict x naive-answer correctness, rebuilds
each cell's exact retrieval pool, and shows the annotator ONE passage plus the candidate answer:
  - verdict accepted -> the passage the verifier cited;
  - verdict rejected -> the abstract slot (source / different-label abstract), or the top textbook hit (no-abstract arm).
The annotator never sees the arm, the verdict, the quote or the benchmark label. The key is written separately.

  PYTHONPATH=../backend ../backend/.venv/bin/python build_support_audit.py
Outputs: ../audit/support_audit.html (send this), analysis/support_audit_key.json (keep private).
"""
from __future__ import annotations

import asyncio
import json
import random
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.argv = sys.argv[:1]
from analyze_e10 import load, supported  # noqa: E402
from run_eval import Engine, load_items, paper_pool  # noqa: E402

QUOTA = {  # (arm, accepted, naive_correct): n
    ("gold", True, True): 20, ("gold", True, False): 10,
    ("gold", False, True): 15, ("gold", False, False): 15,
    ("none", True, None): 15, ("none", False, None): 15,
    ("swap", True, None): 15, ("swap", False, None): 15,
}
LABEL = {"A": "yes", "B": "no", "C": "maybe"}


async def main():
    D, cb, arms, qs = load("e10")
    items = {it["qid"]: it for it in load_items("pubmedqa", 500, 1)}
    first = {it["qid"] for it in load_items("pubmedqa", 150, 1)}
    qs = [q for q in qs if q not in first]
    rng = random.Random(2026)
    picked = []
    for (arm, acc, corr), n in QUOTA.items():
        cand = [q for q in qs if supported(D[arm]["vn"][q]) == acc
                and (corr is None or (D[arm]["naive"][q]["pred"] == cb[q]["gold"]) == corr)]
        # prefer moved answers (the ones a gate would act on) for half the stratum
        mv = [q for q in cand if D[arm]["naive"][q]["pred"] != cb[q]["pred"]]
        rng.shuffle(cand)
        rng.shuffle(mv)
        take = list(dict.fromkeys(mv[: n // 2] + cand))[:n]
        picked += [(arm, q) for q in take]
        print(arm, acc, corr, "available", len(cand), "taken", len(take))
    engine = Engine()
    await engine.warm()
    assert engine.textbooks.ready, engine.textbooks.error
    rows, key = [], []
    for arm, q in picked:
        it = dict(items[q], options=LABEL)
        seed = 1 + zlib.crc32(q.encode()) % 1000
        pool = paper_pool(engine, it, seed, 16, gold=arm != "none", arm=None if arm == "none" else arm)
        v = D[arm]["vn"][q]["verdict"] or {}
        acc = supported(D[arm]["vn"][q])
        if acc and isinstance(v.get("doc"), int) and 1 <= v["doc"] <= len(pool):
            shown = pool[v["doc"] - 1]
        elif arm == "none":
            shown = engine.textbooks.search(it["question"] + " " + " ".join(LABEL.values()), 1)[0]
        else:
            shown = next(c for c in pool if c.get("source") == arm)
        pred = D[arm]["naive"][q]["pred"]
        rows.append({"question": it["question"], "answer": LABEL[pred], "passage": shown["content"].strip()})
        key.append({"qid": q, "arm": arm, "verifier_accepted": acc, "quote": v.get("quote", ""),
                    "shown_source": shown.get("source", "textbook"), "shown_id": shown.get("id"),
                    "naive": LABEL[pred], "closed_book": LABEL[cb[q]["pred"]], "gold": LABEL[cb[q]["gold"]],
                    "moved": pred != cb[q]["pred"]})
    order = list(range(len(rows)))
    random.Random(7).shuffle(order)
    rows = [dict(rows[i], id=f"S{k + 1:03d}") for k, i in enumerate(order)]
    key = [dict(key[i], id=f"S{k + 1:03d}") for k, i in enumerate(order)]
    (HERE / "analysis" / "support_audit_key.json").write_text(json.dumps(key, indent=1))
    out = HERE.parent / "audit"
    out.mkdir(exist_ok=True)
    tpl = (HERE / "support_audit_template.html").read_text()
    (out / "support_audit.html").write_text(tpl.replace("/*ITEMS*/[]", json.dumps(rows)))
    print("wrote", len(rows), "items to", out / "support_audit.html")


if __name__ == "__main__":
    asyncio.run(main())
