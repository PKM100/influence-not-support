"""E11 (post hoc): single-pass quote-and-answer baseline, the cheapest "support" check.

gpt-4.1 reads the same 17-passage pool as the E10/E11 runs (same seed and pool order) and must return its answer
together with a verbatim quote from the references that supports it. The answer is kept only if the quote occurs
verbatim in a passage (same normalisation as the support verifier's quote check, and at least MIN_WORDS words);
otherwise, or if it says "none", the policy falls back to gpt-4.1's closed-book answer (from the E10 gold cascade
run, so no closed-book calls are repeated). The fallback is applied in analyze_e11.py; this script caches the raw
answer, quote and quote check.

  PYTHONPATH=../backend ../backend/.venv/bin/python quote_baseline.py --start 150 --n 200
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import zlib

from mug import prompts as P  # noqa: E402
from mug.gates import parse_letter  # noqa: E402
from mug.llm import LLMError  # noqa: E402
from mug.pipeline import Engine  # noqa: E402
from run_eval import RESULTS, load_items, paper_pool  # noqa: E402

ARMS = {"gold": dict(gold=True, arm="gold"), "nogold": dict(gold=False), "swap": dict(gold=True, arm="swap"),
        "cf": dict(gold=True, arm="cf"), "samelabel": dict(gold=True, arm="samelabel")}
MIN_WORDS = 4
NORM = re.compile(r"\W+")


def quote_prompt(question: str, options: dict, context: list[dict]) -> str:
    opts = "\n".join(f"{k}. {v}" for k, v in options.items())
    return (f"{P.refs_block(context)}Answer the multiple-choice question. You must justify your answer with ONE "
            "sentence copied VERBATIM from the references above that directly supports it (a finding, result, "
            "number or explicit fact, not background). If no reference sentence directly supports any answer, "
            'give your best answer and set "quote" to "none".\n\n'
            f"Question: {question}\n\nOptions:\n{opts}\n\n"
            'Respond with JSON ONLY: {"answer": "<letter>", "doc": n or null, "quote": "<verbatim sentence or none>"}')


def norm(t: str) -> str:
    return NORM.sub(" ", t).lower().strip()


def check_quote(quote: str, pool: list[dict]) -> bool:
    q = norm(quote)
    if q in ("", "none") or len(q.split()) < MIN_WORDS:
        return False
    return any(q[:120] in norm(c.get("full_content", c["content"])) for c in pool)


async def main(args):
    engine = Engine()
    await engine.warm()
    assert engine.textbooks.ready, engine.textbooks.error
    items = load_items("pubmedqa", args.n, args.seed, args.start)
    tag = f"_{args.tag}" if args.tag else ""
    out_path = RESULTS / f"quote_pubmedqa_{args.model.replace('.', '').replace('-', '')}_d16{tag}_s{args.seed}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                done.add((r["arm"], r["qid"]))
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    arms = args.arms.split(",")

    async def one(arm, it):
        async with sem:
            seed = args.seed + zlib.crc32(it["qid"].encode()) % 1000
            pool = paper_pool(engine, it, seed, 16, **ARMS[arm])
            row = {"arm": arm, "qid": it["qid"], "gold": it["answer"], "model": args.model,
                   "pool_ids": [c["id"] for c in pool]}
            try:
                r = await engine.client.chat(quote_prompt(it["question"], it["options"], pool), model=args.model,
                                             max_tokens=300)
            except LLMError as e:
                row["error"] = str(e)[:200]
            else:
                m = re.search(r"\{.*\}", r.content, re.DOTALL)
                try:
                    obj = json.loads(m.group(0)) if m else {}
                except json.JSONDecodeError:
                    obj = {}
                quote = str(obj.get("quote") or "").strip()
                pred = parse_letter(str(obj.get("answer") or r.content), list(it["options"]))
                row.update(pred=pred, quote=quote, doc=obj.get("doc"), quote_ok=check_quote(quote, pool) and pred is not None,
                           quote_in=[c["id"] for c in pool if check_quote(quote, [c])],
                           prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens, raw=r.content[:600])
            async with lock:
                with out_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")

    tasks = [one(a, it) for a in arms for it in items if (a, it["qid"]) not in done
             and (a != "cf" or "cf_context" in it)]
    print(f"quote baseline: {len(tasks)} (arm, item) cells with {args.model} -> {out_path.name}")
    await asyncio.gather(*tasks)
    await engine.client.aclose()
    print("done", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4.1")
    ap.add_argument("--start", type=int, default=150)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--arms", default="gold,nogold,swap,cf,samelabel")
    ap.add_argument("--tag", default="e11")
    ap.add_argument("--concurrency", type=int, default=3)
    asyncio.run(main(ap.parse_args()))
