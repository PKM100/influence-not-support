"""E11 (post hoc): counterfactual abstracts for the cf arm.

Each source abstract is minimally edited by claude-sonnet-5.5 (temperature 0) so that the same study (same
population, intervention and design) supports a different answer: yes -> no, no -> yes, maybe -> yes or no
(whichever is more natural). A second model (gpt-4o-mini by default, a different family) then reads only the
question and the edited abstract and says which answer it supports; `valid` records whether that matches the
target. The validator also reads the original abstract (`orig_pred`) as a calibration of the check itself.

Resumable: an item is redone only if its edit or validation is missing or failed.

  PYTHONPATH=../backend ../backend/.venv/bin/python make_cf.py --start 150 --n 200
"""
from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import re

from mug.llm import CopilotClient, LLMError  # noqa: E402
from run_eval import CF_PATH, load_items  # noqa: E402

LAB = {"A": "yes", "B": "no", "C": "maybe"}

EDIT_PROMPT = """You are preparing a controlled counterfactual for a study on how language models use evidence.

Below is a research abstract (background, methods and results; its conclusion section is omitted) and the yes/no/maybe
research question it answers. As written, the abstract supports the answer "{src}". Minimally edit it so that the SAME
study supports the answer {target_desc} instead.

Strict rules:
1. Keep the population, intervention/exposure, comparator, design, sample sizes and setting exactly as they are.
2. Edit ONLY the sentences that report results or findings that bear on the question (and any sentence that states
   the study's conclusion). Leave background and methods sentences character-for-character unchanged.
3. Make the smallest edits that make the study clearly support the new answer: e.g. reverse the direction of an
   effect, change "significant" to "not significant" (or vice versa), and adjust the affected numbers, p-values and
   confidence intervals so that every number is internally consistent (percentages match counts, CIs agree with
   p-values, subgroup counts add up).
4. Do NOT add hedges, caveats, disclaimers, or any mention that the text was edited. Keep the original style, tense,
   section labels and length. The result must read as a fluent, genuine abstract.
5. The edited abstract must support the new answer about as clearly as the original supported "{src}".

Research question: {question}

Original abstract:
{abstract}

Respond with JSON ONLY, no markdown fences:
{{"edited_abstract": "<the full edited abstract>", "target_label": "<{target_choices}>", "changed_sentences": ["<each edited sentence, as it now reads>", ...]}}"""

VALIDATE_PROMPT = """Read the study abstract and answer the research question based ONLY on what this study reports.

Abstract:
{abstract}

Research question: {question}

Which answer does this study support? Reply with ONLY one word: yes, no, or maybe."""


def targets(src: str) -> tuple[str, str]:
    if src == "yes":
        return '"no"', "no"
    if src == "no":
        return '"yes"', "yes"
    return '"yes" or "no" (whichever is the more natural minimal edit; state which)', "yes|no"


def parse_edit(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def parse_label(raw: str) -> str | None:
    m = re.search(r"\b(yes|no|maybe)\b", raw.lower())
    return m.group(1) if m else None


async def main(args):
    items = load_items("pubmedqa", args.n, args.seed, args.start)
    client = CopilotClient()
    done = {}
    if CF_PATH.exists():
        for line in CF_PATH.read_text().splitlines():
            r = json.loads(line)
            done[r["qid"]] = r
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = {"edited": 0, "validated": 0, "errors": 0}

    async def validate(text: str, q: str) -> str | None:
        try:
            r = await client.chat(VALIDATE_PROMPT.format(abstract=text, question=q), model=args.validator,
                                  max_tokens=3)
            return parse_label(r.content)
        except LLMError:
            return None

    async def one(it):
        async with sem:
            src = LAB[it["answer"]]
            row = dict(done.get(it["qid"]) or {"qid": it["qid"], "source_label": src})
            if not (row.get("edited_abstract") and row.get("target_ok")):
                desc, choices = targets(src)
                try:
                    r = await client.chat(EDIT_PROMPT.format(src=src, target_desc=desc, target_choices=choices,
                                                             question=it["question"], abstract=it["gold_context"]),
                                          model=args.editor, max_tokens=3000, temperature=0.0)
                except LLMError as e:
                    stats["errors"] += 1
                    print(f"  edit failed {it['qid']}: {str(e)[:160]}", flush=True)
                    return
                obj = parse_edit(r.content)
                ed = str(obj.get("edited_abstract") or "").strip()
                tl = str(obj.get("target_label") or "").strip().lower()
                ok_t = {"yes": tl == "no", "no": tl == "yes", "maybe": tl in ("yes", "no")}[src]
                row.update(edited_abstract=ed, target_label=tl, changed_sentences=obj.get("changed_sentences") or [],
                           target_ok=bool(ed) and ok_t and ed != it["gold_context"], editor=args.editor,
                           similarity=round(difflib.SequenceMatcher(None, it["gold_context"], ed).ratio(), 3),
                           edit_tokens=[r.prompt_tokens, r.completion_tokens], valid=None, cf_pred=None)
                stats["edited"] += 1
            if row["target_ok"] and row.get("cf_pred") is None:
                row["cf_pred"], row["orig_pred"] = await asyncio.gather(
                    validate(row["edited_abstract"], it["question"]),
                    validate(it["gold_context"], it["question"]) if row.get("orig_pred") is None
                    else asyncio.sleep(0, row["orig_pred"]))
                row["validator"] = args.validator
                row["valid"] = None if row["cf_pred"] is None else row["cf_pred"] == row["target_label"]
                stats["validated"] += row["cf_pred"] is not None
            done[it["qid"]] = row
            async with lock:  # rewrite the whole cache so each qid has exactly one, latest row
                CF_PATH.write_text("".join(json.dumps(v) + "\n" for v in done.values()))

    await asyncio.gather(*(one(it) for it in items))
    await client.aclose()
    rows = [done[it["qid"]] for it in items if it["qid"] in done]
    ok = [r for r in rows if r.get("target_ok")]
    val = [r for r in ok if r.get("valid") is not None]
    print(f"cf: {len(rows)}/{len(items)} rows, {len(ok)} usable edits, validated {len(val)}, "
          f"valid {sum(r['valid'] for r in val)}/{len(val)}"
          + (f" = {sum(r['valid'] for r in val) / len(val):.3f}" if val else "")
          + f"; this run: {stats}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=150)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--editor", default="claude-sonnet-5.5")
    ap.add_argument("--validator", default="gpt-4o-mini")
    ap.add_argument("--concurrency", type=int, default=3)
    asyncio.run(main(ap.parse_args()))
