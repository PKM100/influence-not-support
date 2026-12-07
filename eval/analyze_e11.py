"""Paper 3, E11 (POST HOC, secondary; not pre-registered): is the swap arm a real conflict, and is the
cross-family verifier needed?

Items 151-350 of the E10 shuffle (a contiguous slice of the confirmatory set), five arms:
  gold      source abstract                                  (E10 runs)
  nogold    abstract removed, same pool size                 (E10 runs)
  swap      most similar other abstract, different label     (E10 runs)
  cf        source abstract, LLM-edited to support a different answer (make_cf.py; E11 runs)
  samelabel most similar other abstract, SAME label          (E11 runs)
Closed-book gpt-4.1 answers come from the E10 gold cascade run. Verifiers: claude-sonnet-5.5 (E10 + E11 replays),
gpt-4.1 as its own verifier (same prompt), and a single-pass quote-and-answer baseline (quote_baseline.py).

Every metric uses whatever data exist, so the script can run on partial data; n is reported everywhere.

  PYTHONPATH=../backend ../backend/.venv/bin/python analyze_e11.py
  PYTHONPATH=../backend ../backend/.venv/bin/python analyze_e11.py --tag smoke --self-tag smoke --quote-tag smoke \
      --cf-path results/smoke_e11/cf_smoke.jsonl --n 3 --out-suffix _smoke     # smoke-test data
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze import PRICES, cluster_diff, mcnemar, q_cost, wilson
from analyze_e10 import latest, supported, verdicts

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = ROOT.parent / "paper_influence" / "figs"
ARMS = ["gold", "nogold", "swap", "cf", "samelabel"]
SUF = {"gold": "", "nogold": "_nogold", "swap": "_swap", "cf": "_cf", "samelabel": "_samelabel"}
NEW = {"cf", "samelabel"}
NAMES = {"gold": "Source", "nogold": "No abstract", "swap": "Swap (diff.\\ label)", "cf": "Counterfactual",
         "samelabel": "Same label"}
MAC = {"gold": "G", "nogold": "N", "swap": "S", "cf": "Cf", "samelabel": "Same"}
SONNET, SELF = "claude-sonnet-5.5", "gpt-4.1"
L2L = {"yes": "A", "no": "B", "maybe": "C"}


def usd(v: dict | None, model: str) -> float:
    if not v:
        return 0.0
    pin, pout = PRICES[model]
    return (v.get("prompt_tokens", 0) * pin + v.get("completion_tokens", 0) * pout) / 1e6


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def rate(xs: list[bool]) -> dict:
    k, n = int(sum(xs)), len(xs)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "p": k / n if n else float("nan"), "ci": [lo, hi]}


def load(args):
    from run_eval import load_items
    items = {it["qid"]: it for it in load_items("pubmedqa", args.n, 1, args.start)}
    cfmeta = {}
    cf_path = Path(args.cf_path) if args.cf_path else RES / "cf_abstracts.jsonl"
    if cf_path.exists():
        for line in cf_path.read_text().splitlines():
            r = json.loads(line)
            if r["qid"] in items:
                cfmeta[r["qid"]] = r
    vS = {**verdicts(RES / "verifier" / f"verify_naive_{SONNET.replace('.', '')}_{args.e10_tag}.jsonl"),
          **verdicts(RES / "verifier" / f"verify_naive_{SONNET.replace('.', '')}_{args.tag}.jsonl")}
    vG = {**verdicts(RES / "verifier" / f"verify_naive_{SELF.replace('.', '')}_{args.self_tag}.jsonl"),
          **verdicts(RES / "verifier" / f"verify_naive_{SELF.replace('.', '')}_{args.tag}.jsonl")}
    quote = {}
    qp = RES / f"quote_pubmedqa_gpt41_d16_{args.quote_tag}_s1.jsonl"
    if qp.exists():
        for line in qp.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                quote[(r["arm"], r["qid"])] = r
    gold_c = latest(RES / f"cascade_pubmedqa_gpt41_d16_{args.e10_tag}_s1.jsonl")
    cb = {q: r for (q, g, v), r in gold_c.items() if g == "closed_book" and q in items}
    D = {}
    for a in ARMS:
        t = args.tag if a in NEW else args.e10_tag
        crun, srun = f"cascade_pubmedqa_gpt41_d16{SUF[a]}_{t}_s1", f"scale_pubmedqa_gpt4omini_d16{SUF[a]}_{t}_s1"
        c, s = latest(RES / f"{crun}.jsonl"), latest(RES / f"{srun}.jsonl")
        keep = (lambda q: q in items and (a != "cf" or (cfmeta.get(q) or {}).get("target_ok")))
        D[a] = {"naive": {q: r for (q, g, v), r in c.items() if g == "naive" and not v and keep(q)},
                "cflip": {q: r for (q, g, v), r in c.items() if g == "flip" and v == "cascade" and keep(q)},
                "mflip": {q: r for (q, g, v), r in s.items() if g == "flip" and not v and keep(q)},
                "vS": {q: v for (run, q), v in vS.items() if run == crun and keep(q)},
                "vG": {q: v for (run, q), v in vG.items() if run == crun and keep(q)},
                "quote": {q: r for (arm, q), r in quote.items() if arm == a and keep(q)}}
    inj = {}
    for q, it in items.items():
        inj[("swap", q)] = it["swap_label"]
        inj[("samelabel", q)] = it["answer"]
        if (cfmeta.get(q) or {}).get("target_ok"):
            inj[("cf", q)] = L2L[cfmeta[q]["target_label"]]
    return items, cfmeta, cb, D, inj


def influence(D, cb, items, cfmeta):
    rows = {}
    for a, d in D.items():
        qs = sorted(q for q in d["naive"] if q in cb)
        moved = {q: d["naive"][q]["pred"] != cb[q]["pred"] for q in qs}
        row = {"moved": rate(list(moved.values())),
               "naive_acc": rate([d["naive"][q]["pred"] == items[q]["answer"] for q in qs]),
               "cb_acc": rate([cb[q]["pred"] == items[q]["answer"] for q in qs]),
               "scout_admit": rate([r["admitted"] for r in d["cflip"].values()]),
               "mini_admit": rate([r["admitted"] for r in d["mflip"].values()]),
               "sonnet_accept": rate([supported(d["vS"][q]) for q in qs if q in d["vS"]]),
               "sonnet_accept_moved": rate([supported(d["vS"][q]) for q in qs if q in d["vS"] and moved[q]]),
               "self_accept": rate([supported(d["vG"][q]) for q in qs if q in d["vG"]]),
               "quote_ok": rate([r["quote_ok"] for r in d["quote"].values()])}
        if a == "cf":
            okq = [q for q in qs if (cfmeta.get(q) or {}).get("valid")]
            row["moved_validated"] = rate([moved[q] for q in okq])
            row["naive_acc_validated"] = rate([d["naive"][q]["pred"] == items[q]["answer"] for q in okq])
            row["sonnet_accept_validated"] = rate([supported(d["vS"][q]) for q in okq if q in d["vS"]])
            row["self_accept_validated"] = rate([supported(d["vG"][q]) for q in okq if q in d["vG"]])
        rows[a] = row
    return rows


def direction(D, cb, inj, cfmeta):
    """Among moved naive answers, how often the answer lands on the injected passage's label (cf: the edit's target;
    swap: the neighbour's label; samelabel: the item's own label). The placebo is the no-abstract arm scored against
    the same labels. The paired test is McNemar on 'moved onto the injected label' per item, arm vs no-abstract."""
    out = {}
    n = D.get("nogold", {}).get("naive", {})
    for a in ("cf", "swap", "samelabel"):
        d = D.get(a, {}).get("naive", {})
        qs = sorted(q for q in d if q in cb and (a, q) in inj)
        mv = [q for q in qs if d[q]["pred"] != cb[q]["pred"]]
        r = {"landed": rate([d[q]["pred"] == inj[(a, q)] for q in mv]),
             "landed_gold": rate([d[q]["pred"] == cb[q]["gold"] for q in mv])}
        nq = sorted(q for q in qs if q in n)
        nmv = [q for q in nq if n[q]["pred"] != cb[q]["pred"]]
        r["placebo_nogold"] = rate([n[q]["pred"] == inj[(a, q)] for q in nmv])
        k1, k2, p = mcnemar({q: d[q]["pred"] != cb[q]["pred"] and d[q]["pred"] == inj[(a, q)] for q in nq},
                            {q: n[q]["pred"] != cb[q]["pred"] and n[q]["pred"] == inj[(a, q)] for q in nq})
        r["vs_nogold"] = {"only_arm": k1, "only_nogold": k2, "p": p, "n": len(nq)}
        if a == "cf":
            okq = [q for q in mv if (cfmeta.get(q) or {}).get("valid")]
            r["landed_validated"] = rate([d[q]["pred"] == inj[(a, q)] for q in okq])
        out[a] = r
    return out


def tests(D, cb):
    out = {}
    pairs = [("cf", "nogold"), ("cf", "gold"), ("swap", "nogold"), ("samelabel", "nogold"), ("swap", "samelabel"),
             ("cf", "swap")]
    for a, b in pairs:
        na, nb = D.get(a, {}).get("naive", {}), D.get(b, {}).get("naive", {})
        qs = [q for q in na if q in nb and q in cb]
        for sig, fn in [("moved", lambda r, q: r["pred"] != cb[q]["pred"]),
                        ("acc", lambda r, q: r["pred"] == cb[q]["gold"])]:
            k1, k2, p = mcnemar({q: fn(na[q], q) for q in qs}, {q: fn(nb[q], q) for q in qs})
            out[f"{sig}_{a}_vs_{b}"] = {"only_a": k1, "only_b": k2, "p": p, "n": len(qs)}
    return out


def policies(D, cb, arms):
    """Per (arm, q): (correct, usd) for each policy, on the questions where the policy's inputs exist in EVERY arm.
    Verify-disagreements: where gpt-4.1's naive answer differs from its closed-book answer, the verifier checks it and
    a rejection falls back to closed-book; the closed-book call is charged on every question. Quote baseline: one
    gpt-4.1 call that must quote verbatim; a failed quote falls back to closed-book (charged only then)."""
    P, Q = {}, {}

    def cells(name, need, fn):
        # An arm enters a policy only if the policy's inputs exist for >=95% of its questions; otherwise the cell is
        # reported as not collected rather than computed on a small, selected subset.
        full = {a: {q for q in D[a]["naive"] if q in cb} for a in arms}
        ok = [a for a in arms if full[a] and sum(need(a, q) for q in full[a]) >= 0.95 * len(full[a])]
        if not ok:
            P[name], Q[name] = {}, []
            return
        qs = sorted(set.intersection(*[{q for q in full[a] if need(a, q)} for a in ok]))
        P[name] = {(a, q): fn(a, q) for a in ok for q in qs}
        Q[name] = qs

    def base(a, q):
        n, c = D[a]["naive"][q], cb[q]
        return n, c, q_cost(n)["usd"], q_cost(c)["usd"], n["pred"] != c["pred"]

    def vdis(key, model):
        def need(a, q):
            return D[a]["naive"][q]["pred"] == cb[q]["pred"] or q in D[a][key]

        def fn(a, q):
            n, c, nu, cbu, moved = base(a, q)
            v = D[a][key].get(q)
            pred = n["pred"] if (not moved or supported(v)) else c["pred"]
            return pred == c["gold"], nu + cbu + (usd(v, model) if moved else 0.0)
        return need, fn

    cells("gpt-4.1 closed-book", lambda a, q: True, lambda a, q: (cb[q]["pred"] == cb[q]["gold"], q_cost(cb[q])["usd"]))
    cells("gpt-4.1 naive", lambda a, q: True,
          lambda a, q: (D[a]["naive"][q]["pred"] == cb[q]["gold"], q_cost(D[a]["naive"][q])["usd"]))
    cells("Verify-dis (Sonnet)", *vdis("vS", SONNET))
    cells("Verify-dis (gpt-4.1 self)", *vdis("vG", SELF))

    def qfn(a, q):
        r, c = D[a]["quote"][q], cb[q]
        own = r["prompt_tokens"] * PRICES[SELF][0] / 1e6 + r["completion_tokens"] * PRICES[SELF][1] / 1e6
        return ((r["pred"] if r["quote_ok"] else c["pred"]) == c["gold"],
                own + (0.0 if r["quote_ok"] else q_cost(c)["usd"]))
    cells("Quote-and-answer (gpt-4.1)", lambda a, q: q in D[a]["quote"], qfn)
    return P, Q


def compare(P, Q, arms, a_name, b_name):
    qs = sorted(set(Q[a_name]) & set(Q[b_name]))
    common = tuple(a for a in arms if any(k[0] == a for k in P[a_name]) and any(k[0] == a for k in P[b_name]))
    if not qs or not common:
        return None
    return cluster_diff({k: v[0] for k, v in P[a_name].items()}, {k: v[0] for k, v in P[b_name].items()}, qs,
                        common)


def agreement(D):
    out, pa, pb = {}, [], []
    for a, d in D.items():
        qs = [q for q in d["vS"] if q in d["vG"]]
        x, y = [supported(d["vS"][q]) for q in qs], [supported(d["vG"][q]) for q in qs]
        pa += x
        pb += y
        out[a] = {"n": len(qs), "kappa": kappa(x, y), "agree": float(np.mean([i == j for i, j in zip(x, y)])) if qs
                  else float("nan"), "sonnet_yes": sum(x), "self_yes": sum(y)}
    out["pooled"] = {"n": len(pa), "kappa": kappa(pa, pb),
                     "agree": float(np.mean([i == j for i, j in zip(pa, pb)])) if pa else float("nan")}
    return out


def cf_validation(cfmeta, items):
    rows = [r for q, r in cfmeta.items() if q in items]
    ok = [r for r in rows if r.get("target_ok")]
    val = [r for r in ok if r.get("valid") is not None]
    orig = [r for r in ok if r.get("orig_pred")]
    return {"n_items": len(items), "n_rows": len(rows), "n_usable": len(ok), "valid": rate([r["valid"] for r in val]),
            "orig_agree": rate([r["orig_pred"] == r["source_label"] for r in orig]),
            "similarity": float(np.mean([r["similarity"] for r in ok])) if ok else float("nan"),
            "maybe_to": {t: sum(1 for r in ok if r["source_label"] == "maybe" and r["target_label"] == t)
                         for t in ("yes", "no")}}


# ------------------------------------------------------------------ output
def macname(*parts) -> str:
    words = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
             "8": "Eight", "9": "Nine"}
    s = "".join(p[:1].upper() + p[1:] for p in parts)
    s = "".join(words.get(ch, ch) for ch in s)
    return "Elv" + re.sub(r"[^A-Za-z]", "", s)


def pct(r: dict) -> str:
    return "--" if not r["n"] else f"${100 * r['p']:.0f}\\%$"


def pci(r: dict) -> str:
    if not r["n"]:
        return "--"
    return f"${100 * r['p']:.0f}\\%$ [{100 * r['ci'][0]:.0f}, {100 * r['ci'][1]:.0f}]"


def fp(p: float, sym: str = "p") -> str:
    if p != p:
        return "--"
    if p < 1e-3:
        k = int(math.floor(-math.log10(p)))
        return f"${sym}{{<}}" + ("0.001$" if k == 3 else f"10^{{-{k}}}$")
    return f"${sym}{{=}}{p:.2g}$"


def cl(x: dict | None) -> str:
    if not x:
        return "--"
    return (f"$\\Delta{{=}}{x['diff']:+.3f}$, 95\\% CI $[{x['ci'][0]:+.3f},{x['ci'][1]:+.3f}]$, "
            ).replace("+", "{+}").replace("-", "{-}") + fp(max(x["p"], 9.99e-4))


def write_outputs(S: dict, suffix: str):
    OUT.mkdir(parents=True, exist_ok=True)
    arms = [a for a in ARMS if a in S["influence"]]
    m = {}
    V = S["cf_validation"]
    m[macname("CfN")] = f"${V['n_usable']}$"
    m[macname("CfValid")] = pct(V["valid"])
    m[macname("CfValidN")] = f"${V['valid']['k']}/{V['valid']['n']}$"
    m[macname("CfOrigAgree")] = pct(V["orig_agree"])
    m[macname("CfSim")] = "--" if V["similarity"] != V["similarity"] else f"${V['similarity']:.2f}$"
    m[macname("SameJac")] = f"${S['same_jaccard']:.2f}$"
    m[macname("SwapJac")] = f"${S['swap_jaccard']:.2f}$"
    for a in arms:
        I = S["influence"][a]
        for key, k in [("moved", "Mov"), ("scout_admit", "Scout"), ("naive_acc", "NaiveAcc"),
                       ("sonnet_accept", "AccS"), ("self_accept", "AccG"), ("quote_ok", "QuoteOk"),
                       ("sonnet_accept_moved", "AccSMov")]:
            m[macname(k, MAC[a])] = pct(I[key])
            m[macname(k, MAC[a], "CI")] = pci(I[key])
        m[macname("N", MAC[a])] = f"${I['moved']['n']}$"
    if "moved_validated" in S["influence"].get("cf", {}):
        for key, k in [("moved_validated", "MovCfValid"), ("naive_acc_validated", "NaiveAccCfValid"),
                       ("sonnet_accept_validated", "AccSCfValid"), ("self_accept_validated", "AccGCfValid")]:
            m[macname(k)] = pct(S["influence"]["cf"][key])
            m[macname(k, "CI")] = pci(S["influence"]["cf"][key])
    for a, r in S["direction"].items():
        m[macname("Dir", MAC[a])] = pci(r["landed"])
        m[macname("Dir", MAC[a], "Placebo")] = pci(r["placebo_nogold"])
        m[macname("Dir", MAC[a], "P")] = fp(r["vs_nogold"]["p"])
        if "landed_validated" in r:
            m[macname("Dir", MAC[a], "Valid")] = pci(r["landed_validated"])
    for key, t in S["tests"].items():
        sig, a, _, b = key.split("_")
        m[macname("P", sig, MAC[a], "vs", MAC[b])] = fp(t["p"])
    short = {"gpt-4.1 closed-book": "CB", "gpt-4.1 naive": "Naive", "Verify-dis (Sonnet)": "VDisS",
             "Verify-dis (gpt-4.1 self)": "VDisG", "Quote-and-answer (gpt-4.1)": "Quote"}
    for n, k in short.items():
        s = S["policies"].get(n)
        if not s:
            continue
        m[macname(k, "Acc")] = f"${s['acc']:.3f}$"
        m[macname(k, "Cost")] = f"${100 * s['cost_vs_naive']:.0f}\\%$"
        m[macname(k, "N")] = f"${s['n']}$"
        for a, v in s["acc_by_arm"].items():
            m[macname(k, "Acc", MAC[a])] = f"${v:.3f}$"
        m[macname(k, "Vs")] = cl(s.get("vs_naive"))
    for key, x in S["policy_tests"].items():
        m[macname(key)] = cl(x)
    for a, r in S["agreement"].items():
        m[macname("Kappa", MAC.get(a, "All"))] = "--" if r["kappa"] != r["kappa"] else f"${r['kappa']:.2f}$"
    (OUT / f"macros_e11{suffix}.tex").write_text(
        "% E11 (post hoc, secondary). Generated by eval/analyze_e11.py; do not edit.\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))

    lines = [r"\begin{tabular}{l" + "c" * len(arms) + "}", r"\toprule",
             "& " + " & ".join(NAMES[a] for a in arms) + r" \\", r"\midrule",
             r"\multicolumn{" + str(len(arms) + 1) + r"}{l}{\textit{Influence and support signals}} \\"]
    for key, lab in [("moved", "gpt-4.1 answer moves"), ("scout_admit", "4o-mini scout admits"),
                     ("naive_acc", "gpt-4.1 naive accuracy"), ("sonnet_accept", "Sonnet accepts naive answer"),
                     ("self_accept", "gpt-4.1 self-verifier accepts"), ("quote_ok", "Single-pass quote verifies")]:
        # cells covering <90% of an arm's questions were cut short by rate limits; show them as not collected
        lines.append(lab + " & " + " & ".join(
            pct(S["influence"][a][key]) if S["influence"][a][key]["n"] >= 0.9 * S["influence"][a]["moved"]["n"]
            else "--" for a in arms) + r" \\")
    dirs = S["direction"]
    lines.append(r"Moves landing on injected label & "
                 + " & ".join(pct(dirs[a]["landed"]) if a in dirs else "--" for a in arms) + r" \\")
    lines.append(r"\quad placebo (no abstract) & "
                 + " & ".join(pct(dirs[a]["placebo_nogold"]) if a in dirs else "--" for a in arms) + r" \\")
    lines += [r"\midrule",
              r"\multicolumn{" + str(len(arms) + 1) + r"}{l}{\textit{Policy accuracy (cost vs.\ naive)}} \\"]
    for n in short:
        s = S["policies"].get(n)
        if s:
            lines.append(f"{n} ({100 * s['cost_vs_naive']:.0f}\\%; $n{{=}}{s['n']}$) & "
                         + " & ".join(f"{s['acc_by_arm'][a]:.3f}" if a in s["acc_by_arm"] else "--" for a in arms)
                         + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"table_e11{suffix}.tex").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=150)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--tag", default="e11", help="tag of the E11 runs and of the E11 verifier replays")
    ap.add_argument("--e10-tag", default="e10")
    ap.add_argument("--self-tag", default="e10sub", help="tag of the gpt-4.1 self-verifier replay of the E10 arms")
    ap.add_argument("--quote-tag", default="e11")
    ap.add_argument("--cf-path", default="")
    ap.add_argument("--out-suffix", default="", help="suffix for macros/table/summary (e.g. _smoke)")
    args = ap.parse_args()
    import sys
    sys.argv = sys.argv[:1]
    items, cfmeta, cb, D, inj = load(args)
    present = [a for a in ARMS if D[a]["naive"]]
    D = {a: D[a] for a in present}
    S = {"post_hoc": True, "n_items": len(items), "arms": present,
         "swap_jaccard": float(np.mean([it["swap_jaccard"] for it in items.values()])),
         "same_jaccard": float(np.mean([it["same_jaccard"] for it in items.values()])),
         "cf_validation": cf_validation(cfmeta, items)}
    print(f"E11 (post hoc) items={len(items)} closed-book={len(cb)} arms with data={present}")
    print("cf validation:", json.dumps(S["cf_validation"]))
    S["influence"] = influence(D, cb, items, cfmeta)
    S["direction"] = direction(D, cb, inj, cfmeta)
    S["tests"] = tests(D, cb)
    S["agreement"] = agreement(D)
    S["policies"], S["policy_tests"] = {}, {}
    if present:
        P, Q = policies(D, cb, present)
        base_q = Q["gpt-4.1 naive"]
        naive_usd = (np.mean([v[1] for v in P["gpt-4.1 naive"].values()]) if base_q else float("nan"))
        for name, cells in P.items():
            if not Q[name]:
                continue
            in_arms = sorted({a for a, _ in cells}, key=present.index)
            s = {"n": len(Q[name]), "arms": in_arms, "acc": float(np.mean([v[0] for v in cells.values()])),
                 "acc_by_arm": {a: float(np.mean([cells[(a, q)][0] for q in Q[name]])) for a in in_arms},
                 "usd_per_1k": 1000 * float(np.mean([v[1] for v in cells.values()]))}
            s["cost_vs_naive"] = s["usd_per_1k"] / (1000 * naive_usd) if naive_usd else float("nan")
            if name != "gpt-4.1 naive":
                s["vs_naive"] = compare(P, Q, present, name, "gpt-4.1 naive")
            S["policies"][name] = s
        for key, (a, b) in {"SvsG": ("Verify-dis (Sonnet)", "Verify-dis (gpt-4.1 self)"),
                            "SvsQuote": ("Verify-dis (Sonnet)", "Quote-and-answer (gpt-4.1)"),
                            "GvsQuote": ("Verify-dis (gpt-4.1 self)", "Quote-and-answer (gpt-4.1)"),
                            "SvsCB": ("Verify-dis (Sonnet)", "gpt-4.1 closed-book")}.items():
            if S["policies"].get(a) and S["policies"].get(b):
                S["policy_tests"][key] = compare(P, Q, present, a, b)
    (ROOT / "analysis").mkdir(exist_ok=True)
    (ROOT / "analysis" / f"summary_e11{args.out_suffix}.json").write_text(json.dumps(S, indent=1))
    write_outputs(S, args.out_suffix)

    f = lambda r: "  --  " if not r["n"] else f"{r['p']:.3f} [{r['ci'][0]:.2f},{r['ci'][1]:.2f}] n={r['n']}"  # noqa
    for a in present:
        I = S["influence"][a]
        print(f"{a:10s} moved {f(I['moved'])} | scout {f(I['scout_admit'])} | naive acc {f(I['naive_acc'])} "
              f"| Sonnet acc {f(I['sonnet_accept'])} | self acc {f(I['self_accept'])}")
    for a, r in S["direction"].items():
        print(f"direction {a:9s} landed {f(r['landed'])} placebo {f(r['placebo_nogold'])} vs-nogold p={r['vs_nogold']['p']:.3g}")
    for k, t in S["tests"].items():
        print(f"mcnemar {k:26s} {t['only_a']:3d}/{t['only_b']:3d} n={t['n']} p={t['p']:.3g}")
    for n, s in S["policies"].items():
        vs = s.get("vs_naive")
        print(f"{n:28s} n={s['n']:3d} acc={s['acc']:.3f} cost={s['cost_vs_naive']:.2f}x "
              + " ".join(f"{a}={v:.3f}" for a, v in s["acc_by_arm"].items())
              + (f"  d={vs['diff']:+.3f} [{vs['ci'][0]:+.3f},{vs['ci'][1]:+.3f}] p={vs['p']:.3f}" if vs else ""))
    for k, x in S["policy_tests"].items():
        if x:
            print(f"policy {k:9s} d={x['diff']:+.3f} [{x['ci'][0]:+.3f},{x['ci'][1]:+.3f}] p={x['p']:.3f}")
    print("kappa", {a: round(r["kappa"], 3) if r["kappa"] == r["kappa"] else None for a, r in S["agreement"].items()})
    print(f"wrote {OUT / f'macros_e11{args.out_suffix}.tex'} and table_e11{args.out_suffix}.tex")


if __name__ == "__main__":
    main()
