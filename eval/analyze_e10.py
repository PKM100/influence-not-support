"""Paper 3 ("Influence is not support") analysis: E8 at scale with a third arm (E10).

Arms: gold (source abstract in the pool), none (abstract removed), swap (abstract replaced by a similar study that
reached a different conclusion). Every question is asked in every arm, so the question is the unit of analysis.

  PYTHONPATH=../backend ../backend/.venv/bin/python analyze_e10.py --tag e10      # n=500 three-arm run
  PYTHONPATH=../backend ../backend/.venv/bin/python analyze_e10.py --tag ""       # the n=150 two-arm E8 run
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze import PRICES, cluster_diff, mcnemar, q_cost, wilson

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = ROOT.parent / "paper_influence" / "figs"
ARMS = {"gold": "", "none": "_nogold", "swap": "_swap"}
VER = "claude-sonnet-5.5"


def latest(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                out[(r["qid"], r["gate"], r.get("variant", ""))] = r
    return out


def verdicts(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            v = json.loads(line)
            if v.get("verdict") is not None or v.get("prompt_tokens"):
                out[(v["run"], v["qid"])] = v
    return out


def ver_usd(v: dict) -> float:
    pin, pout = PRICES[VER]
    return (v.get("prompt_tokens", 0) * pin + v.get("completion_tokens", 0) * pout) / 1e6


def supported(v: dict | None) -> bool:
    return bool(v and (v.get("verdict") or {}).get("supported"))


def load(tag: str):
    t = f"_{tag}" if tag else ""
    vflip = verdicts(RES / "verifier" / f"verify_{VER.replace('.', '')}{t}.jsonl")
    vnaive = verdicts(RES / "verifier" / f"verify_naive_{VER.replace('.', '')}{t}.jsonl")
    D = {}
    for arm, suf in ARMS.items():
        crun, srun = f"cascade_pubmedqa_gpt41_d16{suf}{t}_s1", f"scale_pubmedqa_gpt4omini_d16{suf}{t}_s1"
        c, s = latest(RES / f"{crun}.jsonl"), latest(RES / f"{srun}.jsonl")
        if not c:
            continue
        D[arm] = {"naive": {q: r for (q, g, v), r in c.items() if g == "naive" and not v},
                  "cflip": {q: r for (q, g, v), r in c.items() if g == "flip" and v == "cascade"},
                  "mnaive": {q: r for (q, g, v), r in s.items() if g == "naive" and not v},
                  "mflip": {q: r for (q, g, v), r in s.items() if g == "flip" and not v},
                  "cb": {q: r for (q, g, v), r in c.items() if g == "closed_book"},
                  "vn": {q: v for (run, q), v in vnaive.items() if run == crun},
                  "vcf": {q: v for (run, q), v in vflip.items() if run == crun},
                  "vmf": {q: v for (run, q), v in vflip.items() if run == srun}}
    cb = D["gold"]["cb"]
    arms = list(D)

    def complete(arm, q):
        d = D[arm]
        if not all(q in d[k] for k in ("naive", "cflip", "mnaive", "mflip")) or q not in d["vn"]:
            return False
        if d["cflip"][q]["admitted"] and q not in d["vcf"]:
            return False
        return not (d["mflip"][q]["admitted"] and q not in d["vmf"])

    qs = sorted(q for q in cb if all(complete(a, q) for a in arms))
    return D, cb, arms, qs


def policies(D, cb, arms, qs):
    """Per (arm, q): correct and USD for each policy. A rejected answer falls back to the answer model's
    closed-book answer (gpt-4.1 for naive and the cascade, the 4o-mini probe's for 4o-mini flip)."""
    P = defaultdict(dict)
    for a in arms:
        d = D[a]
        for q in qs:
            gold, c = cb[q]["gold"], cb[q]
            n, cf, mn, mf = d["naive"][q], d["cflip"][q], d["mnaive"][q], d["mflip"][q]
            cbu, nu, cfu = q_cost(c)["usd"], q_cost(n)["usd"], q_cost(cf)["usd"]
            vn = d["vn"][q]
            moved = n["pred"] != c["pred"]

            def put(name, pred, usd):
                P[name][(a, q)] = (pred == gold, usd)

            put("gpt-4.1 closed-book", c["pred"], cbu)
            put("gpt-4.1 naive", n["pred"], nu)
            put("Condition-aware reference", n["pred"] if a == "gold" else c["pred"], nu)
            put("gpt-4o-mini naive", mn["pred"], q_cost(mn)["usd"])
            put("gpt-4o-mini flip", mf["pred"], q_cost(mf)["usd"])
            mfv = mf["pred"] if (not mf["admitted"] or supported(d["vmf"].get(q))) else mf["cb_pred"]
            put("gpt-4o-mini flip + verifier", mfv,
                q_cost(mf)["usd"] + (ver_usd(d["vmf"][q]) if mf["admitted"] else 0))
            put("Cascade flip", cf["pred"], cfu)
            cfv = cf["pred"] if (not cf["admitted"] or supported(d["vcf"].get(q))) else c["pred"]
            put("Cascade flip + verifier", cfv, cfu + (ver_usd(d["vcf"][q]) if cf["admitted"] else 0))
            nv = n["pred"] if supported(vn) else c["pred"]
            put("Verify all (gpt-4.1 naive)", nv, nu + cbu + ver_usd(vn))
            put("Verify disagreements", nv, nu + cbu + (ver_usd(vn) if moved else 0))
    return P


def influence_table(D, cb, arms, qs):
    """The paper's core table: how often each signal fires in each arm. Movement and scout admission measure
    influence; the verifier's acceptance is meant to measure support."""
    rows = {}
    for a in arms:
        d = D[a]
        moved = [d["naive"][q]["pred"] != cb[q]["pred"] for q in qs]
        scout = [d["cflip"][q]["admitted"] for q in qs]
        mini = [d["mflip"][q]["admitted"] for q in qs]
        acc_all = [supported(d["vn"][q]) for q in qs]
        acc_moved = [supported(d["vn"][q]) for q, m in zip(qs, moved) if m]
        acc_scout = [supported(d["vcf"][q]) for q, s in zip(qs, scout) if s]
        rows[a] = {"n": len(qs), "moved": float(np.mean(moved)), "scout_admit": float(np.mean(scout)),
                   "mini_admit": float(np.mean(mini)), "ver_accept_all": float(np.mean(acc_all)),
                   "ver_accept_moved": float(np.mean(acc_moved)) if acc_moved else float("nan"),
                   "n_moved": len(acc_moved),
                   "ver_accept_scout": float(np.mean(acc_scout)) if acc_scout else float("nan"),
                   "n_scout": len(acc_scout),
                   "moved_ci": wilson(sum(moved), len(qs)), "scout_ci": wilson(sum(scout), len(qs)),
                   "accept_ci": wilson(sum(acc_all), len(qs))}
    tests = {}
    for a, b in [("gold", "none"), ("gold", "swap"), ("none", "swap")]:
        if a in D and b in D:
            for sig, fn in [("scout", lambda x, q: D[x]["cflip"][q]["admitted"]),
                            ("moved", lambda x, q: D[x]["naive"][q]["pred"] != cb[q]["pred"]),
                            ("accept", lambda x, q: supported(D[x]["vn"][q]))]:
                k1, k2, p = mcnemar({q: fn(a, q) for q in qs}, {q: fn(b, q) for q in qs})
                tests[f"{sig}_{a}_vs_{b}"] = {"only_a": k1, "only_b": k2, "p": p}
    return rows, tests


def budget_curve(D, cb, arms, qs, n_grid: int = 41, seed: int = 0):
    """Equal-budget trigger comparison on gpt-4.1 naive: verify a fraction b of (arm, question) cells chosen by a
    trigger; a rejected answer falls back to closed-book. Ties within a trigger level are broken at random, which
    in expectation takes the level's mean gain."""
    cells = [(a, q) for a in arms for q in qs]
    gain = np.array([int((D[a]["naive"][q]["pred"] if supported(D[a]["vn"][q]) else cb[q]["pred"]) == cb[q]["gold"])
                     - int(D[a]["naive"][q]["pred"] == cb[q]["gold"]) for a, q in cells], float)
    base = np.mean([D[a]["naive"][q]["pred"] == cb[q]["gold"] for a, q in cells])
    trig = {"random": np.zeros(len(cells)),
            "answer movement (gpt-4.1)": np.array([D[a]["naive"][q]["pred"] != cb[q]["pred"] for a, q in cells], float),
            "scout admission (4o-mini flip)": np.array([D[a]["cflip"][q]["admitted"] for a, q in cells], float),
            "oracle (upper bound)": gain.copy()}
    grid = np.linspace(0, 1, n_grid)
    curves = {}
    for name, s in trig.items():
        levels = sorted(set(s), reverse=True)
        ys = []
        for b in grid:
            k, tot = b * len(cells), 0.0
            for lv in levels:
                m = s == lv
                take = min(k, m.sum())
                tot += take * gain[m].mean() if m.sum() else 0
                k -= take
                if k <= 0:
                    break
            ys.append(base + tot / len(cells))
        curves[name] = ys
    nat = {name: float(trig[name].mean()) for name in ("answer movement (gpt-4.1)", "scout admission (4o-mini flip)")}
    return {"grid": grid.tolist(), "curves": curves, "base": float(base), "natural_budget": nat,
            "verify_all": float(base + gain.mean())}


def trigger_policy(D, cb, arms, qs, key: str, budget: float, seed: int = 0) -> dict:
    """H2: verify exactly round(budget * cells) cells, ranked by trigger, ties broken by a fixed random order."""
    cells = [(a, q) for a in arms for q in qs]
    rng = np.random.default_rng(seed)
    tie = dict(zip(cells, rng.permutation(len(cells))))
    score = {(a, q): (D[a]["naive"][q]["pred"] != cb[q]["pred"]) if key == "movement" else D[a]["cflip"][q]["admitted"]
             for a, q in cells}
    chosen = set(sorted(cells, key=lambda c: (-int(score[c]), tie[c]))[:round(budget * len(cells))])
    return {(a, q): ((D[a]["naive"][q]["pred"] if ((a, q) not in chosen or supported(D[a]["vn"][q])) else cb[q]["pred"])
                     == cb[q]["gold"]) for a, q in cells}


def holm(ps: dict) -> dict:
    order = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="e10")
    ap.add_argument("--subset", choices=["all", "confirm", "explore"], default="all",
                    help="confirm = items 151-500 (pre-registered confirmatory sample); explore = items 1-150")
    args = ap.parse_args()
    D, cb, arms, qs = load(args.tag)
    import sys
    sys.argv = sys.argv[:1]
    from run_eval import load_items
    jac = {it["qid"]: it["swap_jaccard"] for it in load_items("pubmedqa", 1000, 1)}
    if args.subset != "all":
        first = {it["qid"] for it in load_items("pubmedqa", 150, 1)}
        qs = [q for q in qs if (q in first) == (args.subset == "explore")]
    print(f"arms={arms} complete questions={len(qs)}")
    if not qs:
        return
    P = policies(D, cb, arms, qs)
    halves = tuple(arms)
    ref = {k: v[0] for k, v in P["gpt-4.1 naive"].items()}
    summ = {"n": len(qs), "arms": arms, "policies": {},
            "swap_jaccard": float(np.mean([jac[q] for q in qs])) if qs else float("nan")}
    for name, cells in P.items():
        corr = {k: v[0] for k, v in cells.items()}
        s = {"acc": float(np.mean(list(corr.values()))),
             "acc_by_arm": {a: float(np.mean([corr[(a, q)] for q in qs])) for a in arms},
             "usd_per_1k": 1000 * float(np.mean([v[1] for v in cells.values()]))}
        if name != "gpt-4.1 naive":
            s["vs_naive"] = cluster_diff(corr, ref, qs, halves)
        summ["policies"][name] = s
    base_usd = summ["policies"]["gpt-4.1 naive"]["usd_per_1k"]
    for s in summ["policies"].values():
        s["cost_vs_naive"] = s["usd_per_1k"] / base_usd
    c = lambda n: {k: v[0] for k, v in P[n].items()}  # noqa: E731
    summ["cascv_vs_verifyall"] = cluster_diff(c("Cascade flip + verifier"), c("Verify all (gpt-4.1 naive)"), qs, halves)
    summ["miniv_vs_verifyall"] = cluster_diff(c("gpt-4o-mini flip + verifier"), c("Verify all (gpt-4.1 naive)"), qs, halves)
    summ["influence"], summ["tests"] = influence_table(D, cb, arms, qs)
    summ["budget"] = budget_curve(D, cb, arms, qs)
    b = summ["budget"]["natural_budget"]["scout admission (4o-mini flip)"]
    summ["h2"] = cluster_diff(trigger_policy(D, cb, arms, qs, "movement", b),
                              trigger_policy(D, cb, arms, qs, "scout", b), qs, halves)
    summ["h2"]["budget"] = b
    if "swap" in arms:
        t = summ["tests"]["accept_gold_vs_swap"]
        primary = {"H1": summ["policies"]["Verify disagreements"]["vs_naive"]["p"], "H2": summ["h2"]["p"], "H3": t["p"]}
        summ["holm"] = holm(primary)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = (args.tag or "e8") + ("" if args.subset == "all" else f"_{args.subset}")
    (ROOT / "analysis" / f"summary_{tag}.json").write_text(json.dumps(summ, indent=1))
    write_outputs(summ, tag)
    print(json.dumps({k: summ[k] for k in ("n", "influence", "tests")}, indent=1))
    for n, s in summ["policies"].items():
        vs = s.get("vs_naive")
        print(f"{n:34s} {s['acc']:.3f} {s['cost_vs_naive']:6.2f}x "
              + " ".join(f"{a}={v:.3f}" for a, v in s["acc_by_arm"].items())
              + (f"  d={vs['diff']:+.3f} [{vs['ci'][0]:+.3f},{vs['ci'][1]:+.3f}] p={vs['p']:.3f}" if vs else ""))
    print("cascade+V vs verify-all", summ["cascv_vs_verifyall"])
    print("budget natural", summ["budget"]["natural_budget"], "verify_all", summ["budget"]["verify_all"])
    print("H2 movement vs scout at scout budget", summ["h2"], "holm", summ.get("holm"))


def write_outputs(summ: dict, tag: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    B = summ["budget"]
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    styles = {"random": ("0.5", "--"), "answer movement (gpt-4.1)": ("C0", "-"),
              "scout admission (4o-mini flip)": ("C2", "-"), "oracle (upper bound)": ("C3", ":")}
    for name, ys in B["curves"].items():
        col, ls = styles[name]
        ax.plot(B["grid"], ys, color=col, ls=ls, lw=1.4, label=name)
    for name, x in B["natural_budget"].items():
        ax.axvline(x, color=styles[name][0], lw=0.6, alpha=0.5)
    ax.set_xlabel("fraction of answers verified")
    ax.set_ylabel("accuracy (all arms)")
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"trigger_budget_{tag}.pdf")
    plt.close(fig)

    arms, I = summ["arms"], summ["influence"]
    names = {"gold": "Source abstract", "none": "No abstract", "swap": "Different-label study"}
    lines = [r"\begin{tabular}{l" + "c" * len(arms) + "}", r"\toprule",
             "Signal & " + " & ".join(names[a] for a in arms) + r" \\", r"\midrule"]
    for key, lab in [("moved", "gpt-4.1 answer moves"), ("scout_admit", "4o-mini scout admits (flip)"),
                     ("mini_admit", "4o-mini flip admits"), ("ver_accept_all", "Verifier accepts naive answer"),
                     ("ver_accept_moved", "\\quad of moved answers"), ("ver_accept_scout", "\\quad of scout admissions")]:
        lines.append(lab + " & " + " & ".join(f"{I[a][key]:.2f}" for a in arms) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"table_influence_{tag}.tex").write_text("\n".join(lines) + "\n")

    order = ["gpt-4.1 closed-book", "gpt-4.1 naive", "gpt-4o-mini naive", "gpt-4o-mini flip", "Cascade flip",
             "gpt-4o-mini flip + verifier", "Cascade flip + verifier", "Verify disagreements",
             "Verify all (gpt-4.1 naive)", "Condition-aware reference"]
    lines = [r"\begin{tabular}{l" + "c" * len(arms) + "cccc}", r"\toprule",
             "Policy & " + " & ".join(names[a] for a in arms) + r" & All & $\Delta$ vs naive [95\% CI] & $p$ & Cost \\",
             r"\midrule"]
    for n in order:
        s = summ["policies"][n]
        vs = s.get("vs_naive")
        d = (f"${vs['diff']:+.3f}$ [${vs['ci'][0]:+.3f}$, ${vs['ci'][1]:+.3f}$] & {'$<$0.001' if vs['p'] < 0.001 else f"{vs['p']:.3f}" if vs['p'] < 0.01 else f"{vs['p']:.2f}"}" if vs else "-- & --")
        lab = r"\textit{" + n + "}" if n == "Condition-aware reference" else n
        lines.append(f"{lab} & " + " & ".join(f"{s['acc_by_arm'][a]:.3f}" for a in arms)
                     + f" & {s['acc']:.3f} & {d} & {100 * s['cost_vs_naive']:.0f}\\% \\\\")
        if n in ("Cascade flip", "Verify all (gpt-4.1 naive)"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"table_policies_{tag}.tex").write_text("\n".join(lines) + "\n")

    def fp(p, sym="p"):
        import math
        if p < 1e-3:
            k = int(math.floor(-math.log10(p)))
            return f"${sym}{{<}}" + ("0.001$" if k == 3 else f"10^{{-{k}}}$")
        return f"${sym}{{=}}{p:.2g}$"

    def cl(x):
        return (f"$\\Delta{{=}}{x['diff']:+.3f}$, 95\\% CI $[{x['ci'][0]:+.3f},{x['ci'][1]:+.3f}]$, "
                ).replace("+", "{+}").replace("-", "{-}") + fp(max(x["p"], 9.99e-4))  # permutation resolution
    T = {"e8": "Pre", "e10": "Ten", "e10_confirm": "Conf", "e10_explore": "Expl"}.get(tag, "X")
    m = {"N": f"${summ['n']}$", "SwapJac": f"${summ['swap_jaccard']:.2f}$"}
    for a in arms:
        A = {"gold": "G", "none": "N", "swap": "S"}[a]
        for key, k in [("moved", "Mov"), ("scout_admit", "Scout"), ("ver_accept_all", "Acc"),
                       ("ver_accept_moved", "AccMov")]:
            m[f"{k}{A}"] = f"${100 * I[a][key]:.0f}\\%$"
    for key, t in summ["tests"].items():
        m["P" + "".join(w.capitalize() for w in key.split("_"))] = fp(t["p"])
    short = {"Verify all (gpt-4.1 naive)": "VAll", "Verify disagreements": "VDis", "Cascade flip + verifier": "CascV",
             "gpt-4o-mini flip + verifier": "MiniV", "Cascade flip": "Casc", "gpt-4.1 naive": "Naive",
             "gpt-4.1 closed-book": "CB", "Condition-aware reference": "Ref", "gpt-4o-mini flip": "MiniFlip"}
    for n, k in short.items():
        s = summ["policies"][n]
        m[f"{k}Acc"] = f"${s['acc']:.3f}$"
        m[f"{k}Cost"] = f"${100 * s['cost_vs_naive']:.0f}\\%$"
        if "vs_naive" in s:
            m[f"{k}Vs"] = cl(s["vs_naive"])
    m["CascVvsVAll"], m["MiniVvsVAll"] = cl(summ["cascv_vs_verifyall"]), cl(summ["miniv_vs_verifyall"])
    m["HTwo"] = cl(summ["h2"])
    for k, v in summ.get("holm", {}).items():
        m[f"Holm{k.replace('1', 'One').replace('2', 'Two').replace('3', 'Three')}"] = fp(v, "p_{\\text{Holm}}")
    m["MovBudget"] = f"${100 * B['natural_budget']['answer movement (gpt-4.1)']:.0f}\\%$"
    m["ScoutBudget"] = f"${100 * B['natural_budget']['scout admission (4o-mini flip)']:.0f}\\%$"
    m["OracleMax"] = f"${max(B['curves']['oracle (upper bound)']):.3f}$"
    (OUT / f"macros_{tag}.tex").write_text("".join(f"\\newcommand{{\\{T}{k}}}{{{v}}}\n" for k, v in m.items()))


if __name__ == "__main__":
    main()
