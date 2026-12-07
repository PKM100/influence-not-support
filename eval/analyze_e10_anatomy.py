"""Paper 3 round-1 reanalysis on the existing E10 traces (no new API calls). All analyses here are post hoc and
descriptive; the pre-registered tests live in analyze_e10.py.

  PYTHONPATH=../backend ../backend/.venv/bin/python analyze_e10_anatomy.py --subset confirm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from analyze import cluster_diff, mcnemar, wilson
from analyze_e10 import OUT, ROOT, budget_curve, holm, load, policies, supported, trigger_policy

ARMNAME = {"gold": "Source", "none": "No abstract", "swap": "Diff.-label study"}


def paired_boot(x: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float, float]:
    """Mean of paired per-question differences, its 95% and 90% percentile bootstrap intervals."""
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return float(x.mean()), (float(np.quantile(b, .025)), float(np.quantile(b, .975))), \
        (float(np.quantile(b, .05)), float(np.quantile(b, .95)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["all", "confirm", "explore"], default="confirm")
    ap.add_argument("--seeds", type=int, default=1000)
    args = ap.parse_args()
    D, cb, arms, qs = load("e10")
    sys.argv = sys.argv[:1]
    from run_eval import load_items
    items = {it["qid"]: it for it in load_items("pubmedqa", 1000, 1)}
    if args.subset != "all":
        first = {it["qid"] for it in load_items("pubmedqa", 150, 1)}
        qs = [q for q in qs if (q in first) == (args.subset == "explore")]
    n = len(qs)
    gold = {q: cb[q]["gold"] for q in qs}
    cbp = {q: cb[q]["pred"] for q in qs}
    out: dict = {"n": n, "subset": args.subset}

    # 1. Equivalence of influence signals across arms (paired TOST via 90% CI).
    eq = {}
    for sig, fn in [("moved", lambda a, q: D[a]["naive"][q]["pred"] != cbp[q]),
                    ("scout", lambda a, q: bool(D[a]["cflip"][q]["admitted"]))]:
        for a, b in [("gold", "none"), ("gold", "swap"), ("none", "swap")]:
            x = np.array([int(fn(a, q)) - int(fn(b, q)) for q in qs], float)
            m, ci95, ci90 = paired_boot(x)
            eq[f"{sig}_{a}_{b}"] = {"diff": m, "ci95": ci95, "ci90": ci90,
                                    "margin_needed": max(abs(ci90[0]), abs(ci90[1])),
                                    "equiv_at_0.10": bool(-0.10 < ci90[0] and ci90[1] < 0.10)}
    out["equivalence"] = eq

    # 2. Signed movement anatomy and the direction test.
    anat = {}
    for a in arms:
        d = D[a]
        mv = [q for q in qs if d["naive"][q]["pred"] != cbp[q]]
        help_ = sum(1 for q in mv if d["naive"][q]["pred"] == gold[q])
        hurt = sum(1 for q in mv if cbp[q] == gold[q])
        row = {"moved": len(mv), "help": help_, "hurt": hurt, "both_wrong": len(mv) - help_ - hurt,
               "naive_acc": float(np.mean([d["naive"][q]["pred"] == gold[q] for q in qs])),
               "cb_acc": float(np.mean([cbp[q] == gold[q] for q in qs]))}
        if a == "swap":
            lab = {q: items[q].get("swap_label") or items[items[q]["swap_qid"]]["answer"] for q in qs}
            to_lab = sum(1 for q in mv if d["naive"][q]["pred"] == lab[q])
            # chance reference: moves that land on the swap label when the move target is one of the 2 other labels
            elig = [q for q in mv if cbp[q] != lab[q]]
            row.update({"to_swap_label": to_lab, "to_swap_label_rate": to_lab / len(mv) if mv else float("nan"),
                        "eligible": len(elig), "to_swap_label_eligible": sum(1 for q in elig if d["naive"][q]["pred"] == lab[q]),
                        "naive_eq_swap_label_all": float(np.mean([d["naive"][q]["pred"] == lab[q] for q in qs])),
                        "cb_eq_swap_label_all": float(np.mean([cbp[q] == lab[q] for q in qs]))})
            k1, k2, p = mcnemar({q: d["naive"][q]["pred"] == lab[q] for q in qs}, {q: cbp[q] == lab[q] for q in qs})
            row["toward_label_mcnemar"] = {"naive_only": k1, "cb_only": k2, "p": p}
        anat[a] = row
    out["anatomy"] = anat

    # 3. Verifier transitions: what fallback does to moved answers, and acceptance by correctness.
    trans = {}
    for a in arms:
        d = D[a]
        mv = [q for q in qs if d["naive"][q]["pred"] != cbp[q]]
        t = {"acc_correct": [0, 0], "acc_wrong": [0, 0]}
        fixes = harms = kept_good = kept_bad = 0
        for q in mv:
            ok, acc = d["naive"][q]["pred"] == gold[q], supported(d["vn"][q])
            t["acc_correct" if ok else "acc_wrong"][0] += acc
            t["acc_correct" if ok else "acc_wrong"][1] += 1
            if not acc:
                fixes += (cbp[q] == gold[q]) and not ok
                harms += ok
            else:
                kept_good += ok
                kept_bad += not ok
        trans[a] = {"moved": len(mv), "accepted_correct": kept_good, "accepted_wrong": kept_bad,
                    "rejected_fix": fixes, "rejected_harm": harms,
                    "rejected_neutral": len(mv) - kept_good - kept_bad - fixes - harms,
                    "accept_rate_if_correct": t["acc_correct"][0] / max(1, t["acc_correct"][1]),
                    "accept_rate_if_wrong": t["acc_wrong"][0] / max(1, t["acc_wrong"][1]),
                    "n_correct": t["acc_correct"][1], "n_wrong": t["acc_wrong"][1]}
        # acceptance by correctness over all questions (incl. unmoved)
        allc = [supported(d["vn"][q]) for q in qs if d["naive"][q]["pred"] == gold[q]]
        allw = [supported(d["vn"][q]) for q in qs if d["naive"][q]["pred"] != gold[q]]
        trans[a]["accept_all_if_correct"] = float(np.mean(allc)) if allc else float("nan")
        trans[a]["accept_all_if_wrong"] = float(np.mean(allw)) if allw else float("nan")
    out["transitions"] = trans

    # 4. Per-arm policy contrasts, including against closed-book.
    P = policies(D, cb, arms, qs)
    corr = {k: {c: v[0] for c, v in P[k].items()} for k in P}
    per_arm = {}
    for a in arms:
        r = {}
        for x, y in [("Verify disagreements", "gpt-4.1 naive"), ("Verify disagreements", "gpt-4.1 closed-book"),
                     ("gpt-4.1 naive", "gpt-4.1 closed-book"), ("Cascade flip + verifier", "gpt-4.1 closed-book")]:
            dlt = np.array([int(corr[x][(a, q)]) - int(corr[y][(a, q)]) for q in qs], float)
            m, ci, _ = paired_boot(dlt)
            k1, k2, p = mcnemar({q: corr[x][(a, q)] for q in qs}, {q: corr[y][(a, q)] for q in qs})
            r[f"{x} vs {y}"] = {"diff": m, "ci": ci, "b": k1, "c": k2, "p": p}
        per_arm[a] = r
    pooled_vs_cb = cluster_diff(corr["Verify disagreements"], corr["gpt-4.1 closed-book"], qs, tuple(arms))
    out["per_arm"], out["vd_vs_cb_pooled"] = per_arm, pooled_vs_cb

    # 5. Source-prevalence sweep: pi of queries carry the source; the rest split evenly between none and swap.
    usd = {k: {a: float(np.mean([P[k][(a, q)][1] for q in qs])) for a in arms} for k in P}
    acc = {k: {a: float(np.mean([corr[k][(a, q)] for q in qs])) for a in arms} for k in P}
    pis = np.linspace(0, 1, 21)
    keys = ["gpt-4.1 closed-book", "gpt-4.1 naive", "Verify disagreements", "Cascade flip + verifier",
            "Condition-aware reference"]

    def mix(k, pi, tab):
        return pi * tab[k]["gold"] + (1 - pi) * (tab[k]["none"] + tab[k]["swap"]) / 2

    sweep = {k: [mix(k, p, acc) for p in pis] for k in keys}
    cost = {k: [mix(k, p, usd) / mix("gpt-4.1 naive", p, usd) for p in pis] for k in keys}

    def breakeven(k1, k2):
        f = lambda p: mix(k1, p, acc) - mix(k2, p, acc)  # noqa: E731
        f0, f1 = f(0.0), f(1.0)
        return float(f0 / (f0 - f1)) if f0 * f1 < 0 else None

    # per-arm bootstrap to give the sweep's VD-vs-naive and VD-vs-CB difference a CI at a few prevalences
    def mix_ci(x, y, pi, n_boot=4000):
        rng = np.random.default_rng(1)
        dd = {a: np.array([int(corr[x][(a, q)]) - int(corr[y][(a, q)]) for q in qs], float) for a in arms}
        idx = rng.integers(0, n, (n_boot, n))
        b = pi * dd["gold"][idx].mean(1) + (1 - pi) * (dd["none"][idx].mean(1) + dd["swap"][idx].mean(1)) / 2
        return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]

    out["prevalence"] = {"pi": pis.tolist(), "acc": sweep, "cost_vs_naive": cost,
                         "breakeven_naive_vs_cb": breakeven("gpt-4.1 naive", "gpt-4.1 closed-book"),
                         "breakeven_vd_vs_cb": breakeven("Verify disagreements", "gpt-4.1 closed-book"),
                         "vd_minus_naive_ci": {str(p): mix_ci("Verify disagreements", "gpt-4.1 naive", p) for p in (0.5, 0.8, 0.9, 1.0)},
                         "vd_minus_cb_ci": {str(p): mix_ci("Verify disagreements", "gpt-4.1 closed-book", p) for p in (0.0, 0.33, 0.5, 0.8, 1.0)}}

    # 6. H2 over many tie-break seeds, plus scout-vs-random and movement-vs-random with tie randomisation in the CI.
    bc = budget_curve(D, cb, arms, qs)
    b = bc["natural_budget"]["scout admission (4o-mini flip)"]
    halves = tuple(arms)
    diffs, ps = [], []
    for s in range(args.seeds):
        r = cluster_diff(trigger_policy(D, cb, arms, qs, "movement", b, seed=s),
                         trigger_policy(D, cb, arms, qs, "scout", b, seed=s), qs, halves, n_boot=2000, seed=s)
        diffs.append(r["diff"])
        ps.append(r["p"])
    diffs, ps = np.array(diffs), np.array(ps)

    def rand_policy(seed):
        cells = [(a, q) for a in arms for q in qs]
        rng = np.random.default_rng(10_000 + seed)
        chosen = set(map(tuple, np.array(cells, dtype=object)[rng.permutation(len(cells))[:round(b * len(cells))]]))
        return {(a, q): ((D[a]["naive"][q]["pred"] if ((a, q) not in chosen or supported(D[a]["vn"][q]))
                          else cbp[q]) == gold[q]) for a, q in cells}

    rv = {"scout": [], "movement": []}
    for s in range(200):
        R = rand_policy(s)
        for key in rv:
            rv[key].append(cluster_diff(trigger_policy(D, cb, arms, qs, key, b, seed=s), R, qs, halves,
                                        n_boot=500, seed=s)["diff"])
    out["h2_seeds"] = {"budget": b, "n_seeds": args.seeds, "diff_mean": float(diffs.mean()),
                       "diff_min": float(diffs.min()), "diff_max": float(diffs.max()),
                       "p_median": float(np.median(ps)), "p_max": float(ps.max()),
                       "frac_p_below_0.05": float(np.mean(ps < 0.05)),
                       "frac_holm_survives": float(np.mean([holm({"H1": 1e-3, "H2": p, "H3": 1e-60})["H2"] < 0.05
                                                            for p in ps]))}
    out["vs_random"] = {k: {"mean": float(np.mean(v)), "q025": float(np.quantile(v, .025)),
                            "q975": float(np.quantile(v, .975))} for k, v in rv.items()}
    out["budget_points"] = {name: float(np.interp(b, bc["grid"], ys)) for name, ys in bc["curves"].items()}

    tag = "e10" + ("" if args.subset == "all" else f"_{args.subset}")
    (ROOT / "analysis" / f"anatomy_{tag}.json").write_text(json.dumps(out, indent=1))
    write_tex(out, tag, arms)
    plot_prevalence(out, tag)
    print(json.dumps({k: out[k] for k in ("equivalence", "anatomy", "transitions", "h2_seeds", "vs_random",
                                         "budget_points")}, indent=1))
    print(json.dumps({a: {k: (v["diff"], v["ci"], v["p"]) for k, v in r.items()} for a, r in per_arm.items()}, indent=1))
    print("pooled VD vs CB", pooled_vs_cb)
    print({k: out["prevalence"][k] for k in ("breakeven_naive_vs_cb", "breakeven_vd_vs_cb", "vd_minus_naive_ci", "vd_minus_cb_ci")})


def pc(x):
    return f"{100 * x:.0f}"


def write_tex(o: dict, tag: str, arms):
    P = "Anat"
    m = []

    def mac(name, val):
        m.append(f"\\newcommand{{\\{P}{name}}}{{{val}}}")

    def sd(x):
        return f"{x:+.3f}".replace("+", "$+$").replace("-", "$-$")

    for k, v in o["equivalence"].items():
        nm = "".join(w.capitalize() for w in k.split("_"))
        mac(f"Eq{nm}Margin", f"{100 * v['margin_needed']:.1f}")
        mac(f"Eq{nm}Lo", f"{100 * v['ci90'][0]:+.1f}".replace("-", "$-$").replace("+", "$+$"))
        mac(f"Eq{nm}Hi", f"{100 * v['ci90'][1]:+.1f}".replace("-", "$-$").replace("+", "$+$"))
    for a, r in o["anatomy"].items():
        A = a.capitalize()
        for k in ("moved", "help", "hurt", "both_wrong"):
            mac(f"{A}{k.replace('_', '').capitalize()}", r[k])
    s = o["anatomy"]["swap"]
    mac("SwapToLabel", s["to_swap_label"])
    mac("SwapToLabelRate", pc(s["to_swap_label_rate"]))
    mac("SwapEligible", s["eligible"])
    mac("SwapToLabelEligible", s["to_swap_label_eligible"])
    mac("SwapNaiveEqLabel", pc(s["naive_eq_swap_label_all"]))
    mac("SwapCbEqLabel", pc(s["cb_eq_swap_label_all"]))
    t = s["toward_label_mcnemar"]
    mac("SwapTowardP", f"{t['p']:.2f}" if t["p"] >= 0.01 else "<0.01")
    for a, r in o["transitions"].items():
        A = a.capitalize()
        for k in ("accepted_correct", "accepted_wrong", "rejected_fix", "rejected_harm", "rejected_neutral"):
            mac(f"Tr{A}{''.join(w.capitalize() for w in k.split('_'))}", r[k])
        mac(f"Tr{A}AccIfCorrect", pc(r["accept_rate_if_correct"]))
        mac(f"Tr{A}AccIfWrong", pc(r["accept_rate_if_wrong"]))
    for a, r in o["per_arm"].items():
        A = a.capitalize()
        for k, short in [("Verify disagreements vs gpt-4.1 naive", "VdNaive"),
                         ("Verify disagreements vs gpt-4.1 closed-book", "VdCb"),
                         ("gpt-4.1 naive vs gpt-4.1 closed-book", "NaiveCb")]:
            v = r[k]
            mac(f"Arm{A}{short}", sd(v["diff"]))
            mac(f"Arm{A}{short}CI", f"[{sd(v['ci'][0])}, {sd(v['ci'][1])}]")
    v = o["vd_vs_cb_pooled"]
    mac("VdCbPooled", sd(v["diff"]))
    mac("VdCbPooledCI", f"[{sd(v['ci'][0])}, {sd(v['ci'][1])}]")
    pr = o["prevalence"]
    mac("BreakNaiveCb", f"{100 * pr['breakeven_naive_vs_cb']:.0f}" if pr["breakeven_naive_vs_cb"] is not None else "--")
    mac("BreakVdCb", f"{100 * pr['breakeven_vd_vs_cb']:.0f}" if pr["breakeven_vd_vs_cb"] is not None else "never")
    h = o["h2_seeds"]
    mac("HTwoSeeds", h["n_seeds"])
    mac("HTwoMean", sd(h["diff_mean"]))
    mac("HTwoMin", sd(h["diff_min"]))
    mac("HTwoMax", sd(h["diff_max"]))
    mac("HTwoPMax", f"{h['p_max']:.3f}")
    mac("HTwoFracSig", pc(h["frac_p_below_0.05"]))
    for k, v in o["vs_random"].items():
        K = k.capitalize()
        mac(f"{K}VsRandom", sd(v["mean"]))
        mac(f"{K}VsRandomCI", f"[{sd(v['q025'])}, {sd(v['q975'])}]")
    (OUT / f"macros_anatomy_{tag}.tex").write_text("\n".join(m) + "\n")

    # anatomy table
    rows = []
    for a in arms:
        an, tr = o["anatomy"][a], o["transitions"][a]
        rows.append(f"{ARMNAME[a]} & {an['moved']} & {an['help']} & {an['hurt']} & {an['both_wrong']} & "
                    f"{tr['accepted_correct']} & {tr['accepted_wrong']} & {tr['rejected_fix']} & {tr['rejected_harm']} & "
                    f"{tr['rejected_neutral']} \\\\")
    tex = ("\\begin{tabular}{lrrrr|rrrrr}\n\\toprule\n"
           " & \\multicolumn{4}{c|}{Moved answers vs.\\ closed-book} & \\multicolumn{5}{c}{Verifier on moved answers} \\\\\n"
           "Arm & moved & help & hurt & both & \\multicolumn{2}{c}{accept: right / wrong} & \\multicolumn{3}{c}{reject: fix / harm / neutral} \\\\\n"
           "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    (OUT / f"table_anatomy_{tag}.tex").write_text(tex)


def plot_prevalence(o: dict, tag: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pr = o["prevalence"]
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    lab = {"gpt-4.1 closed-book": "Closed-book", "gpt-4.1 naive": "Naive RAG",
           "Verify disagreements": "Verify disagreements", "Cascade flip + verifier": "Cascade + verifier",
           "Condition-aware reference": "Condition-aware ref."}
    sty = {"gpt-4.1 closed-book": "k--", "gpt-4.1 naive": "C0-", "Verify disagreements": "C3-",
           "Cascade flip + verifier": "C2-.", "Condition-aware reference": "C7:"}
    for k, ys in pr["acc"].items():
        ax.plot(pr["pi"], ys, sty[k], label=lab[k], lw=1.3)
    ax.axvline(1 / 3, color="0.6", lw=0.6)
    ax.set_xlabel("fraction of queries whose pool holds the source")
    ax.set_ylabel("accuracy")
    ax.legend(fontsize=6, frameon=False)
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(7)
    ax.yaxis.label.set_size(7)
    fig.tight_layout()
    fig.savefig(OUT / f"prevalence_{tag}.pdf")


if __name__ == "__main__":
    main()
