"""Score the blinded support audit against the verifier's verdicts.

  ../backend/.venv/bin/python score_support_audit.py audit/support_audit_PK.csv [second_annotator.csv]
Human "supports" = establishes the candidate answer directly (strict) or directly/with inference (lenient).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(p):
    return {r["id"]: r for r in csv.DictReader(open(p)) if r["est"]}


def kappa(a, b):
    ids = [i for i in a if i in b]
    po = sum(a[i] == b[i] for i in ids) / len(ids)
    ca, cb = Counter(a[i] for i in ids), Counter(b[i] for i in ids)
    pe = sum(ca[k] * cb[k] for k in ca) / len(ids) ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    key = {k["id"]: k for k in json.load(open(HERE / "analysis" / "support_audit_key.json"))}
    H = read(sys.argv[1])
    out = {"n_labelled": len(H)}
    for mode, pos in [("strict", {"direct"}), ("lenient", {"direct", "inference"})]:
        tp = fp = fn = tn = 0
        by_arm = {}
        for i, h in H.items():
            k, hum = key[i], h["est"] in pos
            v = k["verifier_accepted"]
            tp += v and hum; fp += v and not hum; fn += (not v) and hum; tn += (not v) and not hum
            a = by_arm.setdefault(k["arm"], Counter())
            a[("acc" if v else "rej", "sup" if hum else "unsup")] += 1
        out[mode] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "verifier_precision": tp / max(1, tp + fp), "verifier_recall": tp / max(1, tp + fn),
                     "specificity": tn / max(1, tn + fp), "agreement": (tp + tn) / len(H),
                     "by_arm": {a: {f"{x}_{y}": c for (x, y), c in v.items()} for a, v in by_arm.items()}}
    out["same_study_by_arm"] = {a: dict(Counter(h["same"] for i, h in H.items() if key[i]["arm"] == a))
                                for a in ("gold", "none", "swap")}
    out["human_est_by_arm_verdict"] = {f"{a}/{'acc' if v else 'rej'}":
                                       dict(Counter(h["est"] for i, h in H.items()
                                                    if key[i]["arm"] == a and key[i]["verifier_accepted"] == v))
                                       for a in ("gold", "none", "swap") for v in (True, False)}
    own = [(h["own"], key[i]["gold"]) for i, h in H.items() if h["own"] not in ("", "cant")]
    out["human_own_answer_matches_label"] = {"n": len(own), "acc": sum(a == b for a, b in own) / max(1, len(own))}
    if H and "prefilled" in next(iter(H.values())):
        pf = [h for h in H.values() if h["prefilled"] == "1"]
        pre = json.load(open(HERE.parent / "audit" / "prelabels.json"))
        sc = [i for i, h in H.items() if h["prefilled"] == "0"]
        out["review"] = {"n_prefilled": len(pf), "n_changed": sum(h["changed"] == "1" for h in pf),
                         "est_changed": sum(h["est"] != h["pre_est"] for h in pf),
                         "scratch_n": len(sc),
                         "scratch_est_agree_with_model": sum(H[i]["est"] == pre[i]["est"] for i in sc) / max(1, len(sc)),
                         "prefilled_est_agree_with_model": sum(h["est"] == h["pre_est"] for h in pf) / max(1, len(pf))}
    if len(sys.argv) > 2:
        H2 = read(sys.argv[2])
        out["kappa_est"] = kappa({i: h["est"] for i, h in H.items()}, {i: h["est"] for i, h in H2.items()})
        out["kappa_same"] = kappa({i: h["same"] for i, h in H.items()}, {i: h["same"] for i, h in H2.items()})
    (HERE / "analysis" / "support_audit_scores.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
