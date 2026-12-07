"""Support audit (post hoc): verifier verdicts vs one author's model-assisted labels. Writes \\Aud macros + table."""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "paper_influence" / "figs"
csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "audit" / "labels" / "support_audit_review_PKM.csv"
R = {r["id"]: r for r in csv.DictReader(open(csv_path))}
K = json.load(open(HERE / "analysis" / "support_audit_key.json"))
pre = json.load(open(HERE.parent / "audit" / "prelabels.json"))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


M = {}
def pct(x):
    return f"{100 * x:.0f}"

for mode, ok in (("Strict", {"direct"}), ("Len", {"direct", "inference"})):
    tp = sum(k["verifier_accepted"] and R[k["id"]]["est"] in ok for k in K)
    fp = sum(k["verifier_accepted"] and R[k["id"]]["est"] not in ok for k in K)
    fn = sum(not k["verifier_accepted"] and R[k["id"]]["est"] in ok for k in K)
    tn = sum(not k["verifier_accepted"] and R[k["id"]]["est"] not in ok for k in K)
    for name, (a, b) in {"Prec": (tp, tp + fp), "Rec": (tp, tp + fn), "Spec": (tn, tn + fp)}.items():
        lo, hi = wilson(a, b)
        M[f"Aud{mode}{name}"] = pct(a / b)
        M[f"Aud{mode}{name}CI"] = f"[{pct(lo)}, {pct(hi)}]"

rows = []
for arm, lab in (("gold", "Source"), ("none", "None"), ("swap", "Different-label")):
    for acc in (True, False):
        S = [k for k in K if k["arm"] == arm and k["verifier_accepted"] == acc]
        c = Counter(R[k["id"]]["est"] for k in S)
        same = sum(R[k["id"]]["same"] == "same" for k in S)
        rows.append(f"{lab} & {'accept' if acc else 'reject'} & {len(S)} & {c['direct']} & {c['inference']} & {c['insufficient']} & {c['contradicts']} & {same} \\\\")
        key = f"Aud{lab.replace('-', '').replace(' ', '')}{'Acc' if acc else 'Rej'}"
        M[key + "N"], M[key + "Direct"], M[key + "Inf"], M[key + "Insuf"] = len(S), c["direct"], c["inference"], c["insufficient"]

G = [k for k in K if k["arm"] == "gold"]
wrong = [k for k in G if k["naive"] != k["gold"]]
M["AudGoldWrongN"] = len(wrong)
M["AudGoldWrongDirect"] = sum(R[k["id"]]["est"] == "direct" for k in wrong)
own = [k for k in G if R[k["id"]]["own"] != "cant"]
M["AudOwnN"] = len(own)
M["AudOwnAgree"] = pct(sum(R[k["id"]]["own"] == k["gold"] for k in own) / len(own))

pf = [r for r in R.values() if r["prefilled"] == "1"]
sc = [i for i, r in R.items() if r["prefilled"] == "0"]
M["AudN"] = len(R)
M["AudPrefN"], M["AudScratchN"] = len(pf), len(sc)
M["AudChanged"] = sum(r["changed"] == "1" for r in pf)
M["AudEstChanged"] = sum(r["est"] != r["pre_est"] for r in pf)
M["AudPrefEstAgree"] = pct(sum(r["est"] == r["pre_est"] for r in pf) / len(pf))
M["AudScratchEstAgree"] = pct(sum(R[i]["est"] == pre[i]["est"] for i in sc) / len(sc))
strict = lambda e: e == "direct"
M["AudScratchStrictAgree"] = pct(sum(strict(R[i]["est"]) == strict(pre[i]["est"]) for i in sc) / len(sc))
M["AudScratchStrictKappa"] = f"{kappa([strict(R[i]['est']) for i in sc], [strict(pre[i]['est']) for i in sc]):.2f}"

Kd = {k["id"]: k for k in K}
M["AudScratchHumanVer"] = sum(Kd[i]["verifier_accepted"] == strict(R[i]["est"]) for i in sc)
M["AudScratchModelVer"] = sum(Kd[i]["verifier_accepted"] == strict(pre[i]["est"]) for i in sc)
M["AudScratchSource"] = sum(Kd[i]["arm"] == "gold" for i in sc)
(FIG / "macros_audit.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}\\xspace}}\n" for k, v in M.items()))
(FIG / "table_audit.tex").write_text(
    "\\begin{tabular}{llrrrrrr}\n\\toprule\nArm & Verifier & $n$ & Direct & Infer. & Insuff. & Contra. & Same study \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
json.dump(M, open(HERE / "analysis" / "support_audit_summary.json", "w"), indent=1)
print(json.dumps(M, indent=1))
