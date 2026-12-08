# Influence Is Not Support

Code, per-question logs and the pre-registered analysis plan for the paper
**"Influence Is Not Support: Detect Disagreement, Verify Support in Retrieval-Gated Medical QA"**
(Prashanth Kumar Murali, 2026).

Counterfactual retrieval gates admit evidence when it changes the model's answer. This
repository shows that this signal measures *influence*, not *support*. It contains everything
needed to rerun or re-analyse the experiments E8–E11 and the manual support audit.

Companion work: MUG (Marginal-Utility Gating), the method this paper evaluates: [paper (arXiv:2612.09200)](https://arxiv.org/abs/2612.09200), [code](https://github.com/PKM100/mug).

## Contents

| Path | What it is |
|---|---|
| `PREREG.md` | Pre-registered plan for the E10 confirmatory test |
| `backend/mug/` | Gates, support verifier, LLM client and retrieval (`gates.py`, `audit.py`, `pipeline.py`) |
| `eval/run_e8.sh` … `run_e11.sh` | Experiment runners. `run_eval.py` is the shared harness |
| `eval/analyze_e10.py`, `analyze_e11.py`, `analyze_support_audit.py` | Analyses behind the paper's tables |
| `eval/results/` | Per-question JSONL logs for every arm (gold / none / swap / counterfactual) |
| `eval/results/verifier/` | Verifier replays |
| `eval/analysis/` | Summary JSON used for the tables, and the support-audit key and scores |
| `audit/` | Blinded support-audit items, model pre-labels and the author's labels |
| `scripts/fetch_data.sh` | Downloads PubMedQA/MedQA (and, with `--index`, the textbook index) into `data/` |
| `scripts/download_index.py` | Rebuilds the MedRAG textbook retrieval index |

## Reproduce

```bash
cd backend && python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q                      # unit tests
cd .. && scripts/fetch_data.sh           # PubMedQA labelled set into data/
backend/.venv/bin/python eval/analyze_e10.py   # re-analyse from the released logs (no API calls)
backend/.venv/bin/python eval/analyze_e11.py
backend/.venv/bin/python eval/analyze_support_audit.py
```

The analyses write the paper's tables and macros to `paper_influence/figs/`. They match the published versions exactly.

To rerun the experiments, run `scripts/fetch_data.sh --index`, then run
`eval/run_e10.sh` (or the E8, E9b and E11 runners). These calls cost API money.

## Pre-registration

The plan was committed on 2026-11-14 at 01:16 PST in the development repository (commit
`786a669`), while E10 was running and before any confirmatory result was computed.
`PREREG.md` here is that file, unchanged. The development history itself is not public.

## License

MIT. PubMedQA and MedQA are MIT-licensed. The MedRAG textbooks are for research use.
This is a research artifact and must not be used for clinical decisions.
