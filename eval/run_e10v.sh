#!/usr/bin/env bash
# E10 verifier replays (Sonnet): admitted flip answers and every gpt-4.1 naive answer, across all three arms.
# Follows run_e10.sh: replays whatever rows exist, sleeps, repeats; one final pass after E10 finishes.
set -u
cd "$(dirname "$0")"
export PYTHONPATH=../backend
PY=../backend/.venv/bin/python
rep() { for t in flip naive; do echo "=== $(date +%T) replay $t"; $PY replay_verifier.py --tag e10 --n 500 --target $t --concurrency 3 2>&1 | grep -vi warn | tail -2; done; }
while ! grep -q "E10 DONE" results/e10.log 2>/dev/null; do rep; sleep 1200; done
rep; rep
echo "=== E10V DONE $(date +%T)"
