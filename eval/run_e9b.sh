#!/bin/bash
# E9 controls: same-family gpt-4.1 verifier on flip admissions, and Sonnet verifying every gpt-4.1 naive answer.
cd "$(dirname "$0")"
export PYTHONPATH=../backend
PY=../backend/.venv/bin/python
( for i in 1 2 3; do caffeinate -i $PY replay_verifier.py --target naive --verifier claude-sonnet-5.5; done ) > results/e9b_naive.log 2>&1 &
for i in 1 2 3; do caffeinate -i $PY replay_verifier.py --verifier gpt-4.1 --concurrency 2; done > results/e9b_g41.log 2>&1
wait
echo "=== E9B DONE $(date +%T)"
