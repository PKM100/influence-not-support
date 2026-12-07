#!/usr/bin/env bash
# E10 (paper 3): E8 at n=500 with a third arm. gold = source abstract in pool; nogold = abstract removed;
# swap = abstract replaced by a similar study that reached a different conclusion. Tagged files keep the
# n=150 MUG-Serve results frozen. Resumable; waits out Copilot rate limits between passes.
set -u
cd "$(dirname "$0")"
export PYTHONPATH=../backend
PY=../backend/.venv/bin/python
N=${N:-500}
wait_limit() {
  while :; do
    ra=$(curl -s -D - -o /dev/null https://api.githubcopilot.com/chat/completions \
      -H "Authorization: Bearer $(gh auth token)" -H "Copilot-Integration-Id: vscode-chat" \
      -H "Editor-Version: vscode/1.95.0" -H "Content-Type: application/json" \
      -d "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2}" \
      | awk 'tolower($1)=="retry-after:"{print $2+0}')
    [ -z "$ra" ] && return
    echo "$(date +%T) $1 rate-limited; sleeping $((ra + 60))s"; sleep $((ra + 60))
  done
}
run() { echo "=== $(date +%T) $*"; $PY run_eval.py "$@" --tag e10 --n "$N" --seed 1 --n-distract 16 --concurrency 2 2>&1 | grep -vi warn; }
for pass in 1 2 3 4; do
  for arm in "" "--no-gold" "--swap-gold"; do
    g=naive,flip; [ -z "$arm" ] && g=closed_book,naive,flip
    wait_limit gpt-4o-mini
    run scale --dataset pubmedqa $arm --gates $g
    wait_limit gpt-4.1
    run cascade --dataset pubmedqa --model gpt-4.1 --scout gpt-4o-mini $arm --gates $g
  done
done
echo "=== E10 DONE $(date +%T)"
