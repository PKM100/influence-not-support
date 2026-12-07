#!/usr/bin/env bash
# E11 (paper 3, POST HOC secondary experiment) on items 151-350 of the E10 shuffle (--start 150 --n 200).
#   cf        = source abstract minimally edited by claude-sonnet-5.5 to support a different answer (make_cf.py,
#               validated by gpt-4o-mini; cached in results/cf_abstracts.jsonl)
#   samelabel = most similar other abstract with the SAME final_decision (control for "wrong study")
# Then: Sonnet verifier on the new arms' naive answers, gpt-4.1 as its own verifier on all five arms, and the
# single-pass quote-and-answer baseline on all five arms. Closed-book answers come from the E10 gold run.
# Never writes to *_e10* files. Resumable; waits out Copilot rate limits between steps. Analyse with analyze_e11.py.
set -u
cd "$(dirname "$0")"
export PYTHONPATH=../backend
PY=../backend/.venv/bin/python
START=${START:-150}
N=${N:-200}
SL="--start $START --n $N"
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
say() { echo "=== $(date +%T) $*"; }
q() { "$@" 2>&1 | grep -vi warn; }
run() { say run_eval "$@"; q $PY run_eval.py "$@" --tag e11 $SL --seed 1 --n-distract 16 --concurrency 2; }
for pass in 1 2 3 4; do
  say "pass $pass"
  wait_limit claude-sonnet-5.5
  wait_limit gpt-4o-mini
  say make_cf; q $PY make_cf.py $SL
  for arm in --samelabel-gold --cf-gold; do
    wait_limit gpt-4o-mini
    run scale --dataset pubmedqa $arm --gates naive,flip
    wait_limit gpt-4.1
    run cascade --dataset pubmedqa --model gpt-4.1 --scout gpt-4o-mini $arm --gates naive,flip
  done
  wait_limit claude-sonnet-5.5
  say "verify naive (Sonnet, new arms)"
  q $PY replay_verifier.py --target naive --tag e11 --arms _cf,_samelabel $SL
  wait_limit gpt-4.1
  say "verify naive (gpt-4.1 self, E10 arms -> e10sub)"
  q $PY replay_verifier.py --target naive --verifier gpt-4.1 --tag e10 --out-tag e10sub $SL
  say "verify naive (gpt-4.1 self, new arms)"
  q $PY replay_verifier.py --target naive --verifier gpt-4.1 --tag e11 --arms _cf,_samelabel $SL
  wait_limit gpt-4.1
  say "quote-and-answer baseline"; q $PY quote_baseline.py --tag e11 $SL
done
say "E11 DONE"
echo "E11 DONE"
