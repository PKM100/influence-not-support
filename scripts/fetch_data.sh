#!/bin/bash
# Fetch the public data into data/. The analyses need only pubmedqa_labeled.json;
# rerunning experiments also needs the MedRAG textbook index (~500 MB, 10-30 min on CPU).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
curl -fsSL -o data/mirage_benchmark.json https://raw.githubusercontent.com/Teddy-XiongGZ/MIRAGE/main/benchmark.json
curl -fsSL -o data/pubmedqa_labeled.json https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json
if [ "${1:-}" = "--index" ]; then python scripts/download_index.py --data-dir data; fi
