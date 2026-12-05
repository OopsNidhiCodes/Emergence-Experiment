#!/bin/bash
M=Qwen/Qwen3-1.7B-Base
OUT=raw_outputs_mac.jsonl
python benchmark_extra.py || exit 1
git status --short data/tasks.json
for T in tree mchain; do
  echo "=== $T 3-shot: $(date) ==="
  python inference.py --model $M --shots 3 --tasks data/tasks_$T.json --out $OUT --overwrite || echo "FAILED $T"
done
echo "=== main 3-shot: $(date) ==="
python inference.py --model $M --shots 3 --out $OUT --overwrite || echo "FAILED main"
echo "=== scoring + analysis: $(date) ==="
python scoring.py && python analysis_extra.py --shots 3
echo "=== ALL DONE: $(date) ==="
