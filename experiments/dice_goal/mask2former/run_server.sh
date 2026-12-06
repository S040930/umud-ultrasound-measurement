#!/usr/bin/env bash
set -u
cd "${1:?provide experiment root}"
export OMP_NUM_THREADS=4
for task in apo fasc; do
  echo "starting $task $(date -Is)" | tee -a run-status.log
  venv310/bin/python -u experiments/dice_goal/mask2former/train.py \
    --root "$HOME" --manifest analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv \
    --baseline-dir experiments/dice_goal/results --model-dir pretrained \
    --task "$task" --batch 4 --out "runs/${task}_full_b4" > "${task}_full.log" 2>&1
  code=$?
  echo "finished $task exit=$code $(date -Is)" | tee -a run-status.log
done
