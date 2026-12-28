#!/bin/sh
# Train a list of experiments one after another:  scripts/train_queue.sh name:steps ...
# A run that already has a model is skipped, so the queue can be restarted after an interruption.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
for job in "$@"; do
  name=${job%:*} steps=${job#*:}
  [ -f "runs/$name/model.zip" ] && { echo "skip $name"; continue; }
  echo "$(date '+%H:%M') start $name ($steps steps)"
  .venv/bin/python -m venom.rl.train "$name" --steps "$steps" --envs "${ENVS:-8}" > "runs/$name.log" 2>&1 \
    && echo "$(date '+%H:%M') done  $name" || echo "$(date '+%H:%M') FAILED $name (runs/$name.log)"
done
