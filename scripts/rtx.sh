#!/bin/sh
# Sync with the GPU PC (ssh host "rtx"). Code goes by git; data and runs go by rsync.
#   scripts/rtx.sh code   pull the pushed commits of the current branch on the PC
#   scripts/rtx.sh push   copy data/ Mac -> PC
#   scripts/rtx.sh pull   copy runs/ PC -> Mac
# Nothing is ever deleted on either side.
set -eu
cd "$(dirname "$0")/.."
REMOTE=Venom    # relative to the home folder on the PC

case "${1:-}" in
  code)
    branch=$(git branch --show-current)
    ssh rtx "cd $REMOTE && git fetch origin && git switch '$branch' && git pull --ff-only" ;;
  push)
    mkdir -p data
    rsync -az --partial --progress data/ "rtx:$REMOTE/data/" ;;
  pull)
    mkdir -p runs
    rsync -az --partial --progress "rtx:$REMOTE/runs/" runs/ ;;
  *)
    sed -n '2,6p' "$0"; exit 1 ;;
esac
