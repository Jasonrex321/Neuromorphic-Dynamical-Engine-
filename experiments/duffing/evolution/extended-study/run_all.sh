#!/usr/bin/env bash
# Overnight driver: finish (or resume) the scaled search and run the extended study up to the freeze.
# It stops there: the final test runs only after a person has read protocol.json.
# Every step resumes from its own log, so rerunning this script after a restart continues the work.
set -euo pipefail
cd "$(dirname "$0")"
EVO=..
while pgrep -f "search.py --workers" >/dev/null; do sleep 30; done
if [ ! -f "$EVO/scaled-search/protocol.json" ]; then
  echo "=== scaled search (resume) $(date -u)"
  (cd "$EVO/scaled-search" && python3 -B search.py --workers 4 --popsize 4 --generations 35 --screen-epochs 6 \
      --promote 24 --promote-seeds 4 --final-epochs 14 >> search.log 2>&1)
fi
[ -f data/pool_wide_high.npz ] || { echo "=== data $(date -u)"; python3 -B data.py 4 >> data.log 2>&1; }
if [ ! -f protocol.json ]; then
  echo "=== extended experiments $(date -u)"
  python3 -B experiments.py --workers 4 >> experiments.log 2>&1
fi
echo "=== frozen $(date -u); protocol.json sha256 $(sha256sum protocol.json | cut -d' ' -f1)"
echo "Stopping here. Read protocol.json, then run: python3 -B final_test.py --confirm <sha256> >> final_test.log 2>&1"
