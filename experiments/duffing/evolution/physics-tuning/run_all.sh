#!/usr/bin/env bash
# Development stages of the physics tuning study, up to the freeze. Every step resumes from its own files.
# It stops at the freeze: the final test (final_test.py) runs only after a person has read protocol.json.
set -euo pipefail
cd "$(dirname "$0")"
WORKERS="${WORKERS:-$(nproc)}"

echo "=== $(date -u +%FT%TZ) inputs"
python -B inputs.py "$WORKERS"

echo "=== $(date -u +%FT%TZ) tuning"
python -B tune.py --workers "$WORKERS" 2>&1 | tee -a tune.log

sha=$(sha256sum protocol.json | cut -d' ' -f1)
echo "=== $(date -u +%FT%TZ) frozen; protocol.json sha256 $sha"
echo "Stopping here. Read protocol.json, then run: python -B final_test.py --confirm $sha"
