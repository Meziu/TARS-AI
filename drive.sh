#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -f actor_bc.pt ]]; then
    echo "Error: actor_bc.pt not found. Run train.sh first." >&2
    exit 1
fi

if [[ ! -f actor_scaler.pkl ]]; then
    echo "Error: actor_scaler.pkl not found. Run train.sh first." >&2
    exit 1
fi

echo "=== Starting BC driver ==="
python3.11 drive_bc.py "$@"
