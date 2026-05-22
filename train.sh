#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Training behavioural cloning policy ==="
python3.11 neural_policy.py "$@"
echo "=== Training complete ==="
