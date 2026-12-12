#!/usr/bin/env bash
# Run the same checks locally and in CI without modifying either environment.
set -euo pipefail
cd "$(dirname "$0")/.."
uv lock --check --offline
uv lock --check --offline --project tools/lerobot
run_toolkit() {
    uv run --frozen --no-sync "$@"
}
run_toolkit ruff check .
run_toolkit ruff format --check .
run_toolkit ty check .
run_toolkit ty check --project tools/lerobot --python tools/lerobot/.venv tools/lerobot
run_toolkit python scripts/generate_fixed_neck.py --check
run_toolkit python scripts/generate_standard_dataflows.py --check
run_toolkit python -m pytest -q
uv run --project tools/lerobot --frozen --no-sync --offline python -m pytest -q tools/lerobot/tests
