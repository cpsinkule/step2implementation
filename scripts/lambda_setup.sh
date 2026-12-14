#!/usr/bin/env bash
# Check a GPU instance and run a short signed-area grid.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-python3}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
"$python_bin" -m pip install -r requirements.txt
"$python_bin" -m pytest -q

# Keep the smoke logs separate from previous runs and checkpoints.
smoke_dir=$(mktemp -d results_smoke_XXXXXXXX)
STEP2_REQUIRE_CUDA=1 "$python_bin" scripts/launch_grid.py --smoke --gpus 0 --out "$smoke_dir"
