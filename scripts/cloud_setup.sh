#!/usr/bin/env bash
# Validate an existing CUDA environment before benchmarking the cloud profiles.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pip install -r requirements.txt
python3 - <<'PY'
import torch
import triton
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Check the driver and the installed PyTorch build.")
gpu = torch.cuda.get_device_properties(0)
print(f"{gpu.name} ({gpu.total_memory / 2**30:.1f} GiB)")
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, Triton {triton.__version__}")
PY

python3 -m pytest tests/test_cloud.py tests/test_fused.py -q
if [[ "${STEP2_SETUP_D1_ONLY:-0}" == "1" ]]; then
    python3 scripts/bench_d1_cloud.py --sweep-fused
else
    python3 -m pytest tests/test_ow.py tests/test_ow_frame.py -q
    python3 scripts/bench_ow_tiles.py
fi
