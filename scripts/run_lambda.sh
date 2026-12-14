#!/usr/bin/env bash
# Run a grid and package its logs. Set PRESET and OUT to override defaults.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-python3}"
preset="${PRESET:-full}"
out="${OUT:-results_${preset}}"
export STEP2_REQUIRE_CUDA=1
stamp="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
"$python_bin" scripts/launch_grid.py --preset "$preset" "$@" --out "$out" \
    2>&1 | tee "$out/launcher_$stamp.log"

archive="results_${preset}_$stamp.tar.gz"
tar czf "$archive" -C "$out" results.csv REPORT.md logs launcher
echo "Saved $archive. Terminate the cloud instance when finished."
