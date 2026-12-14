#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

mode="${1:-full}"
case "$mode" in
    smoke) states=3; perturbations=2 ;;
    full) states=32; perturbations=64 ;;
    *) printf 'Usage: bash examples/run_manifold_vps.sh [smoke|full]\n' >&2; exit 2 ;;
esac

export WANDB_MODE=disabled
# The locked egl-probe dependency uses a CMake policy older than CMake 4 supports.
export CMAKE_POLICY_VERSION_MINIMUM="${CMAKE_POLICY_VERSION_MINIMUM:-3.5}"
uv sync --frozen
source "${UV_PROJECT_ENVIRONMENT:-.venv}/bin/activate"

device="${MANIFOLD_DEVICE:-cuda}"
if [[ "$device" == cuda ]]; then
    python -c 'import torch; torch.cuda.init(); print(torch.cuda.get_device_name(0), flush=True)'
fi

results_root="${MANIFOLD_RESULTS_DIR:-outputs/manifold}"
mkdir -p -- "$results_root"
results_root="$(cd -- "$results_root" && pwd -P)"
output="$(mktemp -d "$results_root/tool-hang-${mode}-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
printf 'Writing result files and log to %s\n' "$output"

python -u -m examples.eval_manifold tool-hang \
    --device "$device" --states "$states" --perturbations "$perturbations" \
    --neighbors 5 --noise-std 0.05 --output "$output" 2>&1 | tee "$output/run.log"

archive="$output.tar.gz"
temporary_archive="$archive.tmp"
trap 'rm -f -- "$temporary_archive"' EXIT
COPYFILE_DISABLE=1 LC_ALL=C tar -czf "$temporary_archive" -C "$results_root" "${output##*/}"
mv -- "$temporary_archive" "$archive"
printf 'Downloadable result archive %s\n' "$archive"
