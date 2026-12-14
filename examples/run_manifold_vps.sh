#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

case "${1:-full}" in
    smoke) states=3; perturbations=2; output=outputs/manifold/tool-hang-smoke ;;
    full) states=32; perturbations=64; output=outputs/manifold/tool-hang ;;
    *) printf 'Usage: bash examples/run_manifold_vps.sh [smoke|full]\n' >&2; exit 2 ;;
esac

# The locked egl-probe dependency uses a CMake policy older than CMake 4 supports.
export CMAKE_POLICY_VERSION_MINIMUM="${CMAKE_POLICY_VERSION_MINIMUM:-3.5}"
uv sync --frozen
source "${UV_PROJECT_ENVIRONMENT:-.venv}/bin/activate"

device="${MANIFOLD_DEVICE:-cuda}"
if [[ "$device" == cuda ]]; then
    python -c 'import torch; torch.cuda.init(); print(torch.cuda.get_device_name(0), flush=True)'
fi

exec python -u -m examples.eval_manifold tool-hang \
    --device "$device" --states "$states" --perturbations "$perturbations" \
    --neighbors 5 --noise-std 0.05 --output "$output"
