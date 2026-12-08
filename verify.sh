#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_exe="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "${1:-}" in
  --cpu) export NQ_TEST_GPU=0 ;;
  "")
    compiler="${HIPCC:-${ROCM_PATH:-/opt/rocm}/bin/hipcc}"
    bash kernels/build.sh
    "$compiler" --offload-arch=gfx1200 -x hip -std=c++17 -O2 tests/gpu_test.cpp -o build/gpu_test
    build/gpu_test
    export NQ_TEST_GPU=1
    ;;
  *) echo 'Usage: bash verify.sh [--cpu]' >&2; exit 2 ;;
esac
"$python_exe" -m unittest discover -s tests -p 'test_*.py' -v
