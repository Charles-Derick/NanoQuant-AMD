#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
mkdir -p build
"${HIPCC:-${ROCM_PATH:-/opt/rocm}/bin/hipcc}" --offload-arch=gfx1200 -O3 -std=c++17 -shared -fPIC \
  -o build/libnanoquant_amd.so kernels/packed_linear.hip
