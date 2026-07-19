#!/bin/bash
# Build rocALUTION against the freshly-built rocBLAS + rocSPARSE.
set -euo pipefail
. "$(dirname "$0")/00_env.sh"
export CMAKE_PREFIX_PATH="$PREFIX:$ROCM_PATH"

cd "$SRC_DIR/rocALUTION"
python3 ./rmake.py \
  -a "$GPU_TARGET" \
  --cmake-darg CMAKE_INSTALL_PREFIX="$PREFIX" \
  --cmake-darg rocblas_DIR="$PREFIX/lib/cmake/rocblas" \
  --cmake-darg rocsparse_DIR="$PREFIX/lib/cmake/rocsparse"
echo "== rocALUTION installed to $PREFIX"
