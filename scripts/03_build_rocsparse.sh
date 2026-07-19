#!/bin/bash
# Build rocSPARSE against the freshly-built rocBLAS.
set -euo pipefail
. "$(dirname "$0")/00_env.sh"
export CMAKE_PREFIX_PATH="$PREFIX:$ROCM_PATH"

cd "$SRC_DIR/rocSPARSE"
python3 ./rmake.py \
  -a "$GPU_TARGET" \
  --cmake-darg CMAKE_INSTALL_PREFIX="$PREFIX" \
  --cmake-darg rocblas_DIR="$PREFIX/lib/cmake/rocblas"
echo "== rocSPARSE installed to $PREFIX"
