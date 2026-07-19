#!/bin/bash
# Build rocBLAS for the exact gfx906 ISA variant, user-local install.
# Longest step by far (Tensile kernel generation): expect 1-3 hours.
set -euo pipefail
. "$(dirname "$0")/00_env.sh"

cd "$SRC_DIR/rocBLAS"
python3 ./rmake.py \
  -a "$GPU_TARGET" \
  -t "$SRC_DIR/Tensile" \
  --no-msgpack \
  --no_hipblaslt \
  -j "$JOBS" \
  --cmake-darg CMAKE_INSTALL_PREFIX="$PREFIX"
echo "== rocBLAS installed to $PREFIX"
