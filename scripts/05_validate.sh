#!/bin/bash
# Compile and run the validation suite against the rebuilt libraries.
# Exits non-zero if any check fails.
set -euo pipefail
. "$(dirname "$0")/00_env.sh"

V="$(dirname "$0")/../validation"
OUT="${TMPDIR:-/tmp}/gfx906-validate"
mkdir -p "$OUT"
export LD_LIBRARY_PATH="$PREFIX/lib:$ROCM_PATH/lib:$ROCM_PATH/lib/llvm/lib"

HIPCC="$ROCM_PATH/bin/hipcc"
INC="-I$PREFIX/include -I$PREFIX/include/rocalution"
LIB="-L$PREFIX/lib"

echo "== 1/4 HIP hello (raw device sanity)"
"$HIPCC" -O2 "$V/hip_hello.cpp" -o "$OUT/hip_hello"
"$OUT/hip_hello"

echo "== 2/4 rocBLAS ddot (the kernel launch that segfaults on stock libs)"
"$HIPCC" -O2 "$V/rocblas_ddot.cpp" -o "$OUT/rocblas_ddot" $INC $LIB -lrocblas
"$OUT/rocblas_ddot"

echo "== 3/4 rocBLAS+rocSPARSE handle creation"
"$HIPCC" -O2 "$V/handles.cpp" -o "$OUT/handles" $INC $LIB -lrocblas -lrocsparse
"$OUT/handles"

echo "== 4/4 rocALUTION GPU CG solve (end-to-end, checks convergence)"
"$HIPCC" -O2 "$V/roc_solve.cpp" -o "$OUT/roc_solve" $INC $LIB -lrocalution -lrocalution_hip
if [ ! -f "$OUT/s50_A.mtx" ]; then
  # Use a python that actually has numpy/scipy. A Homebrew/pyenv python3 earlier
  # on PATH often does not, which fails this step for reasons unrelated to the GPU.
  PY="${PYTHON:-}"
  if [ -z "$PY" ]; then
    for c in python3 /usr/bin/python3; do
      if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import numpy, scipy' 2>/dev/null; then PY="$c"; break; fi
    done
  fi
  if [ -z "$PY" ]; then
    echo "!! no python3 with numpy+scipy found; skipping step 4 (set PYTHON=/path/to/python3)" >&2
    echo "== steps 1-3 PASSED (the segfault fix itself is proven by step 2)."
    exit 0
  fi
  "$PY" "$V/gen_matrix.py" 50 "$OUT/s50"   # also prints a CPU reference solve
fi
"$OUT/roc_solve" "$OUT/s50_A.mtx" gpu jacobi

echo
echo "== ALL CHECKS PASSED. The rebuilt libraries work on this GPU."
echo "== Use them by exporting:"
echo "   LD_LIBRARY_PATH=$PREFIX/lib:$ROCM_PATH/lib:$ROCM_PATH/lib/llvm/lib"
