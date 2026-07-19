#!/bin/bash
set -x
export ROCM_PATH=/opt/rocm-7.2.3
export PATH=/opt/rocm-7.2.3/bin:/usr/bin:$PATH
export CMAKE_PREFIX_PATH=/home/ammo/local/rocm-gfx906:/opt/rocm-7.2.3
cd /home/ammo/rocm-build/rocALUTION
/usr/bin/python3.12 ./rmake.py \
  -a "gfx906:xnack-" \
  --cmake-darg CMAKE_INSTALL_PREFIX=/home/ammo/local/rocm-gfx906 \
  --cmake-darg rocblas_DIR=/home/ammo/local/rocm-gfx906/lib/cmake/rocblas \
  --cmake-darg rocsparse_DIR=/home/ammo/local/rocm-gfx906/lib/cmake/rocsparse
echo "RMAKE_EXIT=$?"
