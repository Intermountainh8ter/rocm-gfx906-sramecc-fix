#!/bin/bash
set -x
export ROCM_PATH=/opt/rocm-7.2.3
export PATH=/opt/rocm-7.2.3/bin:/usr/bin:$PATH
cd /home/ammo/rocm-build/rocBLAS
/usr/bin/python3.12 ./rmake.py \
  -a "gfx906:xnack-" \
  -t /home/ammo/rocm-build/Tensile \
  --no-msgpack \
  --no_hipblaslt \
  -j 56 \
  --cmake-darg CMAKE_INSTALL_PREFIX=/home/ammo/local/rocm-gfx906
echo "RMAKE_EXIT=$?"
