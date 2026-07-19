# Shared configuration for the gfx906 sramecc- rebuild. Source this first,
# or override any variable in your environment before running the build scripts.

# Where the system ROCm lives (compiler, HIP runtime, headers).
# The rebuild uses this toolchain; it only replaces the math libraries.
export ROCM_PATH="${ROCM_PATH:-/opt/rocm-7.2.3}"

# ROCm release tag to build. Must match the major.minor of your system ROCm
# closely enough that the compiler/runtime accept it (7.2.x tested).
export ROCM_TAG="${ROCM_TAG:-rocm-7.2.3}"

# GPU target ISA. The whole point of this repo: build for the exact feature
# string your card reports (see README, "Finding your ISA string").
# Vega 20 with ECC disabled reports gfx906:sramecc-:xnack- ; the build target
# accepted by the library CMake is the xnack suffix form below.
export GPU_TARGET="${GPU_TARGET:-gfx906:xnack-}"

# Where sources get cloned and built (needs ~2.5 GB free).
export SRC_DIR="${SRC_DIR:-$HOME/rocm-build}"

# User-local install prefix for the rebuilt libraries (no root needed).
export PREFIX="${PREFIX:-$HOME/local/rocm-gfx906}"

# Parallel build jobs.
export JOBS="${JOBS:-$(nproc)}"

export PATH="$ROCM_PATH/bin:$PATH"
