#!/bin/bash
# Clone the four source trees at the matching ROCm release tag.
set -euo pipefail
. "$(dirname "$0")/00_env.sh"

mkdir -p "$SRC_DIR"
cd "$SRC_DIR"

clone() {
  local repo="$1"
  if [ -d "$repo" ]; then
    echo "== $repo already present, skipping clone"
  else
    git clone --depth 1 --branch "$ROCM_TAG" "https://github.com/ROCm/$repo.git"
  fi
}

clone rocBLAS
clone rocSPARSE
clone rocALUTION
# Tensile is rocBLAS's kernel generator; rocBLAS's rmake can fetch it itself,
# but pinning a local copy keeps the build reproducible and offline-friendly.
if [ ! -d Tensile ]; then
  git clone --depth 1 --branch "$ROCM_TAG" https://github.com/ROCm/Tensile.git \
    || git clone https://github.com/ROCm/Tensile.git   # fall back if the tag is absent
fi

echo "== sources ready under $SRC_DIR"
