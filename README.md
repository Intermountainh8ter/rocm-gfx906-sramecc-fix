# ROCm math libraries rebuilt for gfx906 `sramecc-` (Radeon Pro Vega II / MI50 / Radeon VII)

**The problem:** on some gfx906 cards, every prebuilt ROCm math library —
rocBLAS, rocSPARSE, rocALUTION, and everything layered on them (hipBLAS,
hipSPARSE, PyTorch sparse ops, PETSc-HIP, …) — **segfaults the instant any
GPU kernel launches**, even though `rocminfo`/`rocm-smi` show the GPU as
perfectly healthy and raw HIP kernels you compile yourself run fine.

**The cause:** these cards report the ISA feature string
`gfx906:sramecc-:xnack-` (SRAM ECC *disabled*). The prebuilt library binaries
in recent ROCm releases carry GPU code objects only for the other gfx906
feature variant (`sramecc+`, the typical datacenter MI50/MI60 configuration).
When the HIP runtime can't find a matching code object it **segfaults instead
of returning an error**, which makes this miserable to diagnose:

```
# what you see
Segmentation fault (core dumped)

# what's actually happening (AMD_LOG_LEVEL=3 or the HIP loader log reveals it)
No compatible code objects found for: gfx906:sramecc-:xnack-
```

`HSA_OVERRIDE_GFX_VERSION` does **not** fix this — the mismatch is in the
sramecc feature flag, not the gfx version number.

**The fix (this repo):** rebuild the three foundational math libraries from
AMD's own MIT-licensed sources, targeted at the exact ISA your card reports,
into a user-local prefix — **no root required, system ROCm untouched**.
Everything above them (your own HIP code, rocALUTION solvers, anything you
point at the new prefix) then works.

Verified on: 2× Radeon Pro Vega II (Mac Pro 2019 running Linux), ROCm 7.2.3,
Ubuntu 24.04-based system. Should apply to any gfx906 card that reports
`sramecc-` — some MI50s, Radeon VII, and Vega II parts.

---

## Is this your problem? (2-minute check)

```bash
rocminfo | grep -o 'amdgcn-amd-amdhsa--gfx906[^ ]*' | head -1
```

If that prints `...gfx906:sramecc-:xnack-` **and** rocBLAS/rocSPARSE calls
segfault on kernel launch while plain HIP kernels work, this repo is for you.
If it prints `sramecc+`, your problem is something else.

## Option A — use the prebuilt release (fastest)

Grab the tarball from this repo's **Releases** page and unpack it:

```bash
mkdir -p ~/local
tar -xzf rocm-gfx906-sramecc--7.2.3.tar.gz -C ~/local   # creates ~/local/rocm-gfx906
```

Then put it ahead of the system libraries at runtime (the `llvm/lib` entry
supplies `libomp.so`, which rocALUTION's host backend needs):

```bash
export LD_LIBRARY_PATH=$HOME/local/rocm-gfx906/lib:/opt/rocm-7.2.3/lib:/opt/rocm-7.2.3/lib/llvm/lib
```

And validate (compiles + runs four checks, ends with a real GPU CG solve):

```bash
./scripts/05_validate.sh
```

The release binaries were built against ROCm 7.2.3. Other 7.x runtimes will
probably load them, but if you're on a different ROCm, prefer Option B.

## Option B — build from source (~2-4 hours, mostly rocBLAS)

Prerequisites: a working system ROCm (compiler + runtime, `/opt/rocm-*`),
git, cmake, python3 with pip (rocBLAS's Tensile pulls a few Python deps),
~2.5 GB free disk for sources, and python3 numpy+scipy if you want the
validation matrix generator. No root needed at any point.

```bash
# 0. Configure (edit scripts/00_env.sh or override via environment):
#    ROCM_PATH  - your system ROCm            (default /opt/rocm-7.2.3)
#    ROCM_TAG   - source tag to build         (default rocm-7.2.3)
#    GPU_TARGET - your card's ISA             (default gfx906:xnack-)
#    PREFIX     - install destination         (default ~/local/rocm-gfx906)

./scripts/01_clone.sh            # clone rocBLAS/rocSPARSE/rocALUTION/Tensile at the tag
./scripts/02_build_rocblas.sh    # the long one: Tensile kernel generation, 1-3 h
./scripts/03_build_rocsparse.sh  # ~20-40 min
./scripts/04_build_rocalution.sh # ~10-20 min
./scripts/05_validate.sh         # proves the segfault is gone, end to end
```

### Finding your ISA string

```bash
rocminfo | grep -A5 "^Agent" | grep amdgcn
```

Pass the variant (without the `sramecc` element — the build system derives it
from the `xnack` form, e.g. `gfx906:xnack-`) as `GPU_TARGET`. The key is
building **on the machine with the card installed** so the compiler targets
what the runtime will actually load.

### Build notes / gotchas

- **rocBLAS flags**: `--no-msgpack --no_hipblaslt` — hipBLASLt doesn't
  support gfx906 anyway, and msgpack kernel format caused issues; YAML logic
  files work fine. A local pinned Tensile clone keeps it reproducible.
- **Build order matters**: rocSPARSE links rocBLAS; rocALUTION links both.
  The scripts wire `rocblas_DIR`/`rocsparse_DIR` at the new prefix so cmake
  finds the rebuilt ones, not the broken system copies.
- **Runtime**: only `LD_LIBRARY_PATH` ordering selects the fixed libraries.
  Nothing is installed system-wide, so removing the fix is just deleting the
  prefix directory.

## Validation suite (`validation/`)

| File | What it proves |
|---|---|
| `hip_hello.cpp` | Raw HIP kernel launch works (baseline — this always worked) |
| `rocblas_ddot.cpp` | The exact minimal reproducer of the stock-library segfault |
| `handles.cpp` | rocBLAS + rocSPARSE handle creation (deceptive: succeeds even on broken libs — the crash is at first kernel launch, which is why `rocblas_ddot` is the real test) |
| `roc_min.cpp` | Minimal rocALUTION init |
| `spmv_test.cpp` | rocSPARSE SpMV host-vs-GPU correctness |
| `roc_solve.cpp` | Full rocALUTION preconditioned-CG solve, host or GPU backend |
| `cg_gpu.cpp` | Self-contained hand-written HIP CG + tuned OpenMP CPU CG benchmark pair (how the problem was originally diagnosed and benchmarked — needs no libraries beyond HIP itself) |
| `gen_matrix.py` | 3D Laplacian Matrix Market generator + scipy reference solve |

## Measured results (2× Vega II, dual Xeon W-3275M 56-core host)

Correctness: rocALUTION GPU CG converges with iteration counts and residuals
identical to scipy's CPU reference on the same matrices.

Solve wall-clock, Jacobi-CG on 3D 7-point Laplacians (double precision):

| DOF | rocALUTION GPU | tuned 28-thread CPU CG | speedup |
|---|---|---|---|
| 1.0 M | 226 ms | ~297 ms | 1.3× |
| 3.9 M | 694 ms | ~3,057 ms | 4.4× |

Below ~1 M DOF the CPU wins — these are bandwidth-bound problems and a
dual-socket Xeon has plenty of bandwidth. The GPU path pays off from ~1-2 M
DOF upward.

## Licensing

rocBLAS, rocSPARSE, rocALUTION, and Tensile are © Advanced Micro Devices,
Inc., MIT-licensed; their license texts are included under `licenses/` and
apply to the rebuilt binaries in the release tarball. The build/validation
scripts in this repo are MIT-licensed too (see `LICENSE`).

This is an unofficial community rebuild, not affiliated with or endorsed by
AMD.
