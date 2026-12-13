# Intel GPU oneDNN / gemmstone Backend

Intel XeLP, XeHPG (Arc A-series), and Xe2 (Arc B-series) Pearl mining backend built on Intel oneDNN's `gemmstone` JIT kernel catalog, `nGEN` OpenCL packaging, fused milestoned tile XOR, and in-register BLAKE3 jackpot evaluation.

## Requirements

- Windows + MSVC x64 (or C++17 + CMake)
- Intel Arc GPU with OpenCL driver
- Git (for `prepare_onednn_deps.bat` / `prepare_onednn_deps.sh`)

## Vendor Dependencies

`build.ps1` (and CMake configure on Windows) runs `src/onednn/prepare_onednn_deps.bat` automatically, fetching the pinned Case 5 `oneDNN` commit (`cc2d97870f862f59887b601ea7c454b1b252443b`) into gitignored `third_party/onednn-src/`, mirroring `ngen` and `gemmstone` into `src/onednn/third_party/`, and applying `src/onednn/patches/xe2_arc_optimizations.patch`.

Override dependency sources with environment variables if needed:
- `ONEDNN_SRC=<path>`: use a local oneDNN checkout.
- `ONEDNN_REPO` / `ONEDNN_COMMIT`: select an alternate repository or pinned commit SHA.

To re-fetch manually:

```bat
cd src\onednn
prepare_onednn_deps.bat refresh
```

On Linux:

```sh
cd src/onednn
./prepare_onednn_deps.sh
```

## Architecture Summary

- **Kernel Selection (`case5_kernel_select.cpp`)**: Selects tuned family strategies for Xe2 (`32x64` packed `A`/`B`, `@64` prefetch, 2×4 grid of 16×16 hash tiles), XeHPG (`16x64` packed `A`/`B`), and Gen12LP/Xe-LPG, falling back to `kernel.db` entries that match provable contiguous hash tile layouts (`cp_contiguous_tile_layout_for_shape`).
- The B570 walk uses fixed eight-column strips for power-of-two group heights and widths divisible by eight starting at 16 groups. In this internal ABI, `bslice=0` tells the patched generator that `bthresh` holds log₂ of the height. Other grids and manual settings retain the general walk.
- For the paired Xe2 hash, one SIMD8 write records each milestone in 16 contiguous GRFs. Two 16-word blocks are combined directly in BLAKE3 order. The previous transpose path remains available when register allocation or the kernel layout requires it.
- **Constant-64 Packed Prep (`src/opencl/kernels/cp_ocl_prep.cl`)**: Uses constant-64 `u8 x u8` operands with a single randomized dummy row per attempt (`ocl_noisy_matrix_a_packed32_const` on Xe2) and direct `d_a_subroots_` Merkle reduction (`merkle_finish_root_`).
- The in-order fused pipeline has at most two panels in flight. With both batch options automatic, the B570 starts at 4096×4096 tiles and adjusts at job boundaries after observing three intervals. Recent excess scan time favors larger panels. Giving either batch dimension explicitly disables this adjustment.

## Tuning & Diagnostic Environment Variables

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `ARC_WORD_MAJOR` | `1` (eligible Xe2) | Set to `0` to use the original gather and transpose. |
| `ARC_STRIP8` | `1` (144-EU Xe2) | Set to `0` for the general walk. A manual slice, threshold or scale overrides this feature. |
| `ARC_CPU_FOLD_AUDIT` | `0` | With `--mock`, constant-64 operands and `CASE5_COOP_AUDIT=1`, regenerate noisy matrices and recompute every 16×16 tile on CPU. Use a small panel. |
| `ARC_EARLY_JUDGE` | `1` (Xe2) | `0` disables early MSB rejection and deferred coordinate derivation in the Xe2 fused jackpot epilogue. |
| `ARC_BUSY_WAIT` | `0` | `1` restores Intel OpenCL's spinning `clWaitForEvents` instead of the adaptive high-resolution low-CPU wait. |
| `CASE5_BSLICE` / `CASE5_BTHRESH` | `-8` (Xe2) / derived | Override Boustrophedon slice width and threshold (validated bijective on the host before launch). |
| `CASE5_BSLICE_SCALE` | `1.75` (XMX) | Override M-slice target scale (disables the Xe2 `bslice = -8` default when set). |
| `CASE5_XOR_GATHER_LATE` | `1` (Xe2) | `0` moves milestone reduction back to the pass-0 `dpas` boundary. |
| `CASE5_GEMM_LAYOUT` | `TN` | Device `A`/`B` layout override (`TN`, `TT`, `NT`, `NN`). |
| `CP_OCL_PREP_CHECK` | `0` | `1` compares packed-A and incremental Merkle commitment against reference kernels byte-for-byte. |
| `CASE5_COOP_AUDIT` | `0` | `1` dumps every tile digest and verifies all tiles against host BLAKE3 (use with `--row-period-batch 512 --batch-size 512`). |
| `CASE5_PROFILE_SCAN` | `0` | `1` prints per-attempt GPU busy/idle and GEMM/jackpot timestamps. |
| `CASE5_DEBUG_LAUNCH` / `CASE5_DEBUG_SELECT` | `0` | `1` logs walk-order launch parameters or JIT catalog selection steps. |

## Directory Layout

```text
src/onednn/
  cp_onednn_worker.*               Miner worker and attempt loop
  case33_gemm_onednn.*             OpenCL GEMM pipeline and low-CPU event wait
  case5_ngen_gemm.*                JIT compilation and hardware dispatch
  case5_gemm_launch.*              Kernel argument binding and walk order
  case5_walk.hpp                   Boustrophedon derivation and host bijection verifier
  case5_kernel_select.*            Family strategies and catalog filter
  case5_generator.cpp              gemmstone generator TU
  case5_catalog.cpp                Embedded kernel.db
  patches/xe2_arc_optimizations.patch  Xe2 early judge & late milestone gather patch
  patches/xe2_word_major.patch      SIMD8 fold and fixed-width walk on CMake build copies
  arc_panels.hpp                    B570 job-interval estimator and panel choice
  prepare_onednn_deps.{bat,sh}     oneDNN/gemmstone/nGEN dependency fetch & patch scripts
  third_party/                     Generated vendored nGEN & gemmstone (gitignored)
```
