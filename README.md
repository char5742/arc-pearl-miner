# arc-pearl-miner

MIT-licensed, **0% developer fee** Pearl miner built for **Intel Arc (XeHPG / Xe2)** GPUs on Intel's oneDNN `gemmstone` / `nGEN` systolic GEMM + in-register BLAKE3 engine, with native Windows IGCL power/clock telemetry and tuning.

## Performance (Intel Arc B570)

Measured on an **Intel Arc B570 (18 Xe2-Cores, 144 XMX engines, 10 GB GDDR6)** at `Power Limit 85% / +175 MHz` (`2550 MHz`, `0.880 V`, `59°C` GPU / `60°C` VRAM, Windows 11):

| Metric | Measured Result |
| :--- | :--- |
| **Effective Hashrate** (prep + scan) | **89.19 TMAC/s** |
| **GEMM + BLAKE3 Scan Rate** | **89.64 TMAC/s** (**95.4%** of the 94.0 TMAC/s INT8 XMX ceiling at 2550 MHz) |
| **GPU Chip Power & Efficiency** | **107.75 W** (**0.828 TH/W**) |
| **A-Matrix Packed Prep Kernel** | **3.49 ms** per 131072 × 4096 attempt |
| **Steady-State Host CPU Usage** | **1.45%** (11-hour continuous Stratum v2 soak) |
| **Memory Footprint** | **24 MB** resident RAM (11-hour soak, 0 leaks) |
| **Live Pool Verification** | **362 / 362 accepted shares** (0 rejected, `--verify` enabled) |
| **Developer Fee** | **0%** (no embedded wallets or fee switching) |

## Intel Arc Architecture & Optimizations

1. **Xe2 Early MSB Jackpot Rejection & Args-Load Overlap (`src/onednn/patches/xe2_arc_optimizations.patch`)**:
   - In the fused own-tile BLAKE3 epilogue (`case5_blake3.cxx`), skips unused spatial-ID arithmetic and defers coordinate derivation until a share hits, allowing `emitTranspose8x16Xe2` to overlap the 128-byte `args` A64 load.
   - Branches out immediately when no lane satisfies `digest[7] <= bound[7]` (>99.999% of tiles), skipping words `0..6` comparisons, 8-lane coordinate muxing, and both predicated A64 stores (`ARC_EARLY_JUDGE=0` disables).
2. **Xe2 N-Direction Boustrophedon Walk (`bslice = -8`)**:
   - Pins 8 packed `B` column groups (`8 MiB`) in L2 cache while `A` streams through with explicit `+B64@64` prefetch, matching the asymmetric `B`-to-SLM / `A`-direct-register access pattern on Arc B-series GPUs (verified bijective on the host via `boustrophedon_pair_ok`).
3. **Xe2 Prefetch, Masking & Milestone Gather Scheduling**:
   - Uses `@64` `A` prefetch distance, omits redundant double-masking (`dm`) on aligned Pearl panel grids, and enables `CASE5_XOR_GATHER_LATE` by default on Xe2 to separate milestone reduction from the pass-0 `dpas` boundary.
   - Supports panel batches up to `8192` tiles per dimension (`CP_ONEDNN_PERIOD_BATCH_MAX = 8192`).
4. **Constant-Signal Packed-A Prep Kernel (`ocl_noisy_matrix_a_packed32_const`) & Zero-Copy Merkle**:
   - Dedicated `P=32`, `16x32`-tiled OpenCL kernel using a bijective work-item-to-tile mapping (64-byte SIMD16 coalesced stores), uniform L1 `uint4` pair loads (1 barrier for all `K=4096`), zero `sig[]` SLM traffic, and zero runtime integer divisions (`3.49 ms`).
   - Reduces `d_a_subroots_` directly without an intermediate device copy (`merkle_finish_root_`).
5. **Adaptive High-Resolution Low-CPU Panel Wait (Windows)**:
   - Uses an adaptive `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` bulk sleep + tight final poll instead of spinning a CPU core inside `clWaitForEvents`, and skips per-attempt progress thread creation on fast GPUs (`1.45%` host CPU; `ARC_BUSY_WAIT=1` restores spin-wait).
6. **Native Windows IGCL Telemetry & Tuning**:
   - Dynamically loads `ControlLib.dll` (`src/igcl/arc_igcl.cpp`) with no external SDK dependency.
   - Logs live GPU chip watts, `TH/W`, clock, voltage, GPU/VRAM temperature, fan RPM, and power-limit state in console lines, `/summary` JSON, and `/hiveos`.
   - Built-in `--power-limit`, `--freq-offset`, and `--restore-tuning` flags, plus the standalone `arc-tune.exe` CLI (`list`, `status`, `set`, `reset`, `--device N`).

## Building (Windows)

Requirements: Visual Studio 2022 Build Tools (MSVC x64), CMake 3.18+, Git, Rust `1.85+` (`cargo`), and an Intel Arc graphics driver.

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1
```

`build.ps1` fetches pinned commits of `BLAKE3`, Khronos `OpenCL-Headers`, Intel `igcl_api.h` (SHA-256 verified), and Intel oneDNN `gemmstone`/`nGEN` into gitignored vendor directories, applies `src/onednn/patches/xe2_arc_optimizations.patch`, builds `arc-pearl-miner.exe` and `arc-tune.exe`, copies OpenCL kernels into `kernels/`, and runs CTest (`cp_pool_protocol`, `cp_tcp`, `cp_cli`).

## Quick Start

```powershell
# 1. List Intel GPU devices
.\arc-pearl-miner.exe --list-devices

# 2. Offline mock share + full zk-pow verification
.\arc-pearl-miner.exe --devices 0 --mock --mock-diff 46

# 3. Mine on a Stratum v2 pool with local HTTP telemetry API
.\arc-pearl-miner.exe --devices 0 `
  --pool stratum+tcp://POOL_HOST:PORT `
  --wallet YOUR_PRL_WALLET `
  --worker arc-b570 `
  --api-port 4068

# 4. Mine with built-in IGCL power limit & clock offset (Administrator PowerShell)
.\arc-pearl-miner.exe --devices 0 `
  --power-limit 85 --freq-offset +175 --restore-tuning `
  --pool stratum+tcp://POOL_HOST:PORT `
  --wallet YOUR_PRL_WALLET `
  --worker arc-b570 `
  --api-port 4068

# 5. Standalone IGCL CLI (list adapters / read telemetry / tune)
.\arc-tune.exe list
.\arc-tune.exe status 2000
.\arc-tune.exe set --power-pct 85 --freq 175
```

Console progress output includes live IGCL telemetry on Windows:

```text
[pearl] attempts=10 (1.28/s) 89.19 TMAC/s | 107.8W (0.827 TH/W) 2550MHz 0.880V 59C
```

The HTTP API on `--api-port` exposes:
- `GET /summary`: hashrate windows (`10s`, `60s`, `900s`), device metadata, accepted/rejected shares, and the `"igcl"` telemetry object.
- `GET /hiveos`: compact stats JSON with live `"temp"` and `"fan"` arrays.

## Verification

- **Unit Tests (CTest)**: `cp_pool_protocol`, `cp_tcp`, `cp_cli` (`3/3 PASS`).
- **Byte-Exact OpenCL Prep Parity**: `CP_OCL_PREP_CHECK=1` verifies `ocl_noisy_matrix_a_packed32_const` matches the reference row-major kernel bit-for-bit across all `131072 × 4096` bytes.
- **Full-Panel GPU-vs-CPU Digest Audit**: `CASE5_COOP_AUDIT=1` verifies `262,144 / 262,144` tile digests against the host BLAKE3 reference (`0` mismatches).
- **Share Recall & Proof Verification**: Local Stratum v2 harness (`--verify`, `60` production `131072 × 131072` attempts) matched the theoretical hit rate (`63.3%` vs `63.2%`) uniformly across all 4 panels and all 8 sub-tile lanes with `0` verify failures, followed by `362 / 362` accepted live shares over an 11-hour continuous run.

```powershell
# Multi-job local Stratum verification
python tools/stratum_merkle_test.py --dur 40 --device 0

# Tuning & CPU/power efficiency benchmark
python tools/bench_b570.py --dur 22 --device 0
```

## License

Original `arc-pearl-miner` code is licensed under the **MIT License** — see [LICENSE](LICENSE). Vendored components under `third_party/` and build-time fetched dependencies (including Intel oneDNN/gemmstone/nGEN, Intel IGCL, BLAKE3, OpenCL Headers, and Pearl/Plonky2 crates) remain governed by their respective licenses in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
