# Xe2 Zero-Hazard `nb`-Shifted `3×DPAS + DP4A` Graph-Cycle Compression (`h=2, w=64, K=2048`)

This document records the algorithm, formal Lean 4 proofs, real Intel Arc B570 (Xe2-HPG, 18 Xe2-cores / 144 XMX engines) end-to-end benchmarks, and independent `zk-pow` V3 Salted `PlainProof` verification for **Graph-Cycle Noise Compression** on Pearl V3 (`Int7×Int7 -> Int32`, `r = 128`, `K = 2048`, `h = 2, w = 64`).

All experiments ran completely offline on synthetic headers while leaving the existing live miner untouched; nothing was submitted to any pool.

## Core Mechanism

1. **Exact Bilinear Graph-Cycle Elimination (`E_BL` Cycles)**:
   - Each Pearl milestone of length `r = 128` generates `128` sparse difference edges `(u_j, v_j)` in `E_BL` over `128` vertices (`B[col, j] = E_BR[col, u_j] - E_BR[col, v_j]`).
   - Because `128` random edges on `128` vertices form cycles (mean forest rank `~111`, and `<= 104` on `14/16` milestones after grinding the `S_B` dummy-column nonce offline in `O(log N)` Merkle time), any cycle edge `b_c = sum_{i in path} s_i b_i` can be eliminated by folding `a'_i = a_i + s_i a_c` onto the remaining path edges while leaving `B` **100% unmodified** (`B` stays in `[-63, +63]`, zero `B`-side overflows ever).
   - For any active `A` term with `L1 <= 4` (at most two `E_AL` edge differences), the zero-sum range bound guarantees `|a'_i| <= 126 <= 127` for every possible row (`0%` overflow probability).

2. **Clean-Pair Filtering (`h = 2, w = 64, K = 2048`)**:
   - Standard `16×16` tiles require `16` consecutive rows to stay inside `int8` (`P_row^16`), which collapses exponentially.
   - Switching the valid `PeriodicPattern` tile shape to **`h = 2, w = 64`** (`128` elements/tile, zero `check_rank_penalty` loss at `K = 2048 = 16 × 128`) changes survival from `P_row^16` to **`P_row^2`** while keeping `B` completely unfiltered (`0` `B` overflows).
   - A subgroup-resident register filter (`ocl_filter_clean_pairs`, `1` SIMD16 subgroup per `h=2` pair, zero SLM, zero scratch spills) checks only the `L1 > 4` terms (sorted descending by `L2` for early exit) and selects only verified clean pairs where every compressed `A` term stays strictly in `[-128, +127]`.
   - With `K = 2048` (`16` milestones), each `jackpot_msg[0..15]` word is written once (`0.rotateLeft(13) ^ x = x`), eliminating milestone `rotl13` overhead.

3. **Zero-Hazard `nb`-Shifted `3×DPAS + k4×DP4A` Xe2 Kernel (`256` GRFs, Zero SLM)**:
   - Each SIMD16 thread computes a `32 × 64` accumulator tile (`CX = 128` GRFs) = **`16` complete `2×64` Pearl tiles**, storing all `16 × 16` milestone words directly in `FX` (`16` GRFs) and writing all `16` tiles in two coalesced `512 B` LSC block stores (zero SLM, zero register spills).
   - When milestone `ms` compresses to `K_ms ∈ {96, 100, 104, 108}`, XMX executes **`3` `dpas.8x8` steps (`96` dims)** instead of `4` (`-25%` XMX work), while XVE computes the residual `k4 ∈ {0, 1, 2, 3}` steps (`0..12` dims) via `dp4a` on column block **`(nb + 2) & 3`**, avoiding RAW hazards against the `dpas` just issued on column block `nb`.
   - On non-XVE fold steps (all `4×DPAS` milestones and all `K <= 104` milestones, since `k4 <= 2` finishes before `ks = 2`), an `mb`-outer DPAS loop interleaves `reduce_h2_mb(mb - 1)` on XVE in parallel with XMX `dpas`, hiding `75%` of the `h = 2` XOR fold.

## Measured B570 Silicon Results

### 1. Per-`K` Xe2 Microbenchmark Cliff Curve (`8192 × 8192, K = 2048` equiv., 30 interleaved rounds)

| Variant | Active `K` / milestone | Best ms | `TeqMAC/s` | Speedup vs `G0` | Parity (`bad`) |
|---|---:|---:|---:|---:|---|
| `G0`: Baseline `4×DPAS` | `128` | `1.629` | `84.35` | `1.0000×` | `0 / 128` |
| `G1`: Shifted `3×DPAS + 4×DP4A` | `112` | `1.738` | `79.08` | `0.9375×` | `0 / 128` |
| `G2`: Shifted `3×DPAS + 3×DP4A` | `108` | `1.515` | `90.74` | **`1.0758×`** | `0 / 128` |
| `G3`: Shifted `3×DPAS + 2×DP4A` | `104` | `1.337` | `102.77` | **`1.2183×`** | `0 / 128` |
| `G4`: Shifted `3×DPAS + 1×DP4A` | `100` | `1.285` | `106.94` | **`1.2678×`** | `0 / 128` |
| `G5`: Pure `3×DPAS` | `96` | `1.246` | `110.29` | **`1.3075×`** | `0 / 128` |

Note: `K = 112` (`4×DP4A`) is slower than baseline because `4 × 128 = 512` `dp4a` instructions exceed the 3-step XMX dual-issue shadow; compression must reach `K <= 108` (and ideally `K <= 104`) to net positive speedup.

### 2. Real V3 Salted End-to-End B570 Run (`tools/bench_xe2_graph_cycle_e2e.cpp` + `planA_zk_bridge`)

Job parameters: synthetic header, `SeedDerivation::Salted`, `M = 524,288` (`262,143` pure-zero `h=2` pairs + 1 dummy row), `N = 16,384` (`8,192` scanned pure-zero cols = `128` `w=64` tiles), `K = 2,048`, `r = 128`, `500,000` parallel CPU `S_B` nonce grinds (`~2.5 s`, winning `dummy_b = 340209`, forest ranks `<= 108` on `16/16` and `<= 104` on `14/16` milestones).

Selected Pareto schedule for `M = 524,288` (`max_l1 = 20`):
- `K_pad = [128, 108, 104, 104, 128, 128, 128, 108, 104, 104, 104, 128, 128, 108, 108, 104]` (`10/16` compressed: `6 × 104`, `4 × 108`, `6 × 128`; `54` DPAS vs `64`, `24` XVE `k4` steps, `376` overflow terms).
- Clean pairs found on GPU: **`4,737 / 262,143` (`1.81%`)** in **`1.537 ms`** (early-stop at `4,096` pairs; full scan `1.743 ms`).
- **Full-panel bit-exact GPU-vs-GPU audit**: **`0 / 524,288` tile mismatches** (`8,388,608 / 8,388,608` `u32` words identical between Plan A compressed and Baseline `4×DPAS`).

| Metric (`8192 × 8192, K = 2048, h = 2, w = 64`, 30 interleaved rounds, shared GPU) | Baseline `4×DPAS` | Plan A (`10/16` compressed) | Ratio |
|---|---:|---:|---:|
| GEMM + Fold (`best`) | `1.708 ms` (`80.47 TeqMAC/s`) | `1.603 ms` (`85.75 TeqMAC/s`) | **`1.0656×`** |
| GEMM + Fold (`p25`) | `1.735 ms` (`79.22 TeqMAC/s`) | `1.613 ms` (`85.21 TeqMAC/s`) | **`1.0756×`** |
| GEMM + Fold (`median`) | `1.740 ms` (`78.99 TeqMAC/s`) | `1.630 ms` (`84.32 TeqMAC/s`) | **`1.0677×`** |
| GPU Prep (`filter + packA + packB`, median) | `0.381 ms` (`0 + 0.255 + 0.126`) | `2.074 ms` (`1.537 + 0.424 + 0.112`) | — |
| E2E `1×1` panel (unamortized prep) | `2.116 ms` | `3.687 ms` | `0.5739×` |
| E2E `8×8` panel reuse | `1.783 ms` | `1.872 ms` | `0.9521×` |
| E2E `16×16` panel reuse | `1.759 ms` | `1.743 ms` | **`1.0092×`** |
| E2E `N = 1M` (`128`-panel Pearl reuse) | `1.738 ms` | `1.629 ms` | **`1.0667×`** |

- **Independent `zk-pow` V3 verification (`planA_zk_bridge --verify`)**:
  - **`64 / 64`** sampled GPU compressed tiles matched `zk-pow`'s uncompressed `compute_jackpot` bit-for-bit (`0` mismatches).
  - Winning tile `(t_rows = 1132, t_cols = 7616)` passed full `verify_plain_proof(..., SeedDerivation::Salted)` + `check_rank_penalty` (`nbits = 0x1d00ffff`, serialized `PlainProof` `138,817 B`).
  - Tampered-header negative control (`timestamp ^= 1`) was **REJECTED**.
- **Projected `M = 2^24` schedule on the same `dummy_b = 340209`**:
  - With `8.39M` available pairs (`P_pair >= 0.1%` yields `> 8,388` clean pairs), the Pareto knapsack compresses **`13/16` milestones** (`8 × 104`, `5 × 108`, `3 × 128`, empirical `P_pair = 0.123%`) for an estimated **`1.1255×` (`+12.55%`)** kernel speedup. (Projected — not executed at `M = 2^24` in this harness.)

## Approaches Tested and Ruled Out

1. **In-kernel `a0`-indirect overflow patching**: Compiles and runs on Xe2, but `r[a0.uw(0)]` causes GRF scoreboard flushes + serial dependent loads, regressing `1.35 ms` to `1.74–2.04 ms` (`0.79×`). Replaced by `h=2` clean-pair filtering (zero overflow branches in the GEMM kernel).
2. **SLM-resident `E_AL` on-the-fly expansion**: Saturates SLM read ports and XVE transpose ops (`28.79 TMAC/s`, `0.327×` vs packed `A`).
3. **Interleaved two-sided `E_AR` + `E_BL` elimination**: Mutating `B` edges on `E_AR` cycles destroys `E_BL` cycles faster than it saves `K` (`5/16` compressed vs `10/16` with pure `E_BL` elimination).
4. **Production integration & solo B570 A/B (`ARC_PLAN_A=1` opt-in)**:
   - The full Plan A pipeline (zero-alloc Rust `ZeroTreeCache` FFI in `rust/cp-proof-ffi/src/plan_a_ffi.rs`, `E_AR`-independent edge-weight cycle solver, GPU `E_AL`/`E_BR` generator, and `GraphCycleH2W64Fused` with fused in-register SIMD16 BLAKE3 + early MSB rejection in `src/onednn/plan_a_engine.cpp`) is wired into `arc-pearl-miner` behind opt-in `ARC_PLAN_A=1` and verified offline with `--mock --mock-diff 42/48 --verify --cert-version 3` (`[planA] verify OK`, `build=0.000s verify=0.002s`, `0` mismatches).
   - **Solo B570 A/B measurement (no concurrent miner, `2550 MHz / 85% PL`)**:
     - Production `K=4096, h=16, w=16` gemmstone (`ARC_PLAN_A=0`, PR #1): **`89.80–90.91 TMAC/s` steady-state** (`prep = 0.002s`, `scan = 0.774–0.784s`, `0.836–0.840 TH/W` live).
     - Integrated Plan A `h=2, w=64, K=2048` (`ARC_PLAN_A=1`, `M=524,288, N=524,288`, `63` B-panels, `7/16` compressed): **`81.15 TMAC/s` (`ap=1`) / `75.59 TMAC/s` (`ap=2`, 20-attempt avg)** (`108.3 W`, `0.698 TH/W`, `init=352 ms`, `prep=2.4 ms`).
     - Integrated Plan A `M=1,048,576, N=524,288` (`7/16` compressed): **`82.83 TMAC/s` (att 1) / `74.94 TMAC/s` (20-attempt avg)** (`init=437 ms`, `prep=3.6 ms`).
   - **Why standalone Plan A beat its own `h=2, w=64` baseline (`+6.7%`) yet trails the production `K=4096` gemmstone kernel (`75.6` vs `90.0 TMAC/s`)**:
     1. `h=2, w=64, K=2048` (`262,144` MACs/tile) invokes BLAKE3 **4× more often per MAC** than `16×16, K=4096` (`1,048,576` MACs/tile), and the epilogue currently uses `256` scalar `mov(1)` transpose ops.
     2. Streaming `63` `8192×8192` panels (`~892 MB` `B`) with host syncs every `8` panels has higher launch/sync overhead and less L2 reuse than gemmstone's monolithic `65536×65536` panel (`89.9 TMAC/s` baseline vs `80–84 TMAC/s` hand-written nGEN baseline).
   - Therefore, **`ARC_PLAN_A` defaults to `0`** (production live mining runs the faster `~90.0–90.4 TMAC/s` PR #1 gemmstone path), while `ARC_PLAN_A=1` remains available for offline testing and future `h=2, w=128` / vectorized-transpose optimization.
   - Neither path reaches 2× single-GPU dense revenue.

## Formal Verification in Lean 4

[`formal/GraphCycle3Dpas.lean`](../formal/GraphCycle3Dpas.lean) verifies all core identities under `-DwarningAsError=true` using only standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`; zero `sorryAx` and zero `_native` axioms):

- `cycle_elim_sum_int`, `cycle_elim_bv32`: exactness of bilinear graph-cycle elimination in `Int` and 32-bit `BitVec`.
- `clean_row_clamp_exact`, `clean_row_s8_roundtrip`, `zero_sum_l1_4_in_s8`, `two_edge_sum_s8_exact`: clean-row `int8` exactness and zero-overflow proof for `L1 <= 4` zero-sum combinations of `E_AL ∈ [-16, 47]`.
- `shiftNb_involutive`, `shiftNb_injective`, `shiftNb_surjective`, `xor4_shiftNb_invariant`: bijectivity and XOR-invariance of zero-hazard `(nb + 2) % 4` scheduling.
- `dotRange_split`, `hybrid_3dpas_k4dp4a_exact`, `clean_row_dotRange_s8_exact`: equivalence of `3×DPAS + k4×DP4A` to full integer dot product on clean rows.
- `k2048_first_pass_no_rotl`, `h2TileRow_left_inv`, `h2TileRow_right_inv`, `w64Col_left_inv`, `w64Col_right_inv`: `K = 2048` zero-rotation fold and `h = 2, w = 64` thread-tile indexing bijections.

## Reproduce

```powershell
# 1. Lean 4 proof check (CPU only)
lean -DwarningAsError=true formal/GraphCycle3Dpas.lean

# 2. Rust unit tests + generate real V3 Salted job (offline synthetic header)
cargo test --manifest-path rust/cp-proof-ffi/Cargo.toml --release --locked --offline --example planA_zk_bridge
cargo run  --manifest-path rust/cp-proof-ffi/Cargo.toml --release --locked --offline --example planA_zk_bridge -- --prep build/planA_e2e 500000

# 3. Build and run the offline Intel Arc B570 benchmark (Visual Studio x64 shell)
cl.exe /nologo /O2 /EHsc /std:c++17 `
  /Isrc/onednn/third_party/ngen /Ithird_party/opencl-headers `
  /Fe:build/planA_e2e/bench_xe2_graph_cycle_e2e.exe tools/bench_xe2_graph_cycle_e2e.cpp `
  third_party/opencl/lib/x64/OpenCL.lib
.\build\planA_e2e\bench_xe2_graph_cycle_e2e.exe build/planA_e2e 20

# 4. Independent zk-pow V3 Salted PlainProof verification + tamper control
cargo run --manifest-path rust/cp-proof-ffi/Cargo.toml --release --locked --offline --example planA_zk_bridge -- --verify build/planA_e2e
```
