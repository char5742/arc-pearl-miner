# Xe2 Dual-Issue XMX (`dpas.8x8`) + XVE (`dp4a`) & Silicon Roofline Study

This document records empirical B570 (Xe2-HPG, 18 Xe2-cores / 144 XMX engines, driver `32.0.101.9175`) measurements and formal Lean 4 proofs investigating whether algorithmic matrix-multiplication reductions or heterogeneous execution pipelines can exceed the classical INT8 XMX ceiling (`94.00 TMAC/s` at `2550 MHz`).

## Summary of findings

1. **Zero-Transpose Dual-Issue XMX (`dpas.8x8`) + XVE (`dp4a`) exceeds pure XMX throughput**:
   - Binding `src1 = B` in crosspack-4 layout (`8` GRFs = `16` cols × `32` k) and `src2 = A` (contiguous) places each `k4` slice of `16` columns directly in the 16 SIMD lanes expected by SIMD16 `dp4a`.
   - Each thread executes `dp4a` on 1–2 extra rows of `A` (`33×64` or `34×64` per thread instead of `32×64`) using `B` already resident in GRFs with **zero extra `B` loads and zero transpose**.
   - On the B570 (with the existing worker running concurrently):
     - **Register ceiling (`bench_ceiling`)**: `110.24 TeqMAC/s` (`64 dpas + 256 dp4a`) vs `106.04 TeqMAC/s` (`64 dpas` baseline) — **+4.00%** above 100% XMX peak.
     - **Real streaming `8192 × 8192 × 4096` (`tools/bench_xe2_dual_issue.cpp`)**: `91.47 TMAC/s` (`34×64`, `+2 dp4a`) vs `89.29 TMAC/s` (`32×64` XMX-only) — **+2.44% best / +8.83% p25** (`88.49` vs `81.31 TMAC/s`), with `0` mismatches against independent CPU verification.
     - **Full 32-milestone Pearl `rotl13` reg-folded kernel (zero K-loop barriers)**: `33×64` (`+1 dp4a`) reaches `85.22 TMAC/s` (p25 `83.49`) vs `85.02 TMAC/s` (p25 `82.35`, **+1.38% p25**), `0/512` word mismatches across both XMX and cooperative XVE tiles. Pearl's per-128-K milestone XOR folding (`~110` XVE ALU ops via `bfn(0x96)`) shares the same ~256-op XVE dual-issue shadow, making `+1` extra row (`128 dp4a`) the sweet spot when milestone folding is active.
2. **Zero-barrier cooperative epilogue reduction via `rotl13` XOR-linearity**:
   - Because `(a ^ b).rotateLeft 13 = a.rotateLeft 13 ^ b.rotateLeft 13`, each of the 8 M-threads folds its 2 XVE rows independently across all 32 milestones in 4 GRFs with **zero K-loop barriers**, performing a single 8 KB SLM reduction once in the epilogue to emit the exact 17th `16×16` Pearl tile row (`272 = 17 × 16`).
3. **Why dense Strassen / 2-level Strassen does not reach 2× on B570**:
   - Empirically measured B570 silicon limits:
     - **XVE ALU / XMX ratio**: `1 dpas.8x8` (4,096 MACs) takes the same time as `12.0` SIMD16 ALU ops (`3.888 ms` for 64 `dpas` vs `2.597 ms` for 512 `dp4a`).
     - **L1/SLM operand read ceiling**: `~137 B/cycle/Xe2-core` (`~6.28 TB/s` @ `2550 MHz`), capping operand traffic at `~273 B/DPAS` before stalling XMX.
   - **Pre-transformed 1-level Strassen (`7/8` MACs, `const0` exact `s8` in `[-126, 126]`)** doubles per-DPAS operand reads (`375–500 B/DPAS > 273 B/DPAS`), becoming L1-bandwidth bound (`51.46 TMAC/s` vs `79.20 TMAC/s` baseline on `8192² × 4096`, `0` mismatches).
   - **Cooperative 84 KB SLM 1-level Strassen** saturates SLM read ports (`32.51 TMAC/s` vs `36.26 TMAC/s`, `0/262,144` mismatches).
   - **2-level Strassen (`49/64` MACs)** requires `~656` SIMD16 `add` ops for `C` reconstruction even before overflow handling, exceeding the 512-cycle XMX budget (`82.14 TeqMAC/s` vs `106.04 TeqMAC/s` register ceiling).
   - **Conclusion on 2× dense revenue**: On a single 18-Xe2-core B570 at `85%` power limit (`2550 MHz`), dense Pearl V3 cannot be doubled by kernel or algebraic GEMM changes alone; the largest legitimate rig-level gains beyond dual-issue kernels come from unlocking B570 power/clock headroom (currently power-limited at `85% / 107.8 W / 58 °C`) and utilizing idle co-processors (iGPU / NPU / CPU).

## Measured B570 results

### Register ceiling (49,152 threads × 32 reps, best of 24 rounds)

| Mode | Best ms | XMX TeqMAC/s | Total TeqMAC/s | vs M0 |
|---|---:|---:|---:|---:|
| M0: Baseline 64 `dpas` (`32×64×128`) | 3.888 | 106.04 | 106.04 | 1.000× |
| M1: 1-level Strassen 56 `dpas` (P0/P1) | 3.845 | 107.23 | 107.23 | 1.011× |
| M2: 2-level Strassen 49 `dpas` (8-slot ring) | 5.020 | 82.14 | 82.14 | 0.775× |
| M3: 64 `dpas` + 256 `dp4a` (4/dpas) | 3.974 | 103.76 | **110.24** | **1.040×** |
| M8: Pure 512 `dp4a` (XVE ALU only) | 2.597 | 0.00 | 19.85 | 0.187× |

### Streaming `8192 × 8192 × 4096` GEMM (`tools/bench_xe2_dual_issue.cpp`, 30 interleaved rounds)

| Kernel | Best ms | Best TMAC/s | p25 TMAC/s | vs O0 | CPU verify |
|---|---:|---:|---:|---:|---|
| O0: `32×64` XMX-only + pref + 4-chain | 3.078 | 89.29 | 81.31 | 1.0000× | 0/256 |
| O2: `34×64` (+2 `dp4a`) + pref + 4-chain | 3.193 | **91.47** | **88.49** | **1.0244×** | 0/384 |
| O3: `34×64` (+2 `dp4a`) + pref + 2-chain | 3.210 | 90.98 | 87.47 | 1.0190× | 0/384 |
| O5: `35×64` (+3 `dp4a`) + pref + 4-chain | 3.641 | 82.57 | 79.05 | 0.9248× | 0/448 |

## Formal verification in Lean 4

[`formal/DualIssueXe2.lean`](../formal/DualIssueXe2.lean) proves the following theorems with `-DwarningAsError=true` and only standard Lean kernel axioms (`propext`, `Classical.choice`, `Quot.sound`; zero `sorryAx` and zero `_native` axioms):

- `coop_fold_equiv`: per-thread independent `rotl13` folding followed by a single epilogue XOR across any thread list equals per-milestone synchronized XOR folding for arbitrary streams and milestone counts.
- `bSrc1_matches_dp4a_zero_transpose`, `bSrc1Offset_injective`, `bSrc1Offset_lt_512`, `dot32_eq_sum8_dp4a`: exact zero-transpose compatibility between Xe2 `dpas.8x8` `src1` crosspack-4 layout and SIMD16 `dp4a`.
- `dualRow_left_inv`, `dualRow_right_inv`, `dual_strip_tiles_exact`: bijective partition of `8 × 34 = 272` rows into `17` disjoint `16`-row Pearl tile strips (`16` XMX + `1` cooperative XVE).
- `swar_add_no_carry`, `swar_sub_no_borrow`, `swar_add_signed_exact`, `swar_sub_signed_exact`: exactness of carry-free / borrow-free biased-`u8` SWAR addition and subtraction on `[-63, 63]`.

## Reproduce

```powershell
# Lean 4 proof check (CPU only)
lean -DwarningAsError=true formal/DualIssueXe2.lean

# Build and run the offline B570 Dual-Issue streaming benchmark (Visual Studio x64 shell)
cl.exe /nologo /utf-8 /std:c++17 /EHsc /O2 /bigobj `
  /Isrc/onednn/third_party/ngen /Ithird_party/opencl-headers `
  /Fe:bench_xe2_dual_issue.exe tools/bench_xe2_dual_issue.cpp third_party/opencl/lib/x64/OpenCL.lib
.\bench_xe2_dual_issue.exe
```
