# B570 kernel verification

The test used an Intel Arc B570, Windows driver 32.0.101.9175 and the same power and clock settings for both versions. The existing worker remained active. Each test miner ran against an isolated copy of its executable and matching kernel files. No public-pool jobs were sent by the test miners.

## Measured results

| Quantity | Archived worker | Candidate |
|---|---:|---:|
| A packing, 131072 × 4096 | 3.387395 ms | 1.600312 ms |
| B packing, 131072 × 4096 | 2.751979 ms | 1.702812 ms |
| Main scan, OpenCL event time | 89.805 TMAC/s | 90.155 TMAC/s |
| Full scan, shared-GPU wall time | 73.32 TMAC/s | 79.47 TMAC/s |
| Notify to next job start, mean of run medians | 272.46 ms | 110.82 ms |

The two packing rows use 39 alternating trials each. Each kernel was compared with independent scalar indexing over 545,259,520 bytes including padding. A runs once per attempt and B once per job. Even eliminating all of A packing would save less than half a percent of a typical full scan.

An initial version started immediately at 2048² tiles. Its aggregate shared wall rate fell 6.56% over two runs per build. The revised planner starts at 4096² tiles, like the archived worker, and accounts for excess scan time when choosing a smaller panel. The final comparison below used a fresh set of four runs per build. Each run began with five complete 131072² × 4096 scans at a hard synthetic threshold and checked their panel coverage.

| Run in time order | Kernel TMAC/s | Wall TMAC/s | Job switch median (ms) | Verified stress proofs | Dropped before send |
|---|---:|---:|---:|---:|---:|
| Archived 1 | 89.802 | 89.095 | 290.0 | 12 | 0 |
| Candidate 1 | 90.164 | 90.146 | 217.4 | 38 | 0 |
| Candidate 2 | 90.167 | 65.063 | 148.7 | 30 | 3 |
| Archived 2 | 89.805 | 48.432 | 245.7 | 12 | 0 |
| Candidate 3 | 90.141 | 85.732 | 24.3 | 44 | 1 |
| Archived 3 | 89.787 | 91.237 | 254.7 | 12 | 0 |
| Archived 4 | 89.824 | 85.281 | 299.5 | 12 | 0 |
| Candidate 4 | 90.148 | 81.914 | 52.8 | 52 | 1 |

The SHA-256 values below identify the tested Windows executables.

- Archived worker `10f98c7185d639308f27fbdc9f35382c66586df9c4382dd3a7562c5e03170dfd`
- Candidate `76f1cbcb02ea450329843013f513bcabfe48b570f12f7749eaf5430fb2a61e8b`

The scan rate averages the four per-run kernel rates based on median GPU event times. A panel covers `rows × cols × 16 × 16 × 4096` MACs. The wall rate divides total work by total elapsed time for the same twenty scans per build, including waits and contention. The +8.39% aggregate wall change is sensitive to one slow archived run. The candidate was faster in two out of four neighboring pairs. There is no evidence here of a twofold increase in revenue. Exclusive throughput and live payouts remain unmeasured for the candidate.

Each replay followed the full scans with nine job changes. Short synthetic jobs exercised the smaller 1024² panels. The stress phase uses a deliberately easy target, variable run lengths and one returned hit per panel. Submission counts therefore measure verification coverage only. All 164 candidate proofs passed a separate process running the vendored verifier. The candidate dropped five obsolete snapshots and zero received proofs crossed a notify in the final comparison. Every run required rejection of the first proof against a changed header. These checks cover plain proofs. They do not establish public pool acceptance or on-chain settlement.

The separate historical-target run used compact difficulty `0x1a07fff8`, matching the unscaled share target from the archived jobs through height 155769. The candidate produced a valid proof on the 113th attempt at that target. The verifier accepted the original synthetic header and rejected the altered header. A single hit does not estimate the long-run rate.

The [two-step DPAS experiment](xe2-budget.md) separately tests whether direct 4-bit or 8-bit repacking could halve the main dot-product steps. It runs on the CPU and does not change the measured miner.

## Algorithm and assumptions

- Four signed noise bytes in [−16,47] are biased with XOR 0x80. Each packed difference plus 64 fits in [1,127]. A 4×4 byte transpose lets a single pair of table reads supply four rows. The A and B writers follow the different packed layouts.
- The 32 milestone XORs for eight tiles occupy 16 registers. One SIMD8 write per milestone feeds paired BLAKE3 directly. The final fold rotates the first 16 words by 13 and XORs in the second block. The key, commitment and target rules are unchanged.
- For a grid with 2^k rows, a work-group index selects one of eight columns in a strip. Odd strips reverse the row index. Other grid shapes retain the existing walk. Lean checks the bit fields, inverse, bounds and uniqueness. A CPU audit regenerates A and B from the noise seeds and replays each cumulative dot product before checking the GPU message. The digest audit alone would miss errors shared by both GPU message copies.
- At an estimated 49 ms per 2048² panel, the two-deep pipeline balances dispatch cost against wasted work at a notify. It uses the median of up to five prior job intervals after three observations. The approximate cost for panel time t and job interval H in milliseconds is `d/t + 1.5*t/H`. The first term accounts for dispatch and the kernel tail. The planner estimates d from the median excess per panel on up to five full scans in the last job, bounded between 0.060 and 1 ms. It defaults to 0.060 ms with fewer than three samples. The second term assumes arrival uniformly within one running panel and one queued panel. The model can be inaccurate under contention or for irregular job arrivals. To hold the previous geometry, pass `--row-period-batch 4096 --batch-size 4096`.

Lean proves the arithmetic and address mappings for the stated layouts, and checks the discrete panel choice against the timing model. It does not verify the compiler, the OpenCL driver, the whole C++ implementation or profitability. The integrated 8192² test compares every one of 262,144 tile messages and digests. It checks that the optimized path actually ran.

## Reproduction on Windows

Use a checkout with the pinned vendor sources prepared by `build.ps1`. The commands below keep test outputs in a separate build directory. GPU tests require a B570 at miner index 0. The replay needs Node.js and the Rust example. The Lean checks were run with Lean 4.34.1.

```powershell
$lean = (Get-Command lean -ErrorAction Stop).Source
$build = 'build/xe2-verify'
cmake -S . -B $build -A x64 -DCMAKE_BUILD_TYPE=Release -DARC_GPU_TESTS=ON "-DLEAN_EXECUTABLE=$lean"
cmake --build $build --config Release --parallel 5
ctest --test-dir $build -C Release --output-on-failure
cargo test --release --locked --manifest-path rust/cp-proof-ffi/Cargo.toml
cargo build --release --locked --manifest-path rust/cp-proof-ffi/Cargo.toml --example verify_replay
& "$build/Release/arc_pack_test.exe" B570 131072 39 "$build/Release/kernels"
node tools/xe2_replay.mjs "$build/Release/arc-pearl-miner.exe" 5
node tools/xe2_replay.mjs "$build/Release/arc-pearl-miner.exe" 3 --historical
```

To compare with a saved worker, supply its kernel directory as the final optional argument to `arc_pack_test` and its executable path to the replay. A historical-target search is stochastic and bounded. It may finish without a hit. For reproducible wall-time comparisons, reserve the GPU for each test in turn. A simultaneous live worker reduces available GPU time for both.

For rollback keep the previously tested executable and its four matching kernel files together. The new source build can independently disable the word-major path with `ARC_WORD_MAJOR=0` or the fixed walk with `ARC_STRIP8=0`. These switches leave other optimizations enabled.
