# Can two DPAS steps replace four?

**For the independent integer updates tested here, no.** A CPU check ruled out two steps for all 16,384 sampled updates. This is a limit on one proposed optimization. It says nothing about the best possible Pearl miner or its revenue.

## What was tested

The rank-128 kernel adds 128 products to each output at each checkpoint. At depth 8 an integer [Intel DPAS instruction](https://github.com/intel/intel-graphics-compiler/blob/master/documentation/visa/instructions/DPAS.md) covers 32 inner positions at 8-bit precision or up to 64 when both operands use at most four bits. A step here counts the contribution to **one output**, regardless of how many outputs the instruction updates in parallel.

The proposed replacement must reproduce every increment exactly over a shared 128×128 block. It can transform each row and column independently and add any row-only and column-only corrections. One wide step may use up to 32 arbitrary rational outer products. One narrow step may use up to 64 unscaled outer products of signed or unsigned four-bit vectors. The check covers two wide steps, two narrow steps, or one of each.

Different encodings for smaller subtiles, shared products across checkpoints, scaled narrow products, modular wraparound, joint transforms mixing different outputs and algorithms computing only the final tile XOR are outside this model. The test does not bound those alternatives.

## Reproduce on CPU

```powershell
lean -DwarningAsError=true formal/TwoDpas.lean
cargo test --locked --release --manifest-path rust/cp-proof-ffi/Cargo.toml --example xe2_budget
cargo run --locked --release --manifest-path rust/cp-proof-ffi/Cargo.toml --example xe2_budget
```

The [Rust example](../rust/cp-proof-ffi/examples/xe2_budget.rs) uses eight synthetic V3 headers and 64 deterministic dummy rows per header. For each job, it streams the 131072 × 4096 constant prefix into keyed BLAKE3 once, then extends a copy for A's extra row. The vendored verifier supplies the salted seeds and the noise for the first 128 rows and columns. Only a 128×128 submatrix is needed to disprove a representation of the full grid. The program uses no network, wallet or GPU.

| Observation | Result |
|---|---:|
| Checkpoints | 8 × 64 × 32 = 16,384 |
| Upper bound for a two-step representation | 66 |
| Smallest witness score divided by Q² | 75.242628 |
| Minimum at job / zero-based attempt / k offset | 1 / 24 / 3584 |
| Inconclusive checkpoints | 0 |

## Why the comparison works

Let C be the checkpoint matrix for the noise-only products. Expanding the constant signal 64 changes C by only a row term and a column term. Centering each four-bit vector on its range midpoint also adds only row and column terms. All such corrections together cost at most two unrestricted outer products.

With τ = 8192 and Q = 2²⁸ the checker evaluates the following integer expression for a witness matrix X. The squared Frobenius norm is the sum of the squares of all entries.

```text
S(C,X) = 128 Q² − ‖Q I − C X‖²_F − τ² ‖X‖²_F
```

[TwoDpas.scaledLimit](../formal/TwoDpas.lean) proves S ≤ 66 Q² for every rational witness whenever C has a representation of the stated form.

1. Project out each unrestricted output vector. This costs at most one unit of normalized score per vector and cannot increase the other vector lengths.
2. For the remaining centered factors the normal equations bound each contribution by the sum of its two squared lengths divided by 4τ. Each length squared is at most 128 × 7.5² = 7200. Thus each contribution is at most 1/2.
3. Either step costs at most 32 units. Two steps plus two correction terms give 66.

The solver uses floating point only to propose an integer X near Q(CᵀC + τ²I)⁻¹Cᵀ. Each exclusion uses an exact integer comparison with 66 Q². A score at or below the threshold is inconclusive. The program reports the location and exits unsuccessfully if any checkpoint is inconclusive. The three controls include a representable four-bit product and a scaled permutation with known score.

Lean verifies the mathematical inequality and arithmetic width bounds. The Rust program generates and evaluates the data. The tests do not amount to a formal verification of Rust, the driver or the mapping from hardware instructions to the mathematical model.
