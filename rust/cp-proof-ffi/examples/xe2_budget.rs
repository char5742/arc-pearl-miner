//! CPU-only necessary conditions for reducing a 128-term integer dot to
//! two Xe2 DPAS steps. See docs/xe2-budget.md for the scope and proof.
use anyhow::{ensure, Result};
use zk_pow::api::proof::{
    IncompleteBlockHeader, MMAType, MiningConfiguration, PeriodicPattern, PublicProofParams,
    SeedDerivation,
};
use zk_pow::circuit::pearl_noise::{compute_noise_for_indices, MMSlice};

const N: u32 = 131072;
const K: usize = 4096;
const R: usize = 128;
const JOBS: u32 = 8;
const ATTEMPTS: u32 = 64;

// A and B share a prefix of N constant rows. Only A has the changing last
// row. Stream the prefix just once and keep it out of the working set.
fn fixture(job: u32) -> Result<(PublicProofParams, blake3::Hasher)> {
    let mut header = [0; 76];
    header[0] = 1;
    header[4..14].copy_from_slice(b"ARC-REPLAY");
    header[40..44].copy_from_slice(&job.to_le_bytes());
    header[68..72].copy_from_slice(&(1700000000 + job).to_le_bytes());
    header[72..].copy_from_slice(&0x1a07fff8_u32.to_le_bytes());
    let pattern = PeriodicPattern::from_list(&(0..16).collect::<Vec<_>>())?;
    let config = MiningConfiguration {
        common_dim: K as u32,
        rank: R as u16,
        mma_type: MMAType::Int7xInt7ToInt32,
        rows_pattern: pattern,
        cols_pattern: pattern,
        moe: None,
    };
    let mut params = PublicProofParams::new_dummy(
        IncompleteBlockHeader::from_bytes(&header)?,
        SeedDerivation::Salted,
        config,
        N + 1,
        N,
        0,
        0,
    );
    params.sanity_check()?;
    let mut prefix = blake3::Hasher::new_keyed(&params.job_key());
    let chunk = vec![64; 1024 * 1024];
    for _ in 0..N as usize * K / chunk.len() {
        prefix.update(&chunk);
    }
    params.hash_b = *prefix.finalize().as_bytes();
    Ok((params, prefix))
}

// At most 32 per step, plus two unrestricted row and column corrections.
// The cutoff and regularization match TwoDpas.scaledLimit in Lean.
const TAU: i64 = 8192;
const Q: i64 = 1 << 28;
const LIMIT: i128 = 2 + 2 * 32;
type Matrix = Vec<[i32; R]>;

fn checkpoint(noise: &MMSlice, k: usize) -> Matrix {
    noise
        .a
        .iter()
        .map(|a| {
            std::array::from_fn(|j| {
                a[k..k + R]
                    .iter()
                    .zip(&noise.b[j][k..k + R])
                    .map(|(&x, &y)| i32::from(x) * i32::from(y))
                    .sum()
            })
        })
        .collect()
}

// Find a witness X/Q near (C' C + tau² I)^(-1) C' by solving all right-hand
// sides together. The regularizer makes every pivot positive. Floating point
// only proposes X. A poor solution weakens the lower bound.
fn propose(c: &Matrix) -> Matrix {
    let mut system = vec![[0.; 2 * R]; R];
    for (i, row) in system.iter_mut().enumerate() {
        for j in 0..R {
            row[j] = c.iter().map(|v| f64::from(v[i]) * f64::from(v[j])).sum();
            row[R + j] = f64::from(c[j][i]);
        }
        row[i] += (TAU * TAU) as f64;
    }
    for i in 0..R {
        let pivot = system[i][i];
        assert!(pivot > 0. && pivot.is_finite());
        for value in &mut system[i][i..] {
            *value /= pivot;
        }
        let pivot_row = system[i];
        for (j, row) in system.iter_mut().enumerate() {
            if j == i {
                continue;
            }
            let factor = row[i];
            for k in i..2 * R {
                row[k] -= factor * pivot_row[k];
            }
        }
    }
    system
        .iter()
        .map(|row| std::array::from_fn(|j| (row[R + j] * Q as f64).round() as i32))
        .collect()
}

// Compute R*Q² - ||Q I - C X||²_F - tau²||X||²_F exactly. Every integer
// witness is valid, including a rounded solution. Check the input bounds
// explicitly. Each residual fits in 43 magnitude bits. Across 2^14 cells
// the squared errors and regularizer fit comfortably in signed i128.
fn lower_bound(c: &Matrix, x: &Matrix) -> i128 {
    assert_eq!((c.len(), x.len()), (R, R));
    assert!(c
        .iter()
        .flatten()
        .all(|v| v.unsigned_abs() <= 128 * 63 * 63));
    assert!(x.iter().flatten().all(|v| v.unsigned_abs() <= 1 << 16));
    let mut value = R as i128 * i128::from(Q).pow(2);
    for (i, row) in c.iter().enumerate() {
        let mut residual = [0i64; R];
        residual[i] = Q;
        for (&weight, u) in row.iter().zip(x) {
            for (v, &entry) in residual.iter_mut().zip(u) {
                *v -= i64::from(weight) * i64::from(entry);
            }
        }
        for j in 0..R {
            value -=
                i128::from(residual[j]).pow(2) + (i128::from(TAU) * i128::from(x[i][j])).pow(2);
        }
    }
    value
}

fn main() -> Result<()> {
    let indices: Vec<_> = (0..R).collect();
    let mut blocked = 0;
    let mut min_score = (i128::MAX, 0, 0, 0);
    for job in 1..=JOBS {
        let (mut params, prefix) = fixture(job)?;
        let key = params.job_key();
        for attempt in 0..ATTEMPTS {
            let mut last = [0u8; K];
            blake3::Hasher::new()
                .update(b"arc-xe2-budget-v1")
                .update(&attempt.to_le_bytes())
                .finalize_xof()
                .fill(&mut last);
            for x in &mut last {
                *x = (*x & 127).wrapping_sub(64);
            }
            params.hash_a = *prefix.clone().update(&last).finalize().as_bytes();
            let noise =
                compute_noise_for_indices(K, R, params.commitment_hash(key), &indices, &indices);
            for offset in (0..K).step_by(R) {
                let c = checkpoint(&noise, offset);
                let score = lower_bound(&c, &propose(&c));
                min_score = min_score.min((score, job, attempt, offset));
                if score > LIMIT * i128::from(Q).pow(2) {
                    blocked += 1;
                } else {
                    println!("unresolved job={job} attempt={attempt} offset={offset}");
                }
            }
        }
    }
    let total = (JOBS * ATTEMPTS) as usize * (K / R);
    println!(
        "jobs={JOBS} attempts_per_job={ATTEMPTS} checkpoints={total} excluded={blocked} unresolved={}",
        total - blocked
    );
    let (value, job, attempt, offset) = min_score;
    println!(
        "minimum={value}/{} ({:.6}), threshold={LIMIT}, job={job} attempt={attempt} offset={offset}",
        Q * Q, value as f64 / (Q * Q) as f64
    );
    ensure!(blocked == total, "at least one checkpoint is inconclusive");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shifted_diagonal(entry: i32) -> Matrix {
        let mut c = vec![[0; R]; R];
        for (i, row) in c.iter_mut().enumerate() {
            row[(i + 1) % R] = entry;
        }
        c
    }

    #[test]
    fn zero_matrix_and_empty_witness_do_not_exclude() {
        let zero = shifted_diagonal(0);
        assert_eq!(lower_bound(&zero, &propose(&zero)), 0);
        assert_eq!(lower_bound(&shifted_diagonal(10000), &zero), 0);
    }

    #[test]
    fn transposed_witness_for_scaled_permutation() {
        // C = τP, so X = Q Pᵀ/(2τ) and the score is exactly R/2.
        let c = shifted_diagonal(TAU as i32);
        let x = propose(&c);
        let mut expected = vec![[0; R]; R];
        for i in 0..R {
            expected[(i + 1) % R][i] = (Q / (2 * TAU)) as i32;
        }
        assert_eq!(x, expected);
        assert_eq!(lower_bound(&c, &x), 64 * i128::from(Q).pow(2));
        let larger = shifted_diagonal(2 * TAU as i32);
        assert!(lower_bound(&larger, &propose(&larger)) > LIMIT * i128::from(Q).pow(2));
    }

    #[test]
    fn representable_four_bit_product_cannot_trip_cutoff() {
        // A=B=7 times the Sylvester Hadamard matrix of order 128. Both
        // operands fit signed int4 and their product is 128*49 times I.
        let mut c = vec![[0; R]; R];
        for (i, row) in c.iter_mut().enumerate() {
            row[i] = 128 * 49;
        }
        assert!(lower_bound(&c, &propose(&c)) <= LIMIT * i128::from(Q).pow(2));
    }
}
