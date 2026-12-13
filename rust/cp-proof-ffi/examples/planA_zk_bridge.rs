//! End-to-end zk-pow V3 bridge for Plan A (Zero-Hazard nb-Shifted 3xDPAS + DP4A
//! Graph-Cycle Compression with h=2, w=64, k=2048 Clean-Pair Filtering).
//!
//! Usage:
//!   planA_zk_bridge --prep <out_dir> [b_grind_trials]
//!   planA_zk_bridge --verify <in_dir>
//!
//! Runs completely offline on synthetic headers; sends nothing to any pool.

use std::env;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use pearl_blake3::{blake3_digest, Blake3Hasher, MerkleTree, BLAKE3_CHUNK_LEN};
use rayon::prelude::*;
use zk_pow::api::proof::{
    IncompleteBlockHeader, MMAType, MiningConfiguration, PeriodicPattern, PublicProofParams,
    SeedDerivation,
};
use zk_pow::api::proof_utils::{compute_jackpot_hash, CompiledPublicParams};
use zk_pow::api::sanity_checks::check_rank_penalty;
use zk_pow::api::seed::{bind_root_a, bind_root_b};
use zk_pow::api::verify::verify_plain_proof;
use zk_pow::circuit::chip::compute_jackpot;
use zk_pow::circuit::pearl_noise::{
    compute_noise, generate_permutation_matrix, generate_uniform_random_matrix,
};
use zk_pow::ffi::plain_proof::{MatrixMerkleProof, PlainProof};

const M_ROWS: usize = 524_288; // 262,143 pure-zero h=2 pairs + last dummy row (index 524,287)
const N_COLS: usize = 16_384;  // power-of-2 B^T matrix; last col (16,383) is dummy nonce
const N_SCAN: usize = 8_192;   // 128 w=64 pure-zero col tiles scanned on GPU (0..8192)
const K_DIM: usize = 2_048;    // 16 milestones (k = 16*r, zero rank penalty, zero rotl13)
const R_RANK: usize = 128;
const TILE_H: usize = 2;
const TILE_W: usize = 64;

const SEED_LABEL_A: [u8; 32] = {
    let mut r = [0u8; 32];
    let s = b"A_tensor";
    let mut i = 0;
    while i < 8 {
        r[i] = s[i];
        i += 1;
    }
    r
};
const SEED_LABEL_B: [u8; 32] = {
    let mut r = [0u8; 32];
    let s = b"B_tensor";
    let mut i = 0;
    while i < 8 {
        r[i] = s[i];
        i += 1;
    }
    r
};

fn synthetic_header() -> IncompleteBlockHeader {
    IncompleteBlockHeader {
        version: 1,
        prev_block: [0x24; 32],
        merkle_root: [0x5a; 32],
        timestamp: 1_734_000_000,
        nbits: 0x1e0fffff,
    }
}

fn plan_a_config() -> Result<MiningConfiguration> {
    let rows_list: Vec<u32> = (0..TILE_H as u32).collect();
    let cols_list: Vec<u32> = (0..TILE_W as u32).collect();
    Ok(MiningConfiguration {
        common_dim: K_DIM as u32,
        rank: R_RANK as u16,
        mma_type: MMAType::Int7xInt7ToInt32,
        rows_pattern: PeriodicPattern::from_list(&rows_list)?,
        cols_pattern: PeriodicPattern::from_list(&cols_list)?,
        moe: None,
    })
}

/// Precomputed constant left-siblings along the rightmost spine of a power-of-2
/// all-zero Merkle tree so mutating only the last row's first 8 bytes updates
/// the exact counter-dependent BLAKE3 Merkle root in O(log(total_leaves)) time.
struct RightSpineCache {
    job_key: [u8; 32],
    total_leaves: usize,
    last_zero_cv: [u8; 32],
    right_siblings: Vec<[u8; 32]>,
}

impl RightSpineCache {
    fn build(rows: usize, k: usize, job_key: [u8; 32]) -> Result<Self> {
        let chunks_per_row = k / BLAKE3_CHUNK_LEN;
        ensure!(chunks_per_row == 2, "expected k = 2048 (2 chunks per row)");
        let total_leaves = rows * chunks_per_row;
        ensure!(
            total_leaves.is_power_of_two() && total_leaves >= 4,
            "total_leaves must be power of two >= 4"
        );
        let zeros = vec![0u8; rows * k];
        let tree = MerkleTree::new(&zeros, job_key);
        let proof = tree.get_multileaf_proof(&[total_leaves - 2, total_leaves - 1]);
        let expected_siblings = total_leaves.trailing_zeros() as usize - 1;
        ensure!(
            proof.siblings.len() == expected_siblings,
            "unexpected rightmost-spine sibling count: {} != {}",
            proof.siblings.len(),
            expected_siblings
        );
        let hasher = Blake3Hasher::with_key(job_key);
        let zero_chunk = [0u8; BLAKE3_CHUNK_LEN];
        let last_zero_cv = hasher.chunk_cv(&zero_chunk, (total_leaves - 1) as u64);
        Ok(Self {
            job_key,
            total_leaves,
            last_zero_cv,
            right_siblings: proof.siblings,
        })
    }

    fn root_for_last_row_nonce(&self, nonce: u64) -> [u8; 32] {
        let hasher = Blake3Hasher::with_key(self.job_key);
        let mut first_chunk = [0u8; BLAKE3_CHUNK_LEN];
        first_chunk[..8].copy_from_slice(&nonce.to_le_bytes());
        let c0 = hasher.chunk_cv(&first_chunk, (self.total_leaves - 2) as u64);
        let mut node = hasher.parent_cv(&c0, &self.last_zero_cv);
        for (idx, sib) in self.right_siblings.iter().enumerate() {
            if idx + 1 == self.right_siblings.len() {
                node = hasher.root_cv(sib, &node);
            } else {
                node = hasher.parent_cv(sib, &node);
            }
        }
        node
    }
}

fn graph_rank_128(pairs: &[[u32; 2]]) -> usize {
    let mut p = [0usize; R_RANK];
    for (i, slot) in p.iter_mut().enumerate() {
        *slot = i;
    }
    let mut comps = R_RANK;
    for &[u0, v0] in pairs {
        let mut a = u0 as usize;
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        let mut b = v0 as usize;
        while p[b] != b {
            p[b] = p[p[b]];
            b = p[b];
        }
        if a != b {
            p[a] = b;
            comps -= 1;
        }
    }
    R_RANK - comps
}

fn b570_grind_score(rank: usize) -> f64 {
    // Reward spare cycle slack below 104/108 so cycle elimination avoids high-L1 edges
    // while keeping strong B570 kernel speedup!
    if rank <= 96 {
        1.200
    } else if rank <= 100 {
        1.250
    } else if rank <= 102 {
        1.300
    } else if rank <= 104 {
        1.355
    } else if rank <= 106 {
        1.470
    } else if rank <= 108 {
        1.530
    } else {
        1.640
    }
}

fn build_exact_matrix_tree(
    rows: usize,
    k: usize,
    job_key: [u8; 32],
    last_row_nonce: u64,
) -> MerkleTree {
    let mut bytes = vec![0u8; rows * k];
    bytes[(rows - 1) * k..(rows - 1) * k + 8].copy_from_slice(&last_row_nonce.to_le_bytes());
    MerkleTree::new(&bytes, job_key)
}

fn cmd_prep(out_dir: &Path, grind_trials: usize) -> Result<()> {
    fs::create_dir_all(out_dir)?;
    let header = synthetic_header();
    let cfg = plan_a_config()?;
    let job_key = blake3_digest(&[&header.to_bytes()[..], &cfg.to_bytes()[..]].concat(), None);

    // Build exact O(log N) rightmost-spine cache and verify against full MerkleTree::new!
    let b_spine = RightSpineCache::build(N_COLS, K_DIM, job_key)?;
    let check_fast = b_spine.root_for_last_row_nonce(12_345);
    let check_full = build_exact_matrix_tree(N_COLS, K_DIM, job_key, 12_345).root();
    ensure!(
        check_fast == check_full,
        "RightSpineCache root mismatch against full MerkleTree::new"
    );

    // Grind real V3 Salted S_B dummy-column nonces in parallel to find a low-rank b_noise_seed!
    let best = (0..grind_trials as u64)
        .into_par_iter()
        .map(|nonce| {
            let hash_b = b_spine.root_for_last_row_nonce(nonce);
            let bound_b = bind_root_b(&hash_b, N_COLS as u32);
            let b_seed = blake3_digest(&[&job_key[..], &bound_b[..]].concat(), None);
            let e_bl = generate_permutation_matrix(&SEED_LABEL_B, &b_seed, K_DIM, R_RANK);
            let mut score = 0.0f64;
            let mut ranks = [0usize; 16];
            for ms in 0..16 {
                let rk = graph_rank_128(&e_bl[ms * R_RANK..(ms + 1) * R_RANK]);
                ranks[ms] = rk;
                score += b570_grind_score(rk);
            }
            (score, nonce, ranks, hash_b, b_seed)
        })
        .reduce(
            || (f64::INFINITY, 0u64, [128usize; 16], [0u8; 32], [0u8; 32]),
            |a, b| if a.0 <= b.0 { a } else { b },
        );

    let (best_score, best_b_nonce, best_ranks, hash_b, best_b_seed) = best;
    let ideal_speedup = (16.0 * 1.629) / best_score;
    let le108 = best_ranks.iter().filter(|&&rk| rk <= 108).count();
    let le104 = best_ranks.iter().filter(|&&rk| rk <= 104).count();
    println!(
        "[prep] Ground {} real V3 b_noise_seeds -> best_b_nonce={} (<=108: {}/16, <=104: {}/16, ideal_B570={:.4}x) ranks={:?}",
        grind_trials, best_b_nonce, le108, le104, ideal_speedup, best_ranks
    );

    // Compute exact hash_a & a_noise_seed for dummy_a_nonce = 1
    let dummy_a_nonce: u64 = 1;
    let hash_a = build_exact_matrix_tree(M_ROWS, K_DIM, job_key, dummy_a_nonce).root();
    let bound_a = bind_root_a(&hash_a, M_ROWS as u32);
    let a_seed = blake3_digest(&[&best_b_seed[..], &bound_a[..]].concat(), None);

    // Double-check against PublicProofParams::commitment_hash
    let check_pub = PublicProofParams {
        block_header: header,
        seed_derivation: SeedDerivation::Salted,
        mining_config: cfg,
        hash_a,
        hash_b,
        hash_jackpot: [0u8; 32],
        m: M_ROWS as u32,
        n: N_COLS as u32,
        t_rows: 0,
        t_cols: 0,
        moe: None,
    };
    let (chk_b, chk_a) = check_pub.commitment_hash(job_key);
    ensure!(
        chk_b == best_b_seed && chk_a == a_seed,
        "PublicProofParams::commitment_hash mismatch"
    );

    // Generate exact V3 E_AR, E_BL, E_AL (M_ROWS x 128), E_BR (N_SCAN x 128)
    let e_ar = generate_permutation_matrix(&SEED_LABEL_A, &a_seed, K_DIM, R_RANK);
    let e_bl = generate_permutation_matrix(&SEED_LABEL_B, &best_b_seed, K_DIM, R_RANK);
    let a_idx: Vec<usize> = (0..M_ROWS).collect();
    let b_idx: Vec<usize> = (0..N_SCAN).collect();
    let e_al = generate_uniform_random_matrix(&SEED_LABEL_A, &a_seed, &a_idx, R_RANK);
    let e_br = generate_uniform_random_matrix(&SEED_LABEL_B, &best_b_seed, &b_idx, R_RANK);

    let out_path = out_dir.join("planA_job.bin");
    let mut w = BufWriter::new(File::create(&out_path)?);
    w.write_all(&header.to_bytes())?;
    w.write_all(&(M_ROWS as u32).to_le_bytes())?;
    w.write_all(&(N_COLS as u32).to_le_bytes())?;
    w.write_all(&(N_SCAN as u32).to_le_bytes())?;
    w.write_all(&(K_DIM as u32).to_le_bytes())?;
    w.write_all(&(R_RANK as u32).to_le_bytes())?;
    w.write_all(&dummy_a_nonce.to_le_bytes())?;
    w.write_all(&best_b_nonce.to_le_bytes())?;
    w.write_all(&job_key)?;
    w.write_all(&best_b_seed)?;
    w.write_all(&a_seed)?;
    for &[u, v] in &e_ar {
        w.write_all(&u.to_le_bytes())?;
        w.write_all(&v.to_le_bytes())?;
    }
    for &[u, v] in &e_bl {
        w.write_all(&u.to_le_bytes())?;
        w.write_all(&v.to_le_bytes())?;
    }
    for row in &e_al {
        for &v in row {
            w.write_all(&[v as u8])?;
        }
    }
    for col in &e_br {
        for &v in col {
            w.write_all(&[v as u8])?;
        }
    }
    w.flush()?;
    println!("[prep] Wrote real V3 Plan A job to {}", out_path.display());
    Ok(())
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn cmd_verify(in_dir: &Path) -> Result<()> {
    let res_path = in_dir.join("planA_result.bin");
    let mut r = BufReader::new(
        File::open(&res_path).with_context(|| format!("open {}", res_path.display()))?,
    );

    let dummy_a_nonce = read_u64(&mut r)?;
    let dummy_b_nonce = read_u64(&mut r)?;
    let win_t_rows = read_u32(&mut r)? as usize;
    let win_t_cols = read_u32(&mut r)? as usize;
    let mut win_msg = [0u32; 16];
    for w in &mut win_msg {
        *w = read_u32(&mut r)?;
    }
    let mut win_hash = [0u8; 32];
    r.read_exact(&mut win_hash)?;
    let sample_count = read_u32(&mut r)? as usize;
    let mut samples: Vec<(usize, usize, [u32; 16])> = Vec::with_capacity(sample_count);
    for _ in 0..sample_count {
        let tr = read_u32(&mut r)? as usize;
        let tc = read_u32(&mut r)? as usize;
        let mut msg = [0u32; 16];
        for w in &mut msg {
            *w = read_u32(&mut r)?;
        }
        samples.push((tr, tc, msg));
    }

    let header = synthetic_header();
    let cfg = plan_a_config()?;
    let job_key = blake3_digest(&[&header.to_bytes()[..], &cfg.to_bytes()[..]].concat(), None);

    // Build exact Merkle trees from ONLY (header, M_ROWS, N_COLS, K_DIM, dummy_a_nonce, dummy_b_nonce)!
    let tree_a = build_exact_matrix_tree(M_ROWS, K_DIM, job_key, dummy_a_nonce);
    let tree_b = build_exact_matrix_tree(N_COLS, K_DIM, job_key, dummy_b_nonce);

    // 1. Verify ALL `sample_count` GPU-computed compressed tiles against zk-pow's UNCOMPRESSED compute_jackpot!
    let zero_a = vec![vec![0i8; K_DIM]; TILE_H];
    let zero_b = vec![vec![0i8; K_DIM]; TILE_W];
    let mut sample_bad = 0usize;
    for &(tr, tc, gpu_msg) in &samples {
        ensure!(tr + TILE_H <= M_ROWS - 1, "scanned row touches dummy row");
        ensure!(tc + TILE_W <= N_COLS - 1, "scanned col touches dummy col");
        let pub_p = PublicProofParams {
            block_header: header,
            seed_derivation: SeedDerivation::Salted,
            mining_config: cfg,
            hash_a: tree_a.root(),
            hash_b: tree_b.root(),
            hash_jackpot: [0u8; 32],
            m: M_ROWS as u32,
            n: N_COLS as u32,
            t_rows: tr as u32,
            t_cols: tc as u32,
            moe: None,
        };
        let compiled = CompiledPublicParams::from(&pub_p);
        let noise = compute_noise(&compiled);
        let ref_msg = compute_jackpot(&compiled, &zero_a, &zero_b, &noise);
        if ref_msg != gpu_msg {
            sample_bad += 1;
        }
    }
    ensure!(
        sample_bad == 0,
        "GPU Plan A compressed jackpot_msg mismatched zk-pow uncompressed reference on {sample_bad}/{sample_count} tiles"
    );
    println!(
        "[verify] GPU Plan A vs zk-pow uncompressed compute_jackpot: {}/{} tiles BIT-EXACT (0 mismatches)",
        sample_count, sample_count
    );

    // 2. Build full real PlainProof for the GPU-found winning tile and run zk-pow verify_plain_proof + check_rank_penalty!
    let row_indices: Vec<usize> = (win_t_rows..win_t_rows + TILE_H).collect();
    let col_indices: Vec<usize> = (win_t_cols..win_t_cols + TILE_W).collect();
    let a_leaves: Vec<usize> = row_indices
        .iter()
        .flat_map(|&row| [row * 2, row * 2 + 1])
        .collect();
    let b_leaves: Vec<usize> = col_indices
        .iter()
        .flat_map(|&col| [col * 2, col * 2 + 1])
        .collect();

    let pp = PlainProof {
        m: M_ROWS,
        n: N_COLS,
        k: K_DIM,
        noise_rank: R_RANK,
        a: MatrixMerkleProof {
            proof: tree_a.get_multileaf_proof(&a_leaves),
            row_indices,
        },
        bt: MatrixMerkleProof {
            proof: tree_b.get_multileaf_proof(&b_leaves),
            row_indices: col_indices,
        },
        moe: None,
    };

    let (priv_p, mut pub_p) = pp.parse_proof(header, SeedDerivation::Salted)?;
    let compiled = CompiledPublicParams::from(&pub_p);
    let noise = compute_noise(&compiled);
    let ref_win_msg = compute_jackpot(&compiled, &priv_p.s_a, &priv_p.s_b, &noise);
    ensure!(
        ref_win_msg == win_msg,
        "winning tile GPU jackpot_msg != zk-pow compute_jackpot"
    );
    let ref_win_hash = compute_jackpot_hash(&ref_win_msg, compiled.a_noise_seed());
    ensure!(
        ref_win_hash == win_hash,
        "winning tile GPU BLAKE3 hash != zk-pow compute_jackpot_hash"
    );
    pub_p.hash_jackpot = ref_win_hash;

    let target_nbits: u32 = 0x1d00ffff;
    verify_plain_proof(&header, &pp, Some(target_nbits), SeedDerivation::Salted)?;
    check_rank_penalty(&pub_p.mining_config, &pub_p.hash_jackpot, target_nbits)?;

    // 3. Negative tamper control: flip 1 bit in header.timestamp -> MUST REJECT!
    let mut bad_header = header;
    bad_header.timestamp ^= 1;
    let tamper_res =
        verify_plain_proof(&bad_header, &pp, Some(target_nbits), SeedDerivation::Salted);
    ensure!(
        tamper_res.is_err(),
        "tampered header was unexpectedly accepted"
    );

    let bincode_len = bincode::serialize(&pp)?.len();
    println!(
        "[verify] PASS: Winning tile (t_rows={}, t_cols={}) passed full zk-pow V3 Salted verify_plain_proof + check_rank_penalty! (nbits=0x{:08x}, bincode={} B, tampered-header control REJECTED)",
        win_t_rows, win_t_cols, target_nbits, bincode_len
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        bail!("usage: planA_zk_bridge --prep <dir> [trials] | --verify <dir>");
    }
    let dir = Path::new(&args[2]);
    match args[1].as_str() {
        "--prep" => {
            let trials = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(50_000);
            cmd_prep(dir, trials)
        }
        "--verify" => cmd_verify(dir),
        other => bail!("unknown command: {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn right_spine_matches_full_merkle_tree() -> Result<()> {
        let rows = 64usize;
        let k = K_DIM;
        let job_key = [0x42u8; 32];
        let spine = RightSpineCache::build(rows, k, job_key)?;
        for nonce in [0u64, 1, 12_345, 0xdead_beef_cafe_babe, u64::MAX] {
            let fast = spine.root_for_last_row_nonce(nonce);
            let full = build_exact_matrix_tree(rows, k, job_key, nonce).root();
            assert_eq!(fast, full, "mismatch for nonce={nonce}");
        }
        Ok(())
    }

    #[test]
    fn graph_rank_128_counts_cycles_correctly() {
        // Tree on 128 vertices: 127 edges -> rank 127
        let tree: Vec<[u32; 2]> = (0..127).map(|i| [i, i + 1]).collect();
        assert_eq!(graph_rank_128(&tree), 127);

        // 128 edges forming a single 128-cycle -> rank 127 (1 cycle)
        let mut cyc = tree.clone();
        cyc.push([127, 0]);
        assert_eq!(graph_rank_128(&cyc), 127);

        // 32 disjoint 4-cycles (128 edges) -> 32 components -> rank 128 - 32 = 96
        let mut four_cycles = Vec::with_capacity(128);
        for c in 0..32u32 {
            let base = c * 4;
            four_cycles.push([base, base + 1]);
            four_cycles.push([base + 1, base + 2]);
            four_cycles.push([base + 2, base + 3]);
            four_cycles.push([base + 3, base]);
        }
        assert_eq!(graph_rank_128(&four_cycles), 96);
    }
}
