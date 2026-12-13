//! Production Rust FFI for Plan A (Zero-Hazard nb-Shifted 3xDPAS + DP4A Graph-Cycle
//! Compression with h=2, w=64, K=2048, r=128, V3 Salted).
//!
//! Builds a single zero-allocation power-of-2 all-zero Merkle tree cache per job,
//! grinds S_B dummy-column nonces in O(log N) per trial in parallel (interruptible),
//! derives a_noise_seed + E_AR in microseconds per attempt, and generates exact
//! zk-pow V3 Salted PlainProof base64 strings in < 1 ms without allocating multi-GB buffers.

use std::collections::BTreeSet;
use std::ffi::c_char;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use pearl_blake3::{blake3_digest, Blake3Hasher, MerkleProof, BLAKE3_CHUNK_LEN};
use rayon::prelude::*;
use zk_pow::api::seed::{bind_root_a, bind_root_b};
use zk_pow::circuit::pearl_noise::generate_permutation_matrix;

use crate::mining_config::mining_config_bytes;
use crate::{MatrixMerkleProof, PlainProof};

const PLAN_A_K: usize = 2_048;
const PLAN_A_RANK: usize = 128;
const PLAN_A_TILE_H: usize = 2;
const PLAN_A_TILE_W: usize = 64;
const CHUNKS_PER_ROW: usize = PLAN_A_K / BLAKE3_CHUNK_LEN; // 2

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

type CancelFn = Option<extern "C" fn() -> i32>;

/// Cached all-zero BLAKE3 Merkle layers for `max_rows * 2` chunks under `job_key`.
/// Supports any power-of-2 prefix `rows <= max_rows` (so A and B share ONE tree build!).
struct ZeroTreeCache {
    job_key: [u8; 32],
    max_leaves: usize,
    /// `layers[l]` contains `max_leaves >> l` non-root CVs for `0 <= l < depth_max`.
    layers: Vec<Vec<[u8; 32]>>,
}

impl ZeroTreeCache {
    fn build(max_rows: usize, job_key: [u8; 32], cancel_fn: CancelFn) -> Result<Self, String> {
        let max_leaves = max_rows
            .checked_mul(CHUNKS_PER_ROW)
            .ok_or_else(|| "max_leaves overflow".to_string())?;
        if !max_leaves.is_power_of_two() || max_leaves < 4 {
            return Err(format!("max_leaves ({max_leaves}) must be power of two >= 4"));
        }

        let cancelled = AtomicBool::new(false);
        let check_cancel = || -> bool {
            if cancelled.load(Ordering::Relaxed) {
                return true;
            }
            if let Some(f) = cancel_fn {
                if f() != 0 {
                    cancelled.store(true, Ordering::Relaxed);
                    return true;
                }
            }
            false
        };

        // Hash all zero chunks in parallel using only a static 1 KB zero buffer (zero GB alloc!).
        let zero_chunk = [0u8; BLAKE3_CHUNK_LEN];
        let mut leaf_cvs = vec![[0u8; 32]; max_leaves];
        const SEG: usize = 4096;
        leaf_cvs
            .par_chunks_mut(SEG)
            .enumerate()
            .for_each(|(seg_idx, slice_out)| {
                if check_cancel() {
                    return;
                }
                let hasher = Blake3Hasher::with_key(job_key);
                let base = (seg_idx * SEG) as u64;
                for (i, dst) in slice_out.iter_mut().enumerate() {
                    *dst = hasher.chunk_cv(&zero_chunk, base + i as u64);
                }
            });

        if cancelled.load(Ordering::Relaxed) {
            return Err("cancelled".to_string());
        }

        let mut layers: Vec<Vec<[u8; 32]>> = Vec::new();
        layers.push(leaf_cvs);

        while layers.last().unwrap().len() > 2 {
            if check_cancel() {
                return Err("cancelled".to_string());
            }
            let prev = layers.last().unwrap();
            let next_len = prev.len() / 2;
            let mut next = vec![[0u8; 32]; next_len];
            next.par_chunks_mut(1024)
                .enumerate()
                .for_each(|(seg_idx, out)| {
                    let hasher = Blake3Hasher::with_key(job_key);
                    let base = seg_idx * 1024;
                    for (i, dst) in out.iter_mut().enumerate() {
                        let p = (base + i) * 2;
                        *dst = hasher.parent_cv(&prev[p], &prev[p + 1]);
                    }
                });
            layers.push(next);
        }

        Ok(Self {
            job_key,
            max_leaves,
            layers,
        })
    }

    fn right_siblings_for_rows(&self, rows: usize) -> Result<Vec<[u8; 32]>, String> {
        let total_leaves = rows * CHUNKS_PER_ROW;
        if !total_leaves.is_power_of_two() || total_leaves < 4 || total_leaves > self.max_leaves {
            return Err(format!("invalid rows={rows} for ZeroTreeCache"));
        }
        let depth = total_leaves.trailing_zeros() as usize;
        // At level l in 1..depth, the rightmost pair's parent is at index (total_leaves >> l) - 1,
        // so its constant left sibling is at index (total_leaves >> l) - 2.
        let mut sibs = Vec::with_capacity(depth - 1);
        for level in 1..depth {
            let level_len = total_leaves >> level;
            sibs.push(self.layers[level][level_len - 2]);
        }
        Ok(sibs)
    }

    fn root_for_last_row_nonce(
        &self,
        rows: usize,
        nonce: u64,
        right_siblings: &[[u8; 32]],
    ) -> [u8; 32] {
        let total_leaves = rows * CHUNKS_PER_ROW;
        let hasher = Blake3Hasher::with_key(self.job_key);
        let mut first_chunk = [0u8; BLAKE3_CHUNK_LEN];
        first_chunk[..8].copy_from_slice(&nonce.to_le_bytes());
        let c0 = hasher.chunk_cv(&first_chunk, (total_leaves - 2) as u64);
        let c1 = self.layers[0][total_leaves - 1];
        let mut node = hasher.parent_cv(&c0, &c1);
        for (idx, sib) in right_siblings.iter().enumerate() {
            if idx + 1 == right_siblings.len() {
                node = hasher.root_cv(sib, &node);
            } else {
                node = hasher.parent_cv(sib, &node);
            }
        }
        node
    }

    /// Build an exact `MerkleProof` for pure-zero rows (`leaf < total_leaves - 2`)
    /// in the matrix whose last row carries `last_row_nonce` in bytes `0..8`.
    fn build_multileaf_proof(
        &self,
        rows: usize,
        leaf_indices: &[usize],
        last_row_nonce: u64,
    ) -> Result<MerkleProof, String> {
        let total_leaves = rows * CHUNKS_PER_ROW;
        if !total_leaves.is_power_of_two() || total_leaves < 4 || total_leaves > self.max_leaves {
            return Err(format!("invalid rows={rows}"));
        }
        if leaf_indices.is_empty() {
            return Err("empty leaf_indices".to_string());
        }
        let unique: BTreeSet<usize> = leaf_indices.iter().copied().collect();
        if *unique.last().unwrap() >= total_leaves - 2 {
            return Err("requested leaf touches dummy nonce row".to_string());
        }

        let depth = total_leaves.trailing_zeros() as usize;
        let hasher = Blake3Hasher::with_key(self.job_key);

        // Compute the mutated rightmost spine nodes for level 1..=depth
        let mut first_chunk = [0u8; BLAKE3_CHUNK_LEN];
        first_chunk[..8].copy_from_slice(&last_row_nonce.to_le_bytes());
        let c0 = hasher.chunk_cv(&first_chunk, (total_leaves - 2) as u64);
        let c1 = self.layers[0][total_leaves - 1];

        let mut spine = vec![[0u8; 32]; depth + 1];
        spine[1] = hasher.parent_cv(&c0, &c1);
        for level in 1..depth {
            let level_len = total_leaves >> level;
            let left = self.layers[level][level_len - 2];
            if level + 1 == depth {
                spine[level + 1] = hasher.root_cv(&left, &spine[level]);
            } else {
                spine[level + 1] = hasher.parent_cv(&left, &spine[level]);
            }
        }
        let root = spine[depth];

        let sorted_indices: Vec<usize> = unique.iter().copied().collect();
        let leaf_data = vec![[0u8; BLAKE3_CHUNK_LEN]; sorted_indices.len()];

        // Walk level-by-level matching `pearl_blake3::MerkleTree::get_multileaf_proof` exactly!
        let mut siblings = Vec::new();
        let mut current_set = unique;
        let mut level_len = total_leaves;
        let mut level = 0usize;

        while level_len > 1 && !current_set.is_empty() {
            let node_at = |lvl: usize, idx: usize, len: usize| -> [u8; 32] {
                if lvl == 0 && idx == total_leaves - 2 {
                    c0
                } else if lvl > 0 && idx == len - 1 {
                    spine[lvl]
                } else {
                    self.layers[lvl][idx]
                }
            };

            for &i in &current_set {
                if i % 2 == 1 {
                    if !current_set.contains(&(i - 1)) {
                        siblings.push(node_at(level, i - 1, level_len));
                    }
                } else if !current_set.contains(&(i + 1)) && (i + 1) < level_len {
                    siblings.push(node_at(level, i + 1, level_len));
                }
            }

            current_set = current_set.iter().map(|&i| i / 2).collect();
            level_len = level_len.div_ceil(2);
            level += 1;
        }

        Ok(MerkleProof {
            leaf_data,
            leaf_indices: sorted_indices,
            total_leaves,
            root,
            siblings,
        })
    }
}

pub struct CpPlanAJob {
    m_rows: usize,
    n_cols: usize,
    tree: ZeroTreeCache,
    a_right_siblings: Vec<[u8; 32]>,
    best_b_nonce: u64,
    b_noise_seed: [u8; 32],
}

fn graph_rank_128(pairs: &[[u32; 2]]) -> usize {
    let mut p = [0usize; PLAN_A_RANK];
    for (i, slot) in p.iter_mut().enumerate() {
        *slot = i;
    }
    let mut comps = PLAN_A_RANK;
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
    PLAN_A_RANK - comps
}

fn b570_grind_score(rank: usize) -> f64 {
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

fn plan_a_config_bytes() -> Result<[u8; 52], String> {
    let rows: Vec<u32> = (0..PLAN_A_TILE_H as u32).collect();
    let cols: Vec<u32> = (0..PLAN_A_TILE_W as u32).collect();
    mining_config_bytes(PLAN_A_K as u32, PLAN_A_RANK as u16, &rows, &cols)
}

fn write_err(err: *mut c_char, err_cap: usize, msg: &str) {
    if err.is_null() || err_cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), err as *mut u8, n);
        *err.add(n) = 0;
    }
}

impl CpPlanAJob {
    fn init(
        header: &[u8; 76],
        m_rows: usize,
        n_cols: usize,
        grind_trials: usize,
        cancel_fn: CancelFn,
    ) -> Result<(Self, Vec<[u32; 2]>, [u32; 16]), String> {
        let cfg = plan_a_config_bytes()?;
        let mut jk_buf = Vec::with_capacity(76 + 52);
        jk_buf.extend_from_slice(header);
        jk_buf.extend_from_slice(&cfg);
        let job_key = blake3_digest(&jk_buf, None);

        let max_rows = m_rows.max(n_cols);
        let tree = ZeroTreeCache::build(max_rows, job_key, cancel_fn)?;
        let a_right_siblings = tree.right_siblings_for_rows(m_rows)?;
        let b_right_siblings = tree.right_siblings_for_rows(n_cols)?;

        let cancelled = AtomicBool::new(false);
        let trials = grind_trials.max(1);
        const BATCH: usize = 2048;

        let mut best_score = f64::INFINITY;
        let mut best_nonce = 0u64;
        let mut best_ranks = [128u32; 16];
        let mut best_b_seed = [0u8; 32];

        let mut start = 0usize;
        while start < trials {
            if let Some(f) = cancel_fn {
                if f() != 0 {
                    cancelled.store(true, Ordering::Relaxed);
                    break;
                }
            }
            let end = (start + BATCH).min(trials);
            let batch_best = (start as u64..end as u64)
                .into_par_iter()
                .map(|nonce| {
                    let hash_b = tree.root_for_last_row_nonce(n_cols, nonce, &b_right_siblings);
                    let bound_b = bind_root_b(&hash_b, n_cols as u32);
                    let mut buf = [0u8; 64];
                    buf[..32].copy_from_slice(&job_key);
                    buf[32..].copy_from_slice(&bound_b);
                    let b_seed = blake3_digest(&buf, None);
                    let e_bl = generate_permutation_matrix(
                        &SEED_LABEL_B,
                        &b_seed,
                        PLAN_A_K,
                        PLAN_A_RANK,
                    );
                    let mut score = 0.0f64;
                    let mut ranks = [0u32; 16];
                    for ms in 0..16 {
                        let rk = graph_rank_128(&e_bl[ms * PLAN_A_RANK..(ms + 1) * PLAN_A_RANK]);
                        ranks[ms] = rk as u32;
                        score += b570_grind_score(rk);
                    }
                    (score, nonce, ranks, b_seed)
                })
                .reduce(
                    || (f64::INFINITY, 0u64, [128u32; 16], [0u8; 32]),
                    |a, b| if a.0 <= b.0 { a } else { b },
                );

            if batch_best.0 < best_score {
                best_score = batch_best.0;
                best_nonce = batch_best.1;
                best_ranks = batch_best.2;
                best_b_seed = batch_best.3;
            }
            start = end;
        }

        if cancelled.load(Ordering::Relaxed) {
            return Err("cancelled".to_string());
        }

        let e_bl = generate_permutation_matrix(&SEED_LABEL_B, &best_b_seed, PLAN_A_K, PLAN_A_RANK);
        let job = Self {
            m_rows,
            n_cols,
            tree,
            a_right_siblings,
            best_b_nonce: best_nonce,
            b_noise_seed: best_b_seed,
        };
        Ok((job, e_bl, best_ranks))
    }

    fn derive_a(&self, dummy_a_nonce: u64) -> ([u8; 32], Vec<[u32; 2]>) {
        let hash_a =
            self.tree
                .root_for_last_row_nonce(self.m_rows, dummy_a_nonce, &self.a_right_siblings);
        let bound_a = bind_root_a(&hash_a, self.m_rows as u32);
        let mut buf = [0u8; 64];
        buf[..32].copy_from_slice(&self.b_noise_seed);
        buf[32..].copy_from_slice(&bound_a);
        let a_seed = blake3_digest(&buf, None);
        let e_ar = generate_permutation_matrix(&SEED_LABEL_A, &a_seed, PLAN_A_K, PLAN_A_RANK);
        (a_seed, e_ar)
    }

    fn build_proof_b64(
        &self,
        dummy_a_nonce: u64,
        t_rows: usize,
        t_cols: usize,
    ) -> Result<String, String> {
        let row_indices: Vec<usize> = (t_rows..t_rows + PLAN_A_TILE_H).collect();
        let col_indices: Vec<usize> = (t_cols..t_cols + PLAN_A_TILE_W).collect();
        let a_leaves: Vec<usize> = row_indices
            .iter()
            .flat_map(|&r| [r * CHUNKS_PER_ROW, r * CHUNKS_PER_ROW + 1])
            .collect();
        let b_leaves: Vec<usize> = col_indices
            .iter()
            .flat_map(|&c| [c * CHUNKS_PER_ROW, c * CHUNKS_PER_ROW + 1])
            .collect();

        let a_proof = self
            .tree
            .build_multileaf_proof(self.m_rows, &a_leaves, dummy_a_nonce)?;
        let bt_proof =
            self.tree
                .build_multileaf_proof(self.n_cols, &b_leaves, self.best_b_nonce)?;

        let pp = PlainProof {
            m: self.m_rows,
            n: self.n_cols,
            k: PLAN_A_K,
            noise_rank: PLAN_A_RANK,
            a: MatrixMerkleProof {
                proof: a_proof,
                row_indices,
            },
            bt: MatrixMerkleProof {
                proof: bt_proof,
                row_indices: col_indices,
            },
        };
        let raw = bincode::serialize(&pp).map_err(|e| format!("bincode serialize: {e}"))?;
        Ok(STANDARD.encode(&raw))
    }
}

#[no_mangle]
pub unsafe extern "C" fn cp_planA_init_job(
    header_76: *const u8,
    m_rows: u32,
    n_cols: u32,
    grind_trials: u32,
    cancel_fn: CancelFn,
    out_job: *mut *mut CpPlanAJob,
    b_seed_out: *mut u8,
    e_bl_out: *mut u32,
    best_b_nonce_out: *mut u64,
    best_ranks_out: *mut u32,
    err: *mut c_char,
    err_cap: usize,
) -> i32 {
    if header_76.is_null() || out_job.is_null() || b_seed_out.is_null() || e_bl_out.is_null() {
        write_err(err, err_cap, "cp_planA_init_job: null pointer argument");
        return -1;
    }
    *out_job = std::ptr::null_mut();
    let hdr_slice = slice::from_raw_parts(header_76, 76);
    let hdr_arr: [u8; 76] = match hdr_slice.try_into() {
        Ok(a) => a,
        Err(_) => {
            write_err(err, err_cap, "cp_planA_init_job: bad header length");
            return -1;
        }
    };

    match CpPlanAJob::init(
        &hdr_arr,
        m_rows as usize,
        n_cols as usize,
        grind_trials as usize,
        cancel_fn,
    ) {
        Ok((job, e_bl, ranks)) => {
            std::ptr::copy_nonoverlapping(job.b_noise_seed.as_ptr(), b_seed_out, 32);
            let e_slice = slice::from_raw_parts_mut(e_bl_out, PLAN_A_K * 2);
            for (i, &[u, v]) in e_bl.iter().enumerate() {
                e_slice[i * 2] = u;
                e_slice[i * 2 + 1] = v;
            }
            if !best_b_nonce_out.is_null() {
                *best_b_nonce_out = job.best_b_nonce;
            }
            if !best_ranks_out.is_null() {
                std::ptr::copy_nonoverlapping(ranks.as_ptr(), best_ranks_out, 16);
            }
            *out_job = Box::into_raw(Box::new(job));
            0
        }
        Err(e) if e == "cancelled" => 1,
        Err(e) => {
            write_err(err, err_cap, &e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn cp_planA_derive_a(
    job: *const CpPlanAJob,
    dummy_a_nonce: u64,
    a_seed_out: *mut u8,
    e_ar_out: *mut u32,
) -> i32 {
    if job.is_null() || a_seed_out.is_null() || e_ar_out.is_null() {
        return -1;
    }
    let j = &*job;
    let (a_seed, e_ar) = j.derive_a(dummy_a_nonce);
    std::ptr::copy_nonoverlapping(a_seed.as_ptr(), a_seed_out, 32);
    let e_slice = slice::from_raw_parts_mut(e_ar_out, PLAN_A_K * 2);
    for (i, &[u, v]) in e_ar.iter().enumerate() {
        e_slice[i * 2] = u;
        e_slice[i * 2 + 1] = v;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn cp_planA_build_proof_b64(
    job: *const CpPlanAJob,
    dummy_a_nonce: u64,
    t_rows: u32,
    t_cols: u32,
    out_b64: *mut c_char,
    out_cap: usize,
    err: *mut c_char,
    err_cap: usize,
) -> i32 {
    if job.is_null() || out_b64.is_null() || out_cap == 0 {
        write_err(err, err_cap, "cp_planA_build_proof_b64: null argument");
        return -1;
    }
    let j = &*job;
    match j.build_proof_b64(dummy_a_nonce, t_rows as usize, t_cols as usize) {
        Ok(b64) => {
            let bytes = b64.as_bytes();
            if bytes.len() + 1 > out_cap {
                write_err(
                    err,
                    err_cap,
                    &format!("out_b64 buffer too small ({} > {})", bytes.len() + 1, out_cap),
                );
                return -1;
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_b64 as *mut u8, bytes.len());
            *out_b64.add(bytes.len()) = 0;
            0
        }
        Err(e) => {
            write_err(err, err_cap, &e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn cp_planA_free_job(job: *mut CpPlanAJob) {
    if !job.is_null() {
        drop(Box::from_raw(job));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pearl_blake3::MerkleTree;
    use zk_pow::api::proof::IncompleteBlockHeader;
    use zk_pow::ffi::plain_proof::PlainProof as ZkPlainProof;

    use crate::verify::verify_plain_proof_with_pool_target;

    #[test]
    fn zero_tree_cache_matches_full_merkle_tree_across_sizes() {
        let job_key = [0x37u8; 32];
        let cache = ZeroTreeCache::build(128, job_key, None).expect("cache build");

        for &rows in &[64usize, 128usize] {
            let sibs = cache.right_siblings_for_rows(rows).unwrap();
            for &nonce in &[0u64, 1, 9876543210, u64::MAX] {
                let mut raw = vec![0u8; rows * PLAN_A_K];
                raw[(rows - 1) * PLAN_A_K..(rows - 1) * PLAN_A_K + 8]
                    .copy_from_slice(&nonce.to_le_bytes());
                let full_tree = MerkleTree::new(&raw, job_key);
                assert_eq!(
                    cache.root_for_last_row_nonce(rows, nonce, &sibs),
                    full_tree.root(),
                    "root mismatch rows={rows} nonce={nonce}"
                );

                // Check multi-leaf proof equality at multiple row positions (start, middle, near-end)
                for &anchor in &[0usize, 14, rows - 4] {
                    let leaves = [anchor * 2, anchor * 2 + 1, (anchor + 1) * 2, (anchor + 1) * 2 + 1];
                    let fast_p = cache.build_multileaf_proof(rows, &leaves, nonce).unwrap();
                    let full_p = full_tree.get_multileaf_proof(&leaves);
                    assert_eq!(fast_p.root, full_p.root);
                    assert_eq!(fast_p.leaf_indices, full_p.leaf_indices);
                    assert_eq!(fast_p.siblings, full_p.siblings);
                    assert_eq!(fast_p.leaf_data, full_p.leaf_data);
                }
            }
        }
    }

    #[test]
    fn plan_a_job_builds_zk_pow_v3_verified_proof() {
        let mut header = [0u8; 76];
        header[0] = 1;
        header[4..10].copy_from_slice(b"PLANA!");
        let (job, e_bl, ranks) = CpPlanAJob::init(&header, 128, 256, 32, None).expect("init");
        assert_eq!(e_bl.len(), PLAN_A_K);
        assert!(ranks.iter().all(|&r| r <= 128));

        let (_a_seed, e_ar) = job.derive_a(42);
        assert_eq!(e_ar.len(), PLAN_A_K);

        let b64 = job.build_proof_b64(42, 10, 64).expect("build proof");
        let raw = STANDARD.decode(&b64).expect("b64 decode");
        let zk: ZkPlainProof = ZkPlainProof::deserialize_compat(&raw).expect("compat deserialize");
        let block_header = IncompleteBlockHeader::from_bytes(&header).unwrap();

        let factor = primitive_types::U256::from(2u64 * 64 * (PLAN_A_K as u64 / 128) * 128);
        let mut pool_target = [0u8; 32];
        (primitive_types::U256::MAX / factor).to_big_endian(&mut pool_target);
        verify_plain_proof_with_pool_target(&block_header, &zk, &pool_target, 3)
            .expect("zk-pow V3 Salted verify");
    }
}
