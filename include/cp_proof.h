#ifndef CP_PROOF_H
#define CP_PROOF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* tile_layout for cp_proof_build:
 *   0 = BzMiner scattered (8 A rows + 16 B^T rows)
 *   1 = contiguous debug (8 + 16)
 *   2 = CUTLASS Case 10 MMA lane 8x8 interleaved (128x128 CTA, 64 cells/thread)
 *   3 = contiguous 8x8 (8 A rows + 8 B^T rows)
 *   4 = contiguous 4x8 (4 A rows + 8 B^T rows)
 *   5 = contiguous 16x16 (16 A rows + 16 B^T rows)
 *   6 = contiguous 4x64 (4 A rows + 64 B^T rows; Hexagon HVX register-tile half)
 */
#define CP_TILE_LAYOUT_SCATTERED  0
#define CP_TILE_LAYOUT_CONTIGUOUS 1
#define CP_TILE_LAYOUT_CUTLASS    2
#define CP_TILE_LAYOUT_CONTIGUOUS_8x8 3
#define CP_TILE_LAYOUT_CONTIGUOUS_4x8 4
#define CP_TILE_LAYOUT_CONTIGUOUS_16x16 5
#define CP_TILE_LAYOUT_CONTIGUOUS_4x64 6

/* Build plain_proof base64 in-process (Rust/pearl-blake3). Returns 0 on ok, -1 on error.
 * mining_config is retained for ABI compatibility but job_key is derived from tile_layout.
 * bt may be NULL for an all-zero B^T (zero-B); its Merkle sub-roots are cached per job. */
int cp_proof_build(
    const uint8_t* header,
    size_t header_len,
    const uint8_t* mining_config,
    size_t config_len,
    const int8_t* a,
    const int8_t* bt,
    int m,
    int n,
    int k,
    int rank,
    int t_rows,
    int t_cols,
    int tile_layout,
    char* out_b64,
    size_t out_cap,
    char* err,
    size_t err_cap);

/* Proof inputs from device Merkle hashing instead of a host copy of the whole matrix.
 * The device keyed-hash folds every CP_WITNESS_BLOCK_CHUNKS chunks into one 32-byte sub-root. */
#define CP_WITNESS_BLOCK_CHUNKS 256
#define CP_WITNESS_BLOCK_BYTES  (CP_WITNESS_BLOCK_CHUNKS * 1024)
#define CP_WITNESS_MAX_BLOCKS   8

typedef struct CpMatrixWitness {
    const uint8_t* subroots;   /* num_subroots * 32 bytes (unused if the matrix is one block) */
    size_t num_subroots;
    const uint8_t* blocks;     /* num_blocks * CP_WITNESS_BLOCK_BYTES, zero-padded; NULL = all-zero matrix */
    const uint32_t* block_idx; /* block index of each entry in blocks */
    size_t num_blocks;
    const uint8_t* root;       /* optional: 32-byte root the device committed to (checked) */
} CpMatrixWitness;

/* Blocks a proof reads: is_bt=0 → A rows from t_rows (rows=m); is_bt=1 → B^T rows from t_cols
 * (rows=n). Writes sorted indices to out_idx; returns count, or -1 on error. */
int cp_proof_witness_blocks(int tile_layout, int is_bt, int anchor, int rows, int k,
                            uint32_t* out_idx, size_t cap);

/* Same output as cp_proof_build, built from witnesses. A B^T witness with blocks = NULL and
 * num_subroots = 0 is proven as an all-zero matrix from host-cached zero sub-roots. */
int cp_proof_build_witness(
    const uint8_t* header,
    size_t header_len,
    const uint8_t* mining_config,
    size_t config_len,
    const CpMatrixWitness* a,
    const CpMatrixWitness* bt,
    int m,
    int n,
    int k,
    int rank,
    int t_rows,
    int t_cols,
    int tile_layout,
    char* out_b64,
    size_t out_cap,
    char* err,
    size_t err_cap);

/* Stratum v2 ("type":"v2" in the authorize response): gzip a plain_proof.
 * base64-decodes in_b64, gzips the raw bincode bytes (standard gzip stream = zlib
 * wbits 31, default level) and base64-encodes the gzip stream into out_b64.
 * Returns 0 on ok, -1 on error (err filled). */
int cp_proof_gzip_b64(
    const char* in_b64,
    char* out_b64,
    size_t out_cap,
    char* err,
    size_t err_cap);

/* Verify plain_proof base64 against pool share target (32-byte BE U256, unscaled).
 * cert_version: 1/2 = legacy noise seeds, 3 = salted (V3). Returns 0 on ok. */
int cp_proof_verify(
    const uint8_t* header,
    size_t header_len,
    const uint8_t* proof_b64,
    size_t proof_b64_len,
    const uint8_t* pool_target_be,
    uint32_t cert_version,
    char* err,
    size_t err_cap);

/* Plan A (Graph-Cycle 3xDPAS + DP4A, h=2, w=64, K=2048, r=128, V3 Salted) FFI. */
typedef struct CpPlanAJob CpPlanAJob;
typedef int (*CpPlanACancelFn)(void);

/* Build cached all-zero Merkle tree + grind S_B dummy-column nonces in parallel.
 * Returns 0 on ok, 1 on cancelled, -1 on error. */
int cp_planA_init_job(
    const uint8_t* header_76,
    uint32_t m_rows,
    uint32_t n_cols,
    uint32_t grind_trials,
    CpPlanACancelFn cancel_fn,
    CpPlanAJob** out_job,
    uint8_t b_seed_out[32],
    uint32_t* e_bl_out,
    uint64_t* best_b_nonce_out,
    uint32_t best_ranks_out[16],
    char* err,
    size_t err_cap);

/* Derive a_noise_seed[32] and E_AR[2048*2] for dummy_a_nonce in O(log M). */
int cp_planA_derive_a(
    const CpPlanAJob* job,
    uint64_t dummy_a_nonce,
    uint8_t a_seed_out[32],
    uint32_t* e_ar_out);

/* Build exact zk-pow V3 Salted PlainProof base64 for tile (t_rows, t_cols). */
int cp_planA_build_proof_b64(
    const CpPlanAJob* job,
    uint64_t dummy_a_nonce,
    uint32_t t_rows,
    uint32_t t_cols,
    char* out_b64,
    size_t out_cap,
    char* err,
    size_t err_cap);

void cp_planA_free_job(CpPlanAJob* job);

#ifdef __cplusplus
}
#endif

#endif /* CP_PROOF_H */
