#include "cp_backend_setup.h"
#include "cp_algo.h"
#include "cp_config.h"
#include "cp_fee.h"
#include "cp_noise.h"
#include "cp_proof.h"
#include "cp_state.h"
#include "cp_util.h"
#include "cp_version.h"
#include "cp_worker.h"
#include "cp_onednn_worker.h"

#include <stdio.h>
#include <stdlib.h>

int cp_list_devices(const CpOptions* o)
{
    if(o->ocl_platform >= 0)
        cp_worker_set_onednn_platform(o->ocl_platform);
    if(cp_worker_select(CP_BACKEND_ONEDNN) != 0) return 1;
    const int n = cp_worker_list_devices();
    return n > 0 ? 0 : 1;
}

int cp_apply_backend_options(CpOptions* o)
{
    if(o->backend_sel == CP_BACKEND_NONE)
        o->backend_sel = CP_BACKEND_ONEDNN;
    if(cp_worker_select(o->backend_sel) != 0) return 1;

    if(o->ocl_platform >= 0)
        cp_worker_set_onednn_platform(o->ocl_platform);

    cp_ocl_set_queue_throttle(o->ocl_throttle);
    o->cutlass_fused = 0;
    if(o->step_major_ap < 0) o->step_major_ap = 1;

    cp_worker_apply_backend_defaults();
    return 0;
}

int cp_quantus_backend_init(CpOptions* o)
{
    (void)o;
    fprintf(stderr, "Quantus is not supported in arc-pearl-miner\n");
    return 1;
}

void cp_quantus_backend_shutdown(void) {}

int cp_pearl_backend_setup(CpOptions* o)
{
    cp_worker_apply_backend_defaults();
    cp_worker_set_period_gemm(!o->no_period_gemm);

    if(!o->batch_size_set){
        o->batch_size = CP_ONEDNN_PERIOD_BATCH_DEFAULT;
    }
    if(!o->row_period_batch_set){
        o->row_period_batch = CP_ONEDNN_PERIOD_BATCH_DEFAULT;
    }
    cp_onednn_worker_set_auto_batch(!o->batch_size_set, !o->row_period_batch_set);

    if(o->fused_jackpot < 0) o->fused_jackpot = 1;
    cp_worker_set_period_batch(o->batch_size);
    cp_worker_set_row_period_batch(o->row_period_batch);

    cp_onednn_worker_set_fused_jackpot(o->fused_jackpot);
    if(o->onednn_layout){
        cp_onednn_worker_set_gemm_layout(o->onednn_layout);
    }
    cp_onednn_worker_init(o->devs, o->ndev);
    o->fused_jackpot = cp_onednn_worker_fused_jackpot();
    cp_worker_apply_backend_defaults();
    o->batch_size = cp_onednn_worker_col_period_batch();
    o->row_period_batch = cp_onednn_worker_row_period_batch();

    cp_worker_set_step_major_ap(o->step_major_ap);
    cp_worker_set_cutlass_fused(0);
    pearl_set_cutlass_fused(0);
    g_cutlass_fused = 0;
    cp_worker_set_prepack_mode(o->prepack_mode);
    return 0;
}

void cp_print_pearl_mode(const CpOptions* o)
{
    const int contiguous = cp_worker_uses_contiguous_tiles();
    const int tile_layout = cp_worker_default_tile_layout();
    int row_parts = cp_pp_num_row_parts(g_m_active, contiguous);
    int col_parts = cp_pp_num_col_parts(g_n_active, contiguous);
    const char *tile_layout_name =
        (tile_layout == CP_TILE_LAYOUT_CONTIGUOUS_16x16) ? "contiguous 16x16 blocks"
        : (tile_layout == CP_TILE_LAYOUT_CONTIGUOUS_4x64) ? "contiguous 4x64 blocks"
        : (tile_layout == CP_TILE_LAYOUT_CONTIGUOUS_4x8) ? "contiguous 4x8 blocks"
        : (tile_layout == CP_TILE_LAYOUT_CONTIGUOUS_8x8) ? "contiguous 8x8 blocks"
        : "contiguous 8x16 blocks";
    printf("[mode] miner=arc-pearl-miner %s (0%% dev fee, Intel Arc specialized)\n", CP_VERSION);
    printf("[mode] backend=%s\n", cp_worker_backend_name());
    printf("[mode] plain_proof m=%d n=%d k=%d r=%d (--m %d --n %d)\n",
           g_m_active, g_n_active, K_DIM, R_RANK,
           g_m_active / CP_MATRIX_UNIT, g_n_active / CP_MATRIX_UNIT);
    printf("[mode] tile layout: %s\n", tile_layout_name);
    if(o->fused_jackpot){
        printf("[mode] scan: Intel oneDNN/gemmstone fused GEMM + in-reg XOR/BLAKE3 + GPU jackpot\n");
        printf("[mode] period batch: row=%d col=%d\n", o->row_period_batch, o->batch_size);
    } else {
        const double panel_tiles = (double)o->row_period_batch * (double)o->batch_size;
        const int tile_xor_words = K_DIM / R_RANK;
        printf("[mode] scan: Intel oneDNN/gemmstone GEMM + device fold/BLAKE jackpot\n");
        printf("[mode] period batch: row=%d col=%d (~%.1f MiB tile_xor/panel on GPU)\n",
               o->row_period_batch, o->batch_size,
               panel_tiles * (double)tile_xor_words * (double)sizeof(uint32_t)
                       / (1024.0 * 1024.0));
    }
    {
        const char *layout_msg = o->onednn_layout;
        if(!layout_msg){
            const char *env_layout = getenv("CASE5_GEMM_LAYOUT");
            layout_msg = (env_layout && env_layout[0]) ? env_layout : "TN";
        }
        printf("[mode] device layout %s on Intel GPU\n", layout_msg);
    }
    printf("[mode] hash_tiles=%dx%d (%d total)\n", row_parts, col_parts, row_parts * col_parts);
    printf("[mode] host signal: none (device witness proofs)\n");
    printf("[mode] matrix gen: constant-64 GPU prep (B once/job, A dummy row per nonce)\n");
    printf("[mode] verify=%d dry_run=%d max_nonce=%d mock=%d cert_version=%u%s\n",
           g_plain_verify, g_dry_run, g_max_nonce, g_mock,
           (unsigned)g_cert_version,
           g_cert_version_forced ? " (forced)" : "");
    fflush(stdout);
}
