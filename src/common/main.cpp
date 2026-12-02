#include "cp_config.h"
#include "cp_algo.h"
#include "cp_api.h"
#include "cp_backend_setup.h"
#include "cp_diagnostics.h"
#include "cp_fee.h"
#include "cp_mine.h"
#include "cp_options.h"
#include "cp_pool_session.h"
#include "cp_state.h"
#include "cp_util.h"
#include "cp_worker.h"
#include "arc_igcl.hpp"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

static int g_restore_tuning_on_exit = 0;

static BOOL WINAPI arc_console_ctrl_handler(DWORD ctrl_type)
{
    if(ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT){
        if(g_restore_tuning_on_exit){
            char err[160] = {};
            arc_igcl_reset_tuning(err, (int)sizeof(err));
            g_restore_tuning_on_exit = 0;
        }
    }
    return FALSE;
}
#endif

int main(int argc, char** argv)
{
#ifdef __MINGW32__
    setvbuf(stdout, NULL, _IOLBF, 8192);
#endif

    CpOptions opt;
    {
        const int rc = cp_options_parse(argc, argv, &opt);
        if(rc >= 0) return rc;
    }

    if(opt.algo_sel != CP_ALGO_PEARL){
        fprintf(stderr, "arc-pearl-miner targets Pearl on Intel Arc GPUs only (use --algo pearl)\n");
        return 1;
    }
    if(opt.backend_sel == CP_BACKEND_NONE){
        opt.backend_sel = CP_BACKEND_ONEDNN;
    }
    if(!opt.list_devices && !cp_algo_supports(opt.algo_sel, opt.backend_sel)){
        char pb[64];
        cp_algo_format_backends(opt.algo_sel, pb, (int)sizeof(pb));
        fprintf(stderr,
                "--backend not available in this Intel Arc build (supported: %s)\n", pb);
        return 1;
    }

    cp_worker_set_algo((int)opt.algo_sel);

    if(opt.list_devices)
        return cp_list_devices(&opt);

    if(cp_apply_backend_options(&opt) != 0) return 1;

    {
        const int rc = cp_run_test_modes(&opt);
        if(rc >= 0) return rc;
    }

    const int offline = g_mock || opt.simd_test || opt.prepack_test;
    if(!opt.wallet){
        if(offline){
            opt.wallet = "mock-wallet";
        } else {
            fprintf(stderr, "--wallet required\n");
            return 1;
        }
    }
    if(!offline && (!opt.pool_host || !opt.pool_host[0] || opt.pool_port <= 0)){
        fprintf(stderr, "--pool URI required (e.g. stratum+tcp://host:port), or use --mock\n");
        return 1;
    }
    if(!opt.ndev){ opt.devs[0] = 0; opt.ndev = 1; }

    if(g_mock){
        g_dry_run = 1;
        g_plain_verify = 1;
    }

    strncpy(wallet_global, opt.wallet, sizeof(wallet_global) - 1);
    wallet_global[sizeof(wallet_global) - 1] = 0;

    /* 0% dev fee (MIT). */
    cp_fee_init(wallet_global, 0, CP_ALGO_PEARL);
    cp_api_set_algo(cp_algo_name(opt.algo_sel), NULL);
    if(opt.api_port > 0) cp_api_start(opt.api_bind, opt.api_port);

    if(cp_pearl_backend_setup(&opt) != 0)
        return 1;
    if(opt.simd_test)
        return cp_pearl_simd_test();
    if(opt.prepack_test)
        return cp_prepack_test();

    cp_init_workdir();
    cp_print_pearl_mode(&opt);

    cp_worker_init(opt.devs, opt.ndev);
    if(!cp_worker_is_ready()){
        fprintf(stderr, "[%s] backend init failed; exiting\n", cp_worker_backend_name());
        return 1;
    }
    cp_api_set_algo(NULL, cp_worker_backend_name());
    if(cp_api_device_count() == 0) cp_api_add_device(cp_worker_backend_name(), NULL);

    int igcl_active = 0;
    if(!opt.no_igcl){
        if(arc_igcl_start(NULL) == 0){
            igcl_active = 1;
            if(opt.set_power_limit || opt.set_freq_offset){
                char err[160] = {};
                if(arc_igcl_apply_tuning(opt.set_power_limit, opt.power_limit_pct,
                                         opt.set_freq_offset, opt.freq_offset_mhz,
                                         err, (int)sizeof(err)) == 0){
                    printf("[igcl] applied tuning:");
                    if(opt.set_power_limit) printf(" power_limit=%.1f%%", opt.power_limit_pct);
                    if(opt.set_freq_offset) printf(" freq_offset=%+.0fMHz", opt.freq_offset_mhz);
                    printf("\n");
                    fflush(stdout);
#ifdef _WIN32
                    if(opt.restore_tuning){
                        g_restore_tuning_on_exit = 1;
                        SetConsoleCtrlHandler(arc_console_ctrl_handler, TRUE);
                    }
#endif
                } else {
                    fprintf(stderr, "[igcl] warning: %s (continuing with current GPU settings)\n", err);
                }
            }
        } else if(opt.set_power_limit || opt.set_freq_offset){
            fprintf(stderr, "[igcl] warning: IGCL unavailable; --power-limit/--freq-offset ignored\n");
        }
    }
    {
        const int contiguous = cp_worker_uses_contiguous_tiles();
        const uint64_t t_tiles =
            (uint64_t)cp_pp_num_row_parts(g_m_active, contiguous) *
            (uint64_t)cp_pp_num_col_parts(g_n_active, contiguous);
        cp_fee_set_tiles_per_matrix(t_tiles);
    }
    cp_mine_init_host_buffers();

    int rc = 0;
    if(g_mock){
        rc = cp_mine_mock();
    } else {
        rc = cp_run_pearl_pool(opt.pool_host, opt.pool_port);
        cp_mine_free_host_buffers();
        cp_worker_shutdown();
    }

    if(igcl_active){
        if(opt.restore_tuning){
            char err[160] = {};
            if(arc_igcl_reset_tuning(err, (int)sizeof(err)) == 0){
                printf("[igcl] restored driver default power/clock settings\n");
            }
        }
        arc_igcl_stop();
    }
    return rc;
}
