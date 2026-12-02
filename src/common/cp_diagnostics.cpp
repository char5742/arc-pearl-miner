#include "cp_diagnostics.h"

#include <stdio.h>

int cp_qpow_selftest(void)
{
    fprintf(stderr, "Quantus self-test is not included in arc-pearl-miner\n");
    return 1;
}

int cp_qpow_simd_test(void)
{
    fprintf(stderr, "Quantus SIMD test is not included in arc-pearl-miner\n");
    return 1;
}

int cp_run_test_modes(CpOptions* o)
{
    if(o->align_test){
        fprintf(stderr, "--align-test is not enabled in this Intel Arc oneDNN build\n");
        return 1;
    }
    if(o->profile_scan){
        fprintf(stderr, "--profile-scan is CUDA-only\n");
        return 1;
    }
    if(o->profile_prep){
        fprintf(stderr, "--profile-prep is not enabled in this Intel Arc oneDNN build\n");
        return 1;
    }
    return -1;
}

int cp_pearl_simd_test(void)
{
    fprintf(stderr, "--simd-test is CPU-backend only\n");
    return 1;
}

int cp_prepack_test(void)
{
    fprintf(stderr, "--prepack-test is CPU-backend only\n");
    return 1;
}
