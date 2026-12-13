#ifndef CP_PLAN_A_ENGINE_H
#define CP_PLAN_A_ENGINE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 1 if Plan A (Graph-Cycle 3xDPAS + DP4A, h=2, w=64, K=2048) should handle
 * this job on the active Intel Xe2 GPU (cert_version == 3, ARC_PLAN_A != "0"). */
int cp_planA_should_use(uint32_t cert_version);

/* Run a full Stratum / mock Pearl V3 job using the Plan A GPU engine.
 * Returns CP_JOB_CANCELLED, CP_JOB_NONE, or CP_JOB_ERROR.
 * Sets *out_share_outcome (CP_SHARE_OUTCOME_*) when a share is processed. */
int cp_planA_mine_job(const uint8_t *header, int hlen, const char *job_id,
                      const char *target_hex, const uint32_t pool_tgt[8],
                      uint32_t cert_version, int sock, int *msg_id,
                      int *out_share_outcome);

/* Release cached OpenCL buffers/context on miner shutdown. */
void cp_planA_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* CP_PLAN_A_ENGINE_H */
