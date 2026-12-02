#include "cp_api.h"
#include "cp_pool_session.h"
#include "cp_config.h"
#include "cp_fee.h"
#include "cp_mine.h"
#include "cp_platform.h"
#include "cp_pool.h"
#include "cp_share_queue.h"
#include "cp_state.h"
#include "cp_util.h"
#include "cp_worker.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_cur_job_key(char* cur_job_key, size_t key_size, const char* job_key)
{
    strncpy(cur_job_key, job_key, key_size - 1);
    cur_job_key[key_size - 1] = 0;
}

static int handle_notify_line(const char* line, int* msg_id, char* cur_job_key, size_t key_size)
{
    char job_id[128] = {0};
    char header_hex[320] = {0};
    char target_hex[80] = {0};
    uint32_t cert_version = 0;
    if(!cp_pool_parse_notify(line, job_id, sizeof(job_id),
                            header_hex, sizeof(header_hex),
                            target_hex, sizeof(target_hex),
                            &cert_version)){
        printf("[pool] mining.notify parse failed\n"); fflush(stdout);
        return CP_JOB_NONE;
    }
    cert_version = cp_resolve_cert_version(cert_version);

    char job_key[320];
    snprintf(job_key, sizeof(job_key), "%s:%.16s", job_id, header_hex);
    if(!strcmp(job_key, cur_job_key)){
        printf("[pool] duplicate notify ignored job=%s\n", job_id); fflush(stdout);
        return CP_JOB_NONE;
    }
    set_cur_job_key(cur_job_key, key_size, job_key);

    uint8_t header[INCOMPLETE_HEADER_BYTES];
    int hlen = cp_hex_to_bytes(header_hex, header, INCOMPLETE_HEADER_BYTES);
    if(hlen != INCOMPLETE_HEADER_BYTES){
        printf("[pool] bad header length %d (need %d)\n", hlen, INCOMPLETE_HEADER_BYTES);
        fflush(stdout);
        return CP_JOB_NONE;
    }

    uint32_t tgt[8];
    memset(tgt, 0, sizeof(tgt));
    if(target_hex[0] && cp_be_target_hex_to_le_words(target_hex, tgt)){
        printf("[job] notify id=%s header=%.16s... pool_target (unscaled) cert_version=%u\n",
               job_id, header_hex, (unsigned)cert_version);
    } else {
        const int bad_target = target_hex[0] != 0;
        target_hex[0] = 0;
        cp_pool_target_from_difficulty(cp_pool_difficulty(), tgt);
        printf("[job] notify id=%s header=%.16s... diff=%.1f (%s) cert_version=%u\n",
               job_id, header_hex, cp_pool_difficulty(),
               bad_target ? "notify target unusable" : "no target in notify",
               (unsigned)cert_version);
    }
    fflush(stdout);

    printf("[pearl] mining job=%s...\n", job_id);
    fflush(stdout);
    int rc = cp_mine_job(header, hlen, job_id, target_hex, tgt, cert_version,
                         cp_pool_socket(), msg_id);
    if(rc == CP_JOB_ERROR) return rc;
    if(rc == CP_JOB_CANCELLED){
        printf("[pearl] job ended (new notify or disconnect)\n"); fflush(stdout);
    } else if(rc == CP_JOB_NONE){
        printf("[pearl] job stopped (max_nonce or error)\n"); fflush(stdout);
    }

    CpPendingJob pj;
    while(rc == CP_JOB_CANCELLED && cp_pool_take_pending_job(&pj)){
        set_cur_job_key(cur_job_key, key_size, pj.job_key);
        printf("[pearl] mining queued job=%s...\n", pj.job_id);
        fflush(stdout);
        rc = cp_mine_job(pj.header, INCOMPLETE_HEADER_BYTES, pj.job_id,
                         pj.target_hex, pj.tgt, pj.cert_version, cp_pool_socket(), msg_id);
        if(rc == CP_JOB_ERROR) return rc;
        if(rc == CP_JOB_CANCELLED){
            printf("[pearl] job ended (new notify or disconnect)\n"); fflush(stdout);
        } else if(rc == CP_JOB_NONE){
            printf("[pearl] job stopped (max_nonce or error)\n"); fflush(stdout);
        }
    }
    return rc;
}

#define CP_RECONNECT_DELAY_MIN_SEC 5
#define CP_RECONNECT_DELAY_MAX_SEC 60
static int g_reconnect_delay_sec = 0;

static void pool_reconnect_wait(void)
{
    const int d = g_reconnect_delay_sec;
    if(d > 0){
        printf("[main] Reconnecting in %d sec...\n", d);
        fflush(stdout);
        cp_sleep(d);
    }
    g_reconnect_delay_sec = d == 0 ? CP_RECONNECT_DELAY_MIN_SEC
                          : (d * 2 < CP_RECONNECT_DELAY_MAX_SEC ? d * 2 : CP_RECONNECT_DELAY_MAX_SEC);
}

static void pool_session_ok(void)
{
    g_reconnect_delay_sec = 0;
}

static void pool_session_connect(const char* pool_host, int pool_port)
{
    while(1){
        pool_reconnect_wait();
        printf("[main] Connecting to %s:%d...\n", pool_host, pool_port);
        fflush(stdout);
        if(cp_pool_connect(pool_host, pool_port)) return;
    }
}

static int pool_session_fatal(void)
{
    printf("[main] stopping: backend or resource failure (see the error above)\n");
    fflush(stdout);
    cp_pool_reader_stop();
    cp_pool_disconnect();
    return 1;
}

int cp_run_quantus_pool(const char* pool_host, int pool_port)
{
    (void)pool_host;
    (void)pool_port;
    fprintf(stderr, "Quantus is not supported in arc-pearl-miner\n");
    return 1;
}

int cp_run_pearl_pool(const char* pool_host, int pool_port)
{
    char cur_job_key[320] = {0};
    int msg_id = 1;

reconnect:
    cp_pool_reader_stop();
    cp_pool_disconnect();
    cp_pool_inbox_clear();
    cp_api_set_pool_connected(0);
    cur_job_key[0] = 0;

    pool_session_connect(pool_host, pool_port);

    if(!cp_pool_send_authorize(msg_id++, cp_fee_wallet(), worker_global, agent_global,
                               pool_pass_global))
        goto reconnect;
    cp_api_set_pool(pool_host, pool_port, 1);

    cp_pool_reader_start();

    while(1){
        char line_buf[65536];
        int got = cp_pool_wait_line(line_buf, sizeof(line_buf), -1);
        if(got < 0){
            printf("[net] Connection lost, reconnecting...\n"); fflush(stdout);
            goto reconnect;
        }
        if(got == 0) continue;

        if(strstr(line_buf, "mining.notify")){
            pool_session_ok();
            int rc = handle_notify_line(line_buf, &msg_id, cur_job_key, sizeof(cur_job_key));
            if(rc == CP_JOB_ERROR) return pool_session_fatal();
            if(cp_pool_conn_lost()) goto reconnect;
            continue;
        }

        if(strstr(line_buf, "mining.set_difficulty")){
            const double d = cp_pool_parse_difficulty(line_buf);
            if(d > 0.0){
                cp_pool_set_difficulty(d);
                printf("[pool] mining.set_difficulty %.0f\n", d); fflush(stdout);
            }
            continue;
        }

        if(strstr(line_buf, "result") || strstr(line_buf, "error")){
            printf("[pool] jsonrpc: %s\n", line_buf); fflush(stdout);
            continue;
        }

        printf("[pool] (unhandled) %s\n", line_buf); fflush(stdout);
    }
}
