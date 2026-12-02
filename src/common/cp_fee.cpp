#include "cp_fee.h"

#include <stdio.h>
#include <string.h>

/*
 * arc-pearl-miner is MIT-licensed with 0% developer fee.
 * No developer wallets or third-party fee pools are embedded.
 */

static char g_user_wallet[256];
static uint64_t g_tiles_per_matrix = 0;

void cp_fee_init(const char* user_wallet, int enable, CpAlgoId algo)
{
    (void)enable;
    (void)algo;
    g_user_wallet[0] = 0;
    if(user_wallet && user_wallet[0]){
        strncpy(g_user_wallet, user_wallet, sizeof(g_user_wallet) - 1);
        g_user_wallet[sizeof(g_user_wallet) - 1] = 0;
    }
}

void cp_fee_set_tiles_per_matrix(uint64_t tiles_per_matrix)
{
    g_tiles_per_matrix = tiles_per_matrix;
}

void cp_fee_on_authorized(void) {}

const char* cp_fee_wallet(void) { return g_user_wallet; }

void cp_fee_prepare_matrix(void) {}
int cp_fee_next_is_dev(void) { return 0; }
int cp_fee_needs_switch(void) { return 0; }
void cp_fee_note_tiles(uint64_t tiles) { (void)tiles; }

const char* cp_fee_format(uint64_t units, char* buf, int cap)
{
    snprintf(buf, (size_t)cap, "%llu tiles", (unsigned long long)units);
    return buf;
}

uint64_t cp_fee_debt(void) { return 0; }
uint64_t cp_fee_tiles_per_matrix(void) { return g_tiles_per_matrix; }
uint64_t cp_fee_threshold(void) { return 0; }
int cp_fee_enabled(void) { return 0; }
int cp_fee_session_is_dev(void) { return 0; }
void cp_fee_print_mode(void) {}

void cp_fee_session_pool(const char* user_host, int user_port, const char** host, int* port)
{
    if(host) *host = user_host;
    if(port) *port = user_port;
}

int cp_fee_session_on_fee_pool(void) { return 0; }
void cp_fee_session_ok(void) {}
int cp_fee_session_end(void) { return 0; }
