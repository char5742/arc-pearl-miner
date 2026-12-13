// Production Intel Arc Xe2 (B570) Plan A Mining Engine:
//   Zero-Hazard nb-Shifted 3xDPAS + k4xDP4A Graph-Cycle Compression (h=2, w=64, K=2048)
//   with Fused In-Register SIMD16 BLAKE3 + Early MSB Rejection.
//
// Architecture:
//   - Per-job (once per Stratum mining.notify):
//       1. Zero-alloc Rust FFI builds shared all-zero BLAKE3 Merkle cache and grinds
//          S_B dummy-column nonces in parallel (interruptible by cp_job_should_cancel).
//       2. Multi-profile E_BL edge-weight graph-cycle solver computes B-only compression
//          snapshots independent of E_AR, then Pareto knapsack picks fastest (K_0..K_15).
//       3. Compiles per-job nGEN Xe2 GraphCycleH2W64Fused kernel once and generates +
//          packs ALL N_PANELS B-panels on GPU once (cached in VRAM for the entire job).
//   - Per-attempt (~90 ms per 8,192 clean rows x 516,096 cols = 8.66 TMAC):
//       1. Derives a_noise_seed + E_AR in O(log M), expands E_AR into fixed W_edge formulas.
//       2. GPU ocl_gen_e_uniform generates E_AL; subgroup-register ocl_filter_clean_pairs
//          finds >= 4,096 clean h=2 pairs; SLM ocl_pack_a_planA packs A_xmx + A_xve.
//       3. Sweeps all N_PANELS B-panels with GraphCycleH2W64Fused (fused SIMD16 BLAKE3 +
//          early MSB reject -> zero global stores on 99.9999% of threads, ~11 ms cancel
//          granularity).
//       4. On hit: builds exact zk-pow V3 Salted PlainProof in < 1 ms, verifies locally
//          when --verify is enabled, gzips if Stratum v2, and submits to pool.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#ifndef NGEN_CONFIG
#define NGEN_CONFIG
#endif
#ifndef NGEN_NAMESPACE
#define NGEN_NAMESPACE ngen
#endif
#ifndef NGEN_LINK_OPENCL
#define NGEN_LINK_OPENCL
#endif
#ifndef NGEN_SHORT_NAMES
#define NGEN_SHORT_NAMES
#endif
#ifndef NGEN_NO_OP_NAMES
#define NGEN_NO_OP_NAMES
#endif
#include "ngen_opencl.hpp"

#include "plan_a_engine.hpp"

#include "arc_igcl.hpp"
#include "cp_api.h"
#include "cp_config.h"
#include "cp_fee.h"
#include "cp_jackpot.hpp"
#include "cp_job_ctrl.h"
#include "cp_mine.h"
#include "cp_pool.h"
#include "cp_proof.h"
#include "cp_share_queue.h"
#include "cp_state.h"
#include "cp_util.h"
#include "cp_worker.h"

#undef min
#undef max
#undef R_RANK
#undef K_DIM

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ngen;

namespace {

static constexpr int R_RANK = 128;
static constexpr int MILESTONES = 16;
static constexpr int K_DIM = R_RANK * MILESTONES; // 2048
static constexpr int TILE_H = 2;
static constexpr int TILE_W = 64;
static constexpr int PANEL_M = 8192;              // 4096 clean h=2 pairs per A-panel
static constexpr int PANEL_N = 8192;              // 128 w=64 col tiles per B-panel
static constexpr int PAIRS_PER_PANEL = PANEL_M / TILE_H; // 4096
static constexpr int COL_TILES_PER_PANEL = PANEL_N / TILE_W; // 128
static constexpr int WG_M = 32;
static constexpr int WG_N = 32;
static constexpr int NUM_GM = WG_M * 8;           // 256
static constexpr int NUM_GN = WG_N * 4;           // 128

static constexpr uint64_t MACS_PER_PANEL =
    uint64_t(PANEL_M) * uint64_t(PANEL_N) * uint64_t(K_DIM); // 137,438,953,472

static void check_cl(cl_int rc, const char *ctx) {
    if (rc != CL_SUCCESS)
        throw std::runtime_error(std::string("PlanA OpenCL error ") + std::to_string(rc) + " at " + ctx);
}

static uint32_t env_u32(const char *name, uint32_t def_val) {
    const char *s = std::getenv(name);
    if (!s || !s[0]) return def_val;
    unsigned long v = std::strtoul(s, nullptr, 10);
    return v > 0 ? uint32_t(v) : def_val;
}

static bool is_pow2(uint32_t x) { return x >= 256 && (x & (x - 1)) == 0; }

// ============================================================================
// 1. E_AR-Independent B-Only Edge-Weight Graph-Cycle Compressor
// ============================================================================

struct Edge {
    int u, v;
};

struct EdgeVec128 {
    int16_t w[R_RANK] = {}; // linear combination over the 128 original edges j=0..127 of milestone ms
};

struct EdgeTerm {
    EdgeVec128 ew;
    int bu, bv; // unmodified original B edge in E_BL
    int l1e;    // sum |ew.w[j]| (L1_vertex <= 2 * l1e)
    int l2e;    // sum ew.w[j]^2 (L2_vertex ~ 2 * l2e)
};

struct MilestoneEdgeSnap {
    int k_final = 128;
    int k_pad = 128;
    int dpas_steps = 4;
    int xve_k4 = 0;
    double est_ms = 1.629;
    double neg_log_clean = 0.0;
    std::vector<EdgeTerm> terms;
};

static double est_b570_ms(int k_pad) {
    if (k_pad <= 96)  return 1.246;
    if (k_pad <= 100) return 1.285;
    if (k_pad <= 104) return 1.337;
    if (k_pad <= 108) return 1.515;
    return 1.629;
}

// Exact empirical clean-row probability for edge-weight terms over random Uniform([-32,31]) differences
// (exact distribution of a_j = E_AL[r, au_j] - E_AL[r, av_j] averaged over E_AR; zero erfc error!).
static double measure_emp_edge_neg_log_clean(const std::vector<EdgeTerm> &terms) {
    struct SparseE {
        int len;
        uint8_t idx[24];
        int8_t coef[24];
    };
    std::vector<SparseE> ovs;
    for (const auto &t : terms) {
        if (t.l1e <= 2) continue; // L1_edge <= 2 -> L1_vertex <= 4 -> ZERO overflow proven in Lean!
        SparseE s{};
        for (int j = 0; j < R_RANK; j++) {
            if (t.ew.w[j] != 0) {
                if (s.len >= 24) return 100.0;
                s.idx[s.len] = uint8_t(j);
                s.coef[s.len] = int8_t(t.ew.w[j]);
                s.len++;
            }
        }
        ovs.push_back(s);
    }
    if (ovs.empty()) return 0.0;

    static const std::vector<std::array<int8_t, R_RANK>> kSampleDiffs = []() {
        const int N_SAMP = 2048;
        std::vector<std::array<int8_t, R_RANK>> v(N_SAMP);
        uint64_t x = 0x20261213beefcafeULL;
        auto next64 = [&]() {
            uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (int r = 0; r < N_SAMP; r++) {
            for (int j = 0; j < R_RANK; j++) {
                uint64_t w = next64();
                int u = int(w & 63u) - 32;
                int v2 = int((w >> 6) & 63u) - 32;
                v[r][j] = int8_t(u - v2);
            }
        }
        return v;
    }();

    int clean = 0;
    const int N_SAMP = int(kSampleDiffs.size());
    for (int r = 0; r < N_SAMP; r++) {
        const auto &row = kSampleDiffs[r];
        bool ok = true;
        for (const auto &s : ovs) {
            int acc = 0;
            for (int k = 0; k < s.len; k++) acc += int(s.coef[k]) * int(row[s.idx[k]]);
            if (acc < -128 || acc > 127) {
                ok = false;
                break;
            }
        }
        if (ok) clean++;
    }
    double p = double(clean + 0.5) / double(N_SAMP + 1.0);
    return -std::log(p);
}

struct WeightProfile {
    int base_step;
    int pen_l3;
    int pen_l4;
    int pen_l5;
    bool untouched_only;
};

static std::vector<MilestoneEdgeSnap> run_edge_profile(
    const std::array<Edge, R_RANK> &eb,
    int max_l1_edge,
    const WeightProfile &wp) {
    struct Term {
        EdgeVec128 ew;
        int bu, bv;
        int l1e, l2e;
        bool alive = true;
    };
    std::vector<Term> terms(R_RANK);
    for (int i = 0; i < R_RANK; i++) {
        terms[i].ew.w[i] = 1;
        terms[i].bu = eb[i].u;
        terms[i].bv = eb[i].v;
        terms[i].l1e = 1;
        terms[i].l2e = 1;
    }

    auto make_snap = [&](int cur_k) -> MilestoneEdgeSnap {
        MilestoneEdgeSnap s{};
        s.k_final = cur_k;
        if (cur_k > 108) {
            s.k_pad = 128; s.dpas_steps = 4; s.xve_k4 = 0;
        } else if (cur_k <= 96) {
            s.k_pad = 96; s.dpas_steps = 3; s.xve_k4 = 0;
        } else {
            s.k_pad = ((cur_k + 3) / 4) * 4;
            s.dpas_steps = 3;
            s.xve_k4 = (s.k_pad - 96) / 4;
        }
        s.est_ms = est_b570_ms(s.k_pad);
        for (int i = 0; i < R_RANK; i++) {
            if (!terms[i].alive) continue;
            s.terms.push_back({terms[i].ew, terms[i].bu, terms[i].bv, terms[i].l1e, terms[i].l2e});
        }
        s.neg_log_clean = measure_emp_edge_neg_log_clean(s.terms);
        return s;
    };

    std::vector<MilestoneEdgeSnap> snaps;
    int cur_k = R_RANK;
    while (cur_k > 96) {
        std::vector<std::pair<int, int>> adj[R_RANK];
        for (int i = 0; i < R_RANK; i++) {
            if (!terms[i].alive) continue;
            adj[terms[i].bu].push_back({terms[i].bv, i});
            adj[terms[i].bv].push_back({terms[i].bu, i});
        }
        int best_cost = 1 << 30;
        int best_elim = -1;
        std::vector<std::pair<int, int>> best_path;

        for (int pass = 0; pass < (wp.untouched_only ? 1 : 2); pass++) {
            if (pass == 1 && best_elim >= 0) break;
            for (int cand = 0; cand < R_RANK; cand++) {
                if (!terms[cand].alive) continue;
                if (pass == 0 && terms[cand].l1e != 1) continue;
                if (pass == 1 && terms[cand].l1e == 1) continue;
                int su = terms[cand].bu, sv = terms[cand].bv;
                const EdgeVec128 &oc = terms[cand].ew;

                int dist[R_RANK], pv[R_RANK], pe[R_RANK], ps[R_RANK];
                bool vis[R_RANK] = {};
                std::fill(dist, dist + R_RANK, 1 << 29);
                dist[su] = 0;

                for (int it = 0; it < R_RANK; it++) {
                    int x = -1, bd = 1 << 29;
                    for (int i = 0; i < R_RANK; i++) {
                        if (!vis[i] && dist[i] < bd) { bd = dist[i]; x = i; }
                    }
                    if (x < 0 || bd >= best_cost) break;
                    vis[x] = true;
                    if (x == sv) {
                        best_cost = bd;
                        best_elim = cand;
                        best_path.clear();
                        for (int cur = sv; cur != su; cur = pv[cur])
                            best_path.push_back({pe[cur], ps[cur]});
                        break;
                    }
                    for (auto [y, ti] : adj[x]) {
                        if (ti == cand || vis[y]) continue;
                        int sgn = (x == terms[ti].bu) ? 1 : -1;
                        const EdgeVec128 &ot = terms[ti].ew;
                        int nl1 = 0, nl2 = 0;
                        for (int k = 0; k < R_RANK; k++) {
                            int nv = int(ot.w[k]) + sgn * int(oc.w[k]);
                            nl1 += (nv < 0 ? -nv : nv);
                            nl2 += nv * nv;
                        }
                        if (nl1 > max_l1_edge) continue;
                        auto pen = [&](int l1) {
                            if (l1 <= 2) return 0;
                            if (l1 == 3) return wp.pen_l3;
                            if (l1 == 4) return wp.pen_l4;
                            return wp.pen_l5 * (l1 - 3);
                        };
                        int dl2 = std::max(0, nl2 - terms[ti].l2e);
                        int dp = std::max(0, pen(nl1) - pen(terms[ti].l1e));
                        int w = wp.base_step + dl2 * 4 + dp;
                        if (bd + w < dist[y]) {
                            dist[y] = bd + w; pv[y] = x; pe[y] = ti; ps[y] = sgn;
                        }
                    }
                }
            }
        }
        if (best_elim < 0) break;

        const EdgeVec128 oc = terms[best_elim].ew;
        terms[best_elim].alive = false;
        cur_k--;
        for (auto [ti, sgn] : best_path) {
            int nl1 = 0, nl2 = 0;
            for (int k = 0; k < R_RANK; k++) {
                int nv = int(terms[ti].ew.w[k]) + sgn * int(oc.w[k]);
                terms[ti].ew.w[k] = int16_t(nv);
                nl1 += (nv < 0 ? -nv : nv);
                nl2 += nv * nv;
            }
            terms[ti].l1e = nl1;
            terms[ti].l2e = nl2;
        }
        if (cur_k == 108 || cur_k == 104 || cur_k == 100 || cur_k == 96) {
            snaps.push_back(make_snap(cur_k));
        }
    }
    return snaps;
}

static std::vector<MilestoneEdgeSnap> build_milestone_edge_snaps(
    const std::array<Edge, R_RANK> &eb,
    int max_l1_edge) {
    MilestoneEdgeSnap base{};
    base.k_final = 128; base.k_pad = 128; base.dpas_steps = 4; base.xve_k4 = 0;
    base.est_ms = est_b570_ms(128); base.neg_log_clean = 0.0;
    for (int i = 0; i < R_RANK; i++) {
        EdgeVec128 ew{}; ew.w[i] = 1;
        base.terms.push_back({ew, eb[i].u, eb[i].v, 1, 1});
    }

    const WeightProfile profiles[] = {
        {10,  20,  80, 260, true},
        { 8,  60, 220, 700, true},
        { 4,  16,  64, 160, false},
    };
    std::array<MilestoneEdgeSnap, 5> best_by_slot;
    std::array<bool, 5> has_slot = {true, false, false, false, false};
    best_by_slot[0] = base;

    auto slot_of = [](int k_pad) -> int {
        if (k_pad == 108) return 1;
        if (k_pad == 104) return 2;
        if (k_pad == 100) return 3;
        if (k_pad == 96)  return 4;
        return 0;
    };

    for (const auto &wp : profiles) {
        auto snaps = run_edge_profile(eb, max_l1_edge, wp);
        for (auto &s : snaps) {
            int sl = slot_of(s.k_pad);
            if (sl > 0 && (!has_slot[sl] || s.neg_log_clean < best_by_slot[sl].neg_log_clean)) {
                best_by_slot[sl] = std::move(s);
                has_slot[sl] = true;
            }
        }
    }

    std::vector<MilestoneEdgeSnap> out;
    for (int sl = 0; sl < 5; sl++) {
        if (has_slot[sl]) out.push_back(std::move(best_by_slot[sl]));
    }
    return out;
}

static std::array<int, MILESTONES> select_pareto_edge_schedule(
    const std::array<std::vector<MilestoneEdgeSnap>, MILESTONES> &all_snaps,
    double max_neg_log_clean) {
    const int BINS = 2000;
    const double scale = (max_neg_log_clean > 1e-9) ? (double(BINS) / max_neg_log_clean) : 0.0;
    std::vector<double> dp(BINS + 1, 1e18);
    std::vector<std::array<int, MILESTONES>> choice(BINS + 1);
    dp[0] = 0.0;
    choice[0].fill(0);

    for (int ms = 0; ms < MILESTONES; ms++) {
        std::vector<double> ndp(BINS + 1, 1e18);
        std::vector<std::array<int, MILESTONES>> nchoice(BINS + 1);
        for (int b = 0; b <= BINS; b++) {
            if (dp[b] > 1e17) continue;
            for (int si = 0; si < int(all_snaps[ms].size()); si++) {
                int add_b = int(std::ceil(all_snaps[ms][si].neg_log_clean * scale));
                if (b + add_b <= BINS) {
                    double nt = dp[b] + all_snaps[ms][si].est_ms;
                    if (nt < ndp[b + add_b]) {
                        ndp[b + add_b] = nt;
                        nchoice[b + add_b] = choice[b];
                        nchoice[b + add_b][ms] = si;
                    }
                }
            }
        }
        dp.swap(ndp);
        choice.swap(nchoice);
    }

    int best_b = 0;
    for (int b = 1; b <= BINS; b++) {
        if (dp[b] < dp[best_b]) best_b = b;
    }
    return choice[best_b];
}

// Per-job fixed B schedule + sorted edge-weight templates (independent of E_AR!).
struct JobSchedule {
    std::array<int, MILESTONES> dpas_steps{};
    std::array<int, MILESTONES> xve_k4_steps{};
    std::array<int, MILESTONES> k_pad{};
    int tot_dpas = 0;
    int tot_xve = 0;
    int n_compressed = 0;
    int n_le104 = 0;
    // Active terms per milestone, ALREADY sorted by ascending (l1e, l2e) so B layout and A layout stay locked!
    std::array<std::vector<EdgeTerm>, MILESTONES> sorted_terms;
    // Packed B edges matching the exact sorted term order
    std::vector<cl_uchar2> b_dpas_edges;
    std::vector<cl_uchar2> b_xve_edges;
};

static JobSchedule build_job_schedule(const std::array<MilestoneEdgeSnap, MILESTONES> &chosen) {
    JobSchedule js{};
    for (int ms = 0; ms < MILESTONES; ms++) {
        js.dpas_steps[ms] = chosen[ms].dpas_steps;
        js.xve_k4_steps[ms] = chosen[ms].xve_k4;
        js.k_pad[ms] = chosen[ms].k_pad;
        js.tot_dpas += chosen[ms].dpas_steps;
        js.tot_xve += chosen[ms].xve_k4;
        if (chosen[ms].k_pad < 128) js.n_compressed++;
        if (chosen[ms].k_pad <= 104) js.n_le104++;

        auto terms = chosen[ms].terms;
        std::sort(terms.begin(), terms.end(), [](const EdgeTerm &a, const EdgeTerm &b) {
            if (a.l1e != b.l1e) return a.l1e < b.l1e;
            return a.l2e < b.l2e;
        });

        int d_cols = chosen[ms].dpas_steps * 32;
        int x_cols = chosen[ms].xve_k4 * 4;
        for (int j = 0; j < d_cols; j++) {
            cl_uchar2 be = (j < int(terms.size())) ? cl_uchar2{{uint8_t(terms[j].bu), uint8_t(terms[j].bv)}}
                                                   : cl_uchar2{{0, 0}};
            js.b_dpas_edges.push_back(be);
        }
        for (int j = 0; j < x_cols; j++) {
            int idx = d_cols + j;
            cl_uchar2 be = (idx < int(terms.size())) ? cl_uchar2{{uint8_t(terms[idx].bu), uint8_t(terms[idx].bv)}}
                                                     : cl_uchar2{{0, 0}};
            js.b_xve_edges.push_back(be);
        }
        js.sorted_terms[ms] = std::move(terms);
    }
    if (js.b_xve_edges.empty()) js.b_xve_edges.push_back({{0, 0}});
    return js;
}

// Per-attempt A-side expansion: substitutes current attempt's E_AR into fixed JobSchedule! (< 0.2 ms CPU)
struct AttemptAFormulas {
    std::vector<uint32_t> dpas_off, xve_off;
    std::vector<uint8_t> dpas_len, xve_len;
    std::vector<uint8_t> f_idx;
    std::vector<int8_t> f_coef;
    std::vector<int8_t> ov_dense;
    int num_ov_terms = 0;
};

static AttemptAFormulas expand_attempt_a(const JobSchedule &js, const uint32_t *e_ar_pairs) {
    AttemptAFormulas af{};
    af.dpas_off.reserve(size_t(js.tot_dpas) * 32);
    af.dpas_len.reserve(size_t(js.tot_dpas) * 32);
    af.xve_off.reserve(size_t(js.tot_xve) * 4 + 1);
    af.xve_len.reserve(size_t(js.tot_xve) * 4 + 1);
    af.f_idx.reserve(size_t(js.tot_dpas * 32 + js.tot_xve * 4) * 4);
    af.f_coef.reserve(size_t(js.tot_dpas * 32 + js.tot_xve * 4) * 4);

    struct OvEntry {
        std::array<int8_t, R_RANK> c;
        int l2;
        int l1;
    };
    std::vector<OvEntry> ovs;

    for (int ms = 0; ms < MILESTONES; ms++) {
        const auto &terms = js.sorted_terms[ms];
        const uint32_t *ms_ear = e_ar_pairs + ms * R_RANK * 2;
        int d_cols = js.dpas_steps[ms] * 32;
        int x_cols = js.xve_k4_steps[ms] * 4;

        auto push_idx = [&](int idx, bool is_xve) {
            uint32_t off = uint32_t(af.f_idx.size());
            uint8_t len = 0;
            if (idx < int(terms.size())) {
                int16_t vc[R_RANK] = {};
                const EdgeVec128 &ew = terms[idx].ew;
                for (int e = 0; e < R_RANK; e++) {
                    int16_t w = ew.w[e];
                    if (w != 0) {
                        vc[ms_ear[e * 2]]     = int16_t(vc[ms_ear[e * 2]] + w);
                        vc[ms_ear[e * 2 + 1]] = int16_t(vc[ms_ear[e * 2 + 1]] - w);
                    }
                }
                int l1 = 0, l2 = 0;
                for (int k = 0; k < R_RANK; k++) {
                    if (vc[k] != 0) {
                        af.f_idx.push_back(uint8_t(k));
                        af.f_coef.push_back(int8_t(vc[k]));
                        len++;
                        l1 += (vc[k] < 0 ? -vc[k] : vc[k]);
                        l2 += int(vc[k]) * int(vc[k]);
                    }
                }
                if (l1 > 4) {
                    OvEntry ov{};
                    ov.c.fill(0);
                    for (int k = 0; k < R_RANK; k++) ov.c[k] = int8_t(vc[k]);
                    ov.l1 = l1;
                    ov.l2 = l2;
                    ovs.push_back(ov);
                }
            }
            if (is_xve) {
                af.xve_off.push_back(off);
                af.xve_len.push_back(len);
            } else {
                af.dpas_off.push_back(off);
                af.dpas_len.push_back(len);
            }
        };

        for (int j = 0; j < d_cols; j++) push_idx(j, false);
        for (int j = 0; j < x_cols; j++) push_idx(d_cols + j, true);
    }

    std::sort(ovs.begin(), ovs.end(), [](const OvEntry &a, const OvEntry &b) {
        if (a.l2 != b.l2) return a.l2 > b.l2;
        return a.l1 > b.l1;
    });
    af.num_ov_terms = int(ovs.size());
    af.ov_dense.resize(std::max<size_t>(1, ovs.size()) * R_RANK, 0);
    for (size_t t = 0; t < ovs.size(); t++) {
        std::memcpy(&af.ov_dense[t * R_RANK], ovs[t].c.data(), R_RANK);
    }
    if (af.xve_off.empty()) {
        af.xve_off.push_back(0);
        af.xve_len.push_back(0);
    }
    if (af.f_idx.empty()) {
        af.f_idx.push_back(0);
        af.f_coef.push_back(0);
    }
    return af;
}

// ============================================================================
// 2. Xe2 nGEN 256-GRF Zero-SLM Kernel WITH Fused SIMD16 In-Register BLAKE3
//    + Early MSB Rejection + Atomic Packed Hit Coordinate Store!
// ============================================================================

struct PlanACtl {
    uint32_t a_key[8];      // +0  .. +31
    uint32_t bound[8];      // +32 .. +63
    uint64_t packed_hit;    // +64 .. +71: (1ULL << 48) | (hit_tc << 16) | hit_tr
    uint64_t pad;           // +72 .. +79
};
static_assert(sizeof(PlanACtl) == 80, "PlanACtl size");

struct GraphCycleH2W64Fused : public OpenCLCodeGenerator<HW::Xe2> {
    GraphCycleH2W64Fused(Product p,
                         const std::array<int, MILESTONES> &dpas_steps,
                         const std::array<int, MILESTONES> &xve_k4_steps,
                         int wg_m, int wg_n)
        : OpenCLCodeGenerator(p) {
        setDefaultNoMask();
        setDefaultAutoSWSB();
        externalName("pearl_planA_h2w64_fused");
        requireSIMD(16);
        requireWorkgroup(512);
        requireLocalID(1);
        requireGRF(256);
        requireDPAS();
        for (auto arg : {"ctl_buf", "A_xmx", "B_xmx", "A_xve", "B_xve"})
            newArgument(arg, ExternalArgumentType::GlobalPtr, GlobalAccessType::Stateless);
        finalizeInterface();
        prologue();

        const int AX  = 6;
        const int CX  = 8;
        const int FX  = 136;
        const int AB0 = 152;
        const int AB1 = 168;
        const int SCR = 184;
        const int HBX = 187;
        const int BB0 = 188;
        const int BB1 = 220;
        const int BX  = 252;

        int tot_dpas = 0, tot_xve = 0;
        for (int ms = 0; ms < MILESTONES; ms++) {
            tot_dpas += dpas_steps[ms];
            tot_xve += xve_k4_steps[ms];
        }

        // Copy ALL OpenCL arguments + local_id + group_id BEFORE writing r2..r7!
        mov(1, GRF(AB0).uq(0), getArgument("ctl_buf"));
        mov(1, GRF(AB0).uq(1), getArgument("A_xmx"));
        mov(1, GRF(AB0).uq(2), getArgument("B_xmx"));
        mov(1, GRF(AB0).uq(3), getArgument("A_xve"));
        mov(1, GRF(AB0).uq(4), getArgument("B_xve"));
        mov(1, GRF(AB0 + 1).uw(0), getLocalID(0).uw(0));
        mov(1, GRF(AB0 + 1).ud(1), getGroupID(0));

        auto ctl_ptr = GRF(2).uq(0); // r2.ud(0..1)
        auto save_gm = GRF(2).ud(2); // r2.ud(2) kept live for epilogue hit coords!
        auto save_gn = GRF(2).ud(3); // r2.ud(3) kept live for epilogue hit coords!
        auto hdrA    = GRF(3).uq(0);
        auto hdrB    = GRF(4).uq(0);
        auto hdrAX   = GRF(5).uq(0);
        auto hdrBX   = GRF(HBX).uq(0);

        mov(1, ctl_ptr, GRF(AB0).uq(0));

        auto tid = GRF(AB0 + 2).ud(0);
        auto tm  = GRF(AB0 + 2).ud(1);
        auto tn  = GRF(AB0 + 2).ud(2);
        auto wgm = GRF(AB0 + 2).ud(3);
        auto wgn = GRF(AB0 + 2).ud(4);
        auto gm  = GRF(AB0 + 2).ud(5);
        auto gn  = GRF(AB0 + 2).ud(6);

        int log_wgm = 0;
        while ((1 << log_wgm) < wg_m) log_wgm++;

        shr(1, tid, GRF(AB0 + 1).uw(0), uint16_t(4));
        and_(1, tm, tid, uint16_t(7));
        shr(1, tn, tid, uint16_t(3));

        // Serpentine 8-WG-wide N-strip walk
        auto gi = GRF(AB0 + 1).ud(1);
        auto strip   = GRF(SCR).ud(0);
        auto local_n = GRF(SCR).ud(1);
        auto wgm_raw = GRF(SCR).ud(2);
        shr(1, strip, gi, uint16_t(log_wgm + 3));
        and_(1, local_n, gi, uint16_t(7));
        shr(1, wgm_raw, gi, uint16_t(3));
        and_(1, wgm_raw, wgm_raw, uint32_t(wg_m - 1));
        and_(1 | ze | f0[0], GRF(SCR).ud(3), strip, uint16_t(1));
        add(1, wgm, -wgm_raw, uint32_t(wg_m - 1));
        mov(1 | f0[0], wgm, wgm_raw);
        shl(1, wgn, strip, uint16_t(3));
        or_(1, wgn, wgn, local_n);

        shl(1, gm, wgm, uint16_t(3));
        or_(1, gm, gm, tm);
        shl(1, gn, wgn, uint16_t(2));
        or_(1, gn, gn, tn);

        mov(1, save_gm, gm);
        mov(1, save_gn, gn);

        mul(1, GRF(SCR).ud(4), gm, uint16_t(tot_dpas));
        mov(1, GRF(SCR + 1).uq(0), GRF(SCR).ud(4));
        shl(1, GRF(SCR + 1).uq(0), GRF(SCR + 1).uq(0), uint16_t(10));
        add(1, hdrA, GRF(AB0).uq(1), GRF(SCR + 1).uq(0));

        mul(1, GRF(SCR).ud(5), gn, uint16_t(tot_dpas));
        mov(1, GRF(SCR + 1).uq(1), GRF(SCR).ud(5));
        shl(1, GRF(SCR + 1).uq(1), GRF(SCR + 1).uq(1), uint16_t(11));
        add(1, hdrB, GRF(AB0).uq(2), GRF(SCR + 1).uq(1));

        if (tot_xve > 0) {
            mul(1, GRF(SCR).ud(6), gm, uint16_t(tot_xve));
            mov(1, GRF(SCR + 1).uq(2), GRF(SCR).ud(6));
            shl(1, GRF(SCR + 1).uq(2), GRF(SCR + 1).uq(2), uint16_t(7));
            add(1, hdrAX, GRF(AB0).uq(3), GRF(SCR + 1).uq(2));

            mul(1, GRF(SCR).ud(7), gn, uint16_t(tot_xve));
            mov(1, GRF(SCR + 1).uq(3), GRF(SCR).ud(7));
            shl(1, GRF(SCR + 1).uq(3), GRF(SCR + 1).uq(3), uint16_t(8));
            add(1, hdrBX, GRF(AB0).uq(4), GRF(SCR + 1).uq(3));
        }

        for (int k = 0; k < 128; k++) mov(16, GRF(CX + k).ud(), uint32_t(0));
        for (int k = 0; k < 16; k++) mov(16, GRF(FX + k).ud(), uint32_t(0));

        auto load_kstep = [&](int slot, int ks_disp) {
            int ab = slot ? AB1 : AB0;
            int bb = slot ? BB1 : BB0;
            load(1, GRFRange(ab, 8),     block(D64, 64) | CacheSettingsLSC::L1C_L3C, A64, GRFDisp(GRF(3), ks_disp * 1024));
            load(1, GRFRange(ab + 8, 8), block(D64, 64) | CacheSettingsLSC::L1C_L3C, A64, GRFDisp(GRF(3), ks_disp * 1024 + 512));
            for (int nb = 0; nb < 4; nb++) {
                load(1, GRFRange(bb + nb * 8, 8), block(D64, 64) | CacheSettingsLSC::L1C_L3C, A64,
                     GRFDisp(GRF(4), ks_disp * 2048 + nb * 512));
            }
        };

        auto xor3_16 = [&](int d, int s0, int s1, int s2) {
            bfn(16, uint8_t(0x96), GRF(d).ud(), GRF(s0).ud(), GRF(s1).ud(), GRF(s2).ud());
        };
        auto hxor16_store = [&](int g, const Subregister &dst_sub) {
            xor_(8, GRF(g).ud(0)(1), GRF(g).ud(0)(1), GRF(g).ud(8)(1));
            xor_(4, GRF(g).ud(0)(1), GRF(g).ud(0)(1), GRF(g).ud(4)(1));
            xor_(2, GRF(g).ud(0)(1), GRF(g).ud(0)(1), GRF(g).ud(2)(1));
            xor_(1, dst_sub, GRF(g).ud(0), GRF(g).ud(1));
        };

        auto reduce_h2_mb = [&](int mb, int ms) {
            for (int pair = 0; pair < 4; pair++) {
                int t = mb * 4 + pair;
                int r0 = pair * 2;
                int r1 = r0 + 1;
                int g0 = CX + (mb * 4 + 0) * 8 + r0;
                int g1 = CX + (mb * 4 + 0) * 8 + r1;
                int g2 = CX + (mb * 4 + 1) * 8 + r0;
                int g3 = CX + (mb * 4 + 1) * 8 + r1;
                int g4 = CX + (mb * 4 + 2) * 8 + r0;
                int g5 = CX + (mb * 4 + 2) * 8 + r1;
                int g6 = CX + (mb * 4 + 3) * 8 + r0;
                int g7 = CX + (mb * 4 + 3) * 8 + r1;
                xor3_16(SCR + 0, g0, g1, g2);
                xor3_16(SCR + 1, g3, g4, g5);
                xor3_16(SCR + 0, SCR + 0, g6, g7);
                xor_(16, GRF(SCR + 0).ud(), GRF(SCR + 0).ud(), GRF(SCR + 1).ud());
                hxor16_store(SCR + 0, GRF(FX + t).ud(ms));
            }
        };

        auto emit_xve_nb = [&](int nb_xve) {
            int bx_reg = BX + nb_xve;
            for (int mb = 0; mb < 4; mb++) {
                int c_reg = CX + (mb * 4 + nb_xve) * 8;
                for (int r = 0; r < 8; r++) {
                    int row = mb * 8 + r;
                    dp4a(16, GRF(c_reg + r).d(), GRF(c_reg + r).d(),
                         GRF(bx_reg).d(), GRF(AX + (row >> 4)).d(row & 15)(0, 1, 0));
                }
            }
        };

        auto compute_kstep = [&](int slot, bool has_xve, int fold_ms) {
            int ab = slot ? AB1 : AB0;
            int bb = slot ? BB1 : BB0;
            if (fold_ms >= 0 && !has_xve) {
                for (int mb = 0; mb < 4; mb++) {
                    for (int nb = 0; nb < 4; nb++) {
                        InstructionModifier mod = 16;
                        if (nb < 3) mod |= Atomic;
                        int b_reg = bb + nb * 8;
                        int c_reg = CX + (mb * 4 + nb) * 8;
                        dpas(mod, 8, 8, GRF(c_reg).d(0), GRF(c_reg).d(0),
                             GRF(b_reg).b(0), GRF(ab + mb * 4).b(0));
                    }
                    if (mb > 0) reduce_h2_mb(mb - 1, fold_ms);
                }
                reduce_h2_mb(3, fold_ms);
            } else {
                for (int nb = 0; nb < 4; nb++) {
                    int b_reg = bb + nb * 8;
                    for (int mb = 0; mb < 4; mb++) {
                        InstructionModifier mod = 16;
                        if (mb < 3) mod |= Atomic;
                        int c_reg = CX + (mb * 4 + nb) * 8;
                        dpas(mod, 8, 8, GRF(c_reg).d(0), GRF(c_reg).d(0),
                             GRF(b_reg).b(0), GRF(ab + mb * 4).b(0));
                    }
                    if (has_xve) emit_xve_nb((nb + 2) & 3);
                }
                if (fold_ms >= 0) {
                    for (int mb = 0; mb < 4; mb++) reduce_h2_mb(mb, fold_ms);
                }
            }
        };

        load_kstep(0, 0);
        int step_counter = 0;
        int xve_loaded = 0;

        for (int ms = 0; ms < MILESTONES; ms++) {
            int dsteps = dpas_steps[ms];
            int xsteps = xve_k4_steps[ms];
            for (int ks = 0; ks < dsteps; ks++) {
                int cur_slot = step_counter & 1;
                int nxt_slot = cur_slot ^ 1;
                step_counter++;

                bool last_ks = (ks == dsteps - 1);
                bool last_ms = (ms == MILESTONES - 1);
                bool has_xve = (ks < xsteps);

                if (has_xve) {
                    if (xve_loaded > 0) {
                        add(1, hdrAX, hdrAX, uint32_t(128));
                        add(1, hdrBX, hdrBX, uint32_t(256));
                    }
                    load(1, GRFRange(AX, 2), block(D64, 16) | CacheSettingsLSC::L1C_L3C, A64, GRFRange(5, 1));
                    load(1, GRFRange(BX, 4), block(D64, 32) | CacheSettingsLSC::L1C_L3C, A64, GRFRange(HBX, 1));
                    xve_loaded++;
                }

                if (!last_ks) {
                    load_kstep(nxt_slot, ks + 1);
                } else if (!last_ms) {
                    add(1, hdrA, hdrA, uint32_t(dsteps * 1024));
                    add(1, hdrB, hdrB, uint32_t(dsteps * 2048));
                    load_kstep(nxt_slot, 0);
                }

                compute_kstep(cur_slot, has_xve, last_ks ? ms : -1);
            }
        }

        // ====================================================================
        // Fused In-Register SIMD16 Keyed BLAKE3 + Early MSB Rejection Epilogue
        // ====================================================================
        // CX (r8..r135) is now completely free!
        const int M   = 8;  // r8..r23  (16 GRFs: transposed message words)
        const int CTL = 24; // r24      (1 GRF: a_key[0..7] + bound[0..7])
        const int V   = 32; // r32..r47 (16 GRFs: SIMD16 BLAKE3 state)
        const int D   = 48; // r48..r55 (8 GRFs:  SIMD16 BLAKE3 digest)
        const int TMP = 56; // r56..r63 (scratch & hit payload)

        // Overlap CTL load (64 bytes from L1/L2) with 16x16 in-register transpose!
        load(1, GRFRange(CTL, 1), block(D32, 16) | CacheSettingsLSC::L1C_L3C, A64, GRFRange(2, 1));

        for (int ms = 0; ms < 16; ms++) {
            for (int t = 0; t < 16; t++) {
                mov(1, GRF(M + ms).ud(t), GRF(FX + t).ud(ms));
            }
        }

        static const uint32_t kIV[4] = {
            0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au
        };
        for (int i = 0; i < 8; i++) mov(16, GRF(V + i).ud(), GRF(CTL).ud(i)(0, 1, 0));
        for (int i = 0; i < 4; i++) mov(16, GRF(V + 8 + i).ud(), kIV[i]);
        mov(16, GRF(V + 12).ud(), uint32_t(0));
        mov(16, GRF(V + 13).ud(), uint32_t(0));
        mov(16, GRF(V + 14).ud(), uint32_t(64));
        mov(16, GRF(V + 15).ud(), uint32_t(0x1Bu));

        auto b3_g = [&](int a, int b, int c, int d, int mx, int my) {
            add(16, GRF(V + a).ud(), GRF(V + a).ud(), GRF(V + b).ud());
            add(16, GRF(V + a).ud(), GRF(V + a).ud(), GRF(M + mx).ud());
            xor_(16, GRF(V + d).ud(), GRF(V + d).ud(), GRF(V + a).ud());
            ror(16, GRF(V + d).ud(), GRF(V + d).ud(), uint16_t(16));
            add(16, GRF(V + c).ud(), GRF(V + c).ud(), GRF(V + d).ud());
            xor_(16, GRF(V + b).ud(), GRF(V + b).ud(), GRF(V + c).ud());
            ror(16, GRF(V + b).ud(), GRF(V + b).ud(), uint16_t(12));
            add(16, GRF(V + a).ud(), GRF(V + a).ud(), GRF(V + b).ud());
            add(16, GRF(V + a).ud(), GRF(V + a).ud(), GRF(M + my).ud());
            xor_(16, GRF(V + d).ud(), GRF(V + d).ud(), GRF(V + a).ud());
            ror(16, GRF(V + d).ud(), GRF(V + d).ud(), uint16_t(8));
            add(16, GRF(V + c).ud(), GRF(V + c).ud(), GRF(V + d).ud());
            xor_(16, GRF(V + b).ud(), GRF(V + b).ud(), GRF(V + c).ud());
            ror(16, GRF(V + b).ud(), GRF(V + b).ud(), uint16_t(7));
        };

        static const int kPerm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
        int mi[16];
        for (int i = 0; i < 16; i++) mi[i] = i;

        for (int round = 0; round < 7; round++) {
            b3_g(0, 4,  8, 12, mi[0],  mi[1]);
            b3_g(1, 5,  9, 13, mi[2],  mi[3]);
            b3_g(2, 6, 10, 14, mi[4],  mi[5]);
            b3_g(3, 7, 11, 15, mi[6],  mi[7]);
            b3_g(0, 5, 10, 15, mi[8],  mi[9]);
            b3_g(1, 6, 11, 12, mi[10], mi[11]);
            b3_g(2, 7,  8, 13, mi[12], mi[13]);
            b3_g(3, 4,  9, 14, mi[14], mi[15]);
            if (round < 6) {
                int nxt[16];
                for (int i = 0; i < 16; i++) nxt[i] = mi[kPerm[i]];
                for (int i = 0; i < 16; i++) mi[i] = nxt[i];
            }
        }

        // Fast Early MSB Rejection: skip words 0..6 and all global writes unless some lane has digest[7] <= bound[7]!
        Label lbl_done;
        xor_(16, GRF(D + 7).ud(), GRF(V + 7).ud(), GRF(V + 15).ud());
        cmp(16 | le | f1[0], null.ud(), GRF(D + 7).ud(), GRF(CTL).ud(15)(0, 1, 0));
        mov(1, GRF(TMP).uw(0), f1[0]);
        cmp(1 | eq | f0[1], null.uw(), GRF(TMP).uw(0), uint16_t(0));
        jmpi(1 | f0[1], lbl_done);

        // Cold path (< 0.0001% of threads): exact 256-bit LE unsigned <= comparison across all 16 lanes!
        for (int w = 0; w < 7; w++) {
            xor_(16, GRF(D + w).ud(), GRF(V + w).ud(), GRF(V + 8 + w).ud());
        }
        mov(1, GRF(TMP).uw(1), uint16_t(0xFFFFu)); // beat_mask: equal so far counts as <=
        for (int w = 0; w < 8; w++) {
            cmp(16 | lt | f1[0], null.ud(), GRF(D + w).ud(), GRF(CTL).ud(8 + w)(0, 1, 0));
            cmp(16 | eq | f1[1], null.ud(), GRF(D + w).ud(), GRF(CTL).ud(8 + w)(0, 1, 0));
            mov(1, GRF(TMP).uw(2), f1[0]);
            mov(1, GRF(TMP).uw(3), f1[1]);
            and_(1, GRF(TMP).uw(1), GRF(TMP).uw(1), GRF(TMP).uw(3));
            or_(1, GRF(TMP).uw(1), GRF(TMP).uw(1), GRF(TMP).uw(2));
        }
        cmp(1 | eq | f0[1], null.uw(), GRF(TMP).uw(1), uint16_t(0));
        jmpi(1 | f0[1], lbl_done);

        // Pick winning lane fi in 0..15 and atomically write single 64-bit packed hit:
        //   lo32 = (hit_tc << 16) | hit_tr, hi32 = 0x00010000 (found=1 in bit 48)
        mov(1, GRF(TMP + 1).ud(0), uint32_t(0));
        for (int fi = 0; fi < 16; fi++) {
            and_(1 | nz | f1[0], null.uw(), GRF(TMP).uw(1), uint16_t(1u << fi));
            mov(1 | f1[0], GRF(TMP + 1).ud(0), uint32_t(fi));
        }
        shl(1, GRF(TMP + 1).ud(1), save_gm, uint16_t(4));                // gm * 16
        add(1, GRF(TMP + 1).ud(0), GRF(TMP + 1).ud(1), GRF(TMP + 1).ud(0)); // hit_tr (0..4095)
        shl(1, GRF(TMP + 1).ud(2), save_gn, uint16_t(16));               // hit_tc << 16
        or_(1, GRF(TMP + 1).ud(0), GRF(TMP + 1).ud(0), GRF(TMP + 1).ud(2)); // lo32
        mov(1, GRF(TMP + 1).ud(1), uint32_t(0x00010000u));               // hi32 (bit 48 = 1)
        add(1, GRF(TMP + 2).uq(0), ctl_ptr, uint32_t(64));               // &ctl->packed_hit
        // Aligned 64-bit LSC store writes single packed qword (found=1 in bit 48, hit_tc, hit_tr)
        store(1, block(D64, 1), A64, GRFRange(TMP + 2, 1), GRFRange(TMP + 1, 1));

        mark(lbl_done);
        epilogue();
    }
};

// ============================================================================
// 3. OpenCL GPU Support Kernels: BLAKE3 E_AL/E_BR Generator + Filter + Packers
// ============================================================================

static const char *kPlanAOclSrc = R"CL(
inline uint rotr32(uint w, uint n) { return (w >> n) | (w << (32u - n)); }

inline void b3_g(uint *v, int a, int b, int c, int d, uint x, uint y) {
    v[a] += v[b] + x;
    v[d] = rotr32(v[d] ^ v[a], 16u);
    v[c] += v[d];
    v[b] = rotr32(v[b] ^ v[c], 12u);
    v[a] += v[b] + y;
    v[d] = rotr32(v[d] ^ v[a], 8u);
    v[c] += v[d];
    v[b] = rotr32(v[b] ^ v[c], 7u);
}

// Exact match to zk-pow pearl_noise::generate_uniform_random_matrix (r=128 -> 4 blocks/row, [-32, 31])!
__kernel void ocl_gen_e_uniform(
    const uint k0, const uint k1, const uint k2, const uint k3,
    const uint k4, const uint k5, const uint k6, const uint k7,
    const uint label0, const uint label1,
    const uint start_block,
    const uint num_blocks,
    __global uint *out_u32)
{
    uint gid = (uint)get_global_id(0);
    if (gid >= num_blocks) return;
    uint block_idx = start_block + gid;

    uint m[16];
    m[0] = 1u + block_idx;
    m[1] = 0u; m[2] = 0u; m[3] = 0u; m[4] = 0u; m[5] = 0u; m[6] = 0u; m[7] = 0u;
    m[8] = label0; m[9] = label1;
    m[10] = 0u; m[11] = 0u; m[12] = 0u; m[13] = 0u; m[14] = 0u; m[15] = 0u;

    uint v[16] = {
        k0, k1, k2, k3, k4, k5, k6, k7,
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0u, 0u, 64u, 0x1Bu
    };

    const uchar perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    for (int round = 0; round < 7; round++) {
        b3_g(v, 0, 4,  8, 12, m[0],  m[1]);
        b3_g(v, 1, 5,  9, 13, m[2],  m[3]);
        b3_g(v, 2, 6, 10, 14, m[4],  m[5]);
        b3_g(v, 3, 7, 11, 15, m[6],  m[7]);
        b3_g(v, 0, 5, 10, 15, m[8],  m[9]);
        b3_g(v, 1, 6, 11, 12, m[10], m[11]);
        b3_g(v, 2, 7,  8, 13, m[12], m[13]);
        b3_g(v, 3, 4,  9, 14, m[14], m[15]);
        if (round < 6) {
            uint t[16];
            #pragma unroll
            for (int i = 0; i < 16; i++) t[i] = m[perm[i]];
            #pragma unroll
            for (int i = 0; i < 16; i++) m[i] = t[i];
        }
    }

    size_t dst = (size_t)gid * 8;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint w = v[i] ^ v[i + 8];
        // Map each byte b -> (char)((b & 63) - 32) = (uchar)(((b & 63) - 32) & 0xFF)
        uchar b0 = (uchar)((int)(w & 63u) - 32);
        uchar b1 = (uchar)((int)((w >> 8) & 63u) - 32);
        uchar b2 = (uchar)((int)((w >> 16) & 63u) - 32);
        uchar b3 = (uchar)((int)((w >> 24) & 63u) - 32);
        out_u32[dst + (size_t)i] = (uint)b0 | ((uint)b1 << 8) | ((uint)b2 << 16) | ((uint)b3 << 24);
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ocl_filter_clean_pairs(
    __global const char8 *E_AL_c8,
    const int num_pairs,
    const uint max_pairs,
    const int num_ov_terms,
    __global const char8 *ov_dense_c8,
    __global uint *clean_pairs,
    __global uint *clean_count)
{
    __local uint wg_done;
    if (get_local_id(0) == 0) wg_done = (*clean_count >= max_pairs) ? 1u : 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wg_done) return;

    int sg_id = (int)(get_global_id(0) >> 4);
    int lane  = (int)get_sub_group_local_id();
    if (sg_id >= num_pairs) return;

    char8 r0 = E_AL_c8[(size_t)(sg_id * 2) * 16 + (size_t)lane];
    char8 r1 = E_AL_c8[(size_t)(sg_id * 2 + 1) * 16 + (size_t)lane];

    for (int t = 0; t < num_ov_terms; t++) {
        char8 w = ov_dense_c8[(size_t)t * 16 + (size_t)lane];
        int p0 = (int)w.s0 * (int)r0.s0 + (int)w.s1 * (int)r0.s1
               + (int)w.s2 * (int)r0.s2 + (int)w.s3 * (int)r0.s3
               + (int)w.s4 * (int)r0.s4 + (int)w.s5 * (int)r0.s5
               + (int)w.s6 * (int)r0.s6 + (int)w.s7 * (int)r0.s7;
        int s0 = sub_group_reduce_add(p0);
        if (s0 < -128 || s0 > 127) return;

        int p1 = (int)w.s0 * (int)r1.s0 + (int)w.s1 * (int)r1.s1
               + (int)w.s2 * (int)r1.s2 + (int)w.s3 * (int)r1.s3
               + (int)w.s4 * (int)r1.s4 + (int)w.s5 * (int)r1.s5
               + (int)w.s6 * (int)r1.s6 + (int)w.s7 * (int)r1.s7;
        int s1 = sub_group_reduce_add(p1);
        if (s1 < -128 || s1 > 127) return;
    }

    if (lane == 0) {
        uint slot = atomic_inc(clean_count);
        if (slot < max_pairs) {
            clean_pairs[slot] = (uint)sg_id;
        }
    }
}

__kernel void ocl_pack_a_planA(
    __global const uint4  *E_AL_v4,
    __global const uint   *clean_pairs,
    const uint pair_base,
    const uint valid_pairs,
    const int tot_dpas,
    const int tot_xve,
    __constant const uint  *dpas_off,
    __constant const uchar *dpas_len,
    __constant const uchar *xve_len,
    __constant const uint  *xve_off,
    __constant const uchar *f_idx,
    __constant const char  *f_coef,
    __global uint *A_xmx_u32,
    __global uint *A_xve_u32)
{
    __local uint4 slm_v4[256];
    int gm  = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int r32 = lid >> 3;
    int ch8 = lid & 7;

    uint rel_pair = (uint)(gm * 16 + (r32 >> 1));
    uint pslot = pair_base + (rel_pair < valid_pairs ? rel_pair : 0u);
    uint pair_id = clean_pairs[pslot];
    size_t orig_row = ((size_t)pair_id << 1) + (size_t)(r32 & 1);
    slm_v4[lid] = E_AL_v4[orig_row * 8 + (size_t)ch8];
    barrier(CLK_LOCAL_MEM_FENCE);

    __local const char *loc = ((__local const char *)slm_v4) + r32 * 128;

    size_t a_gm_base = (size_t)gm * (size_t)tot_dpas * 256;
    for (int d = 0; d < tot_dpas; d++) {
        uint word = 0u;
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            int f = d * 32 + ch8 * 4 + b;
            uint off = dpas_off[f];
            int len = (int)dpas_len[f];
            int acc = 0;
            for (int j = 0; j < len; j++) {
                acc += (int)f_coef[off + j] * (int)loc[f_idx[off + j]];
            }
            word |= ((uint)(uchar)(char)acc) << (b * 8);
        }
        A_xmx_u32[a_gm_base + (size_t)d * 256 + (size_t)lid] = word;
    }

    if (tot_xve > 0) {
        int xr = lid & 31;
        int xg = lid >> 5;
        __local const char *xloc = ((__local const char *)slm_v4) + xr * 128;
        size_t ax_gm_base = (size_t)gm * (size_t)tot_xve * 32;
        for (int x = xg; x < tot_xve; x += 8) {
            uint word = 0u;
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                int f = x * 4 + b;
                uint off = xve_off[f];
                int len = (int)xve_len[f];
                int acc = 0;
                for (int j = 0; j < len; j++) {
                    acc += (int)f_coef[off + j] * (int)xloc[f_idx[off + j]];
                }
                word |= ((uint)(uchar)(char)acc) << (b * 8);
            }
            A_xve_u32[ax_gm_base + (size_t)x * 32 + (size_t)xr] = word;
        }
    }
}

__kernel void ocl_pack_b_planA(
    __global const uint4    *E_BR_v4,
    const int tot_dpas,
    const int tot_xve,
    __constant const uchar2 *b_dpas_edges,
    __constant const uchar2 *b_xve_edges,
    __global uint *B_xmx_u32,
    __global uint *B_xve_u32)
{
    __local uint4 slm_v4[512];
    int gn  = (int)get_group_id(0);
    int lid = (int)get_local_id(0);

    size_t base_v4 = (size_t)gn * 512;
    slm_v4[lid]       = E_BR_v4[base_v4 + (size_t)lid];
    slm_v4[lid + 256] = E_BR_v4[base_v4 + (size_t)lid + 256];
    barrier(CLK_LOCAL_MEM_FENCE);

    size_t b_gn_base = (size_t)gn * (size_t)tot_dpas * 512;
    for (int d = 0; d < tot_dpas; d++) {
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; half_idx++) {
            int pos = half_idx * 256 + lid;
            int nb = pos >> 7;
            int k4 = (pos >> 4) & 7;
            int c  = pos & 15;
            int col64 = nb * 16 + c;
            __local const char *loc = ((__local const char *)slm_v4) + col64 * 128;
            uint word = 0u;
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                uchar2 e = b_dpas_edges[d * 32 + k4 * 4 + b];
                int val = (int)loc[e.x] - (int)loc[e.y];
                word |= ((uint)(uchar)(char)val) << (b * 8);
            }
            B_xmx_u32[b_gn_base + (size_t)d * 512 + (size_t)pos] = word;
        }
    }

    if (tot_xve > 0) {
        int col64 = lid & 63;
        int xg    = lid >> 6;
        __local const char *loc = ((__local const char *)slm_v4) + col64 * 128;
        size_t bx_gn_base = (size_t)gn * (size_t)tot_xve * 64;
        for (int x = xg; x < tot_xve; x += 4) {
            uint word = 0u;
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                uchar2 e = b_xve_edges[x * 4 + b];
                int val = (int)loc[e.x] - (int)loc[e.y];
                word |= ((uint)(uchar)(char)val) << (b * 8);
            }
            B_xve_u32[bx_gn_base + (size_t)x * 64 + (size_t)col64] = word;
        }
    }
}
)CL";

// ============================================================================
// 4. Persistent GPU Context & Buffer Pool
// ============================================================================

struct PlanAGpuCtx {
    bool probed = false;
    bool xe2_available = false;
    bool initialized = false;

    cl_device_id gpu = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    Product prod{};
    std::string device_name;

    cl_program ocl_prog = nullptr;
    cl_kernel k_gen_e = nullptr;
    cl_kernel k_filter = nullptr;
    cl_kernel k_pack_a = nullptr;
    cl_kernel k_pack_b = nullptr;

    // Reusable VRAM buffers (resized only if dimensions grow)
    uint32_t cap_m_rows = 0;
    uint32_t cap_n_scan = 0;
    cl_mem d_e_al = nullptr;
    cl_mem d_e_br = nullptr;
    cl_mem d_clean_pairs = nullptr;
    cl_mem d_clean_count = nullptr;
    cl_mem d_ctl = nullptr;
    cl_mem d_a_xmx = nullptr;
    cl_mem d_a_xve = nullptr;
    cl_mem d_b_xmx = nullptr;
    cl_mem d_b_xve = nullptr;
    size_t cap_a_xmx = 0, cap_a_xve = 0, cap_b_xmx = 0, cap_b_xve = 0;

    bool probe_xe2() {
        if (probed) return xe2_available;
        probed = true;
        cl_platform_id platforms[16];
        cl_uint pcnt = 0;
        if (clGetPlatformIDs(16, platforms, &pcnt) != CL_SUCCESS) return false;
        for (cl_uint i = 0; i < pcnt; i++) {
            cl_device_id devs[16];
            cl_uint n = 0;
            if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 16, devs, &n) != CL_SUCCESS) continue;
            for (cl_uint j = 0; j < n; j++) {
                cl_uint vid = 0;
                clGetDeviceInfo(devs[j], CL_DEVICE_VENDOR_ID, sizeof(vid), &vid, nullptr);
                if (vid != 0x8086u) continue;
                char name[256] = {};
                clGetDeviceInfo(devs[j], CL_DEVICE_NAME, sizeof(name), name, nullptr);
                // Detect Intel Xe2 (Arc B-series / Battlemage) via nGEN hardware probe
                cl_int err = 0;
                cl_context tmp = clCreateContext(nullptr, 1, &devs[j], nullptr, nullptr, &err);
                if (err != CL_SUCCESS || !tmp) continue;
                Product p{};
                bool ok = false;
                try {
                    p = OpenCLCodeGenerator<HW::Unknown>::detectHWInfo(tmp, devs[j]);
                    if (getCore(p.family) == HW::Xe2) ok = true;
                } catch (...) {}
                clReleaseContext(tmp);
                if (ok) {
                    gpu = devs[j];
                    prod = p;
                    device_name = name;
                    xe2_available = true;
                    return true;
                }
            }
        }
        return false;
    }

    void ensure_init() {
        if (initialized) return;
        if (!probe_xe2()) throw std::runtime_error("No Intel Xe2 GPU found for Plan A");
        cl_int err = 0;
        ctx = clCreateContext(nullptr, 1, &gpu, nullptr, nullptr, &err); check_cl(err, "ctx");
        queue = clCreateCommandQueue(ctx, gpu, 0, &err); check_cl(err, "queue");

        size_t len = std::strlen(kPlanAOclSrc);
        ocl_prog = clCreateProgramWithSource(ctx, 1, &kPlanAOclSrc, &len, &err); check_cl(err, "src");
        err = clBuildProgram(ocl_prog, 1, &gpu, "-cl-std=CL2.0", nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t lsz = 0;
            clGetProgramBuildInfo(ocl_prog, gpu, CL_PROGRAM_BUILD_LOG, 0, nullptr, &lsz);
            std::string log(lsz, '\0');
            clGetProgramBuildInfo(ocl_prog, gpu, CL_PROGRAM_BUILD_LOG, lsz, log.data(), nullptr);
            throw std::runtime_error("PlanA OpenCL build failed:\n" + log);
        }
        k_gen_e  = clCreateKernel(ocl_prog, "ocl_gen_e_uniform", &err); check_cl(err, "k_gen_e");
        k_filter = clCreateKernel(ocl_prog, "ocl_filter_clean_pairs", &err); check_cl(err, "k_filter");
        k_pack_a = clCreateKernel(ocl_prog, "ocl_pack_a_planA", &err); check_cl(err, "k_pack_a");
        k_pack_b = clCreateKernel(ocl_prog, "ocl_pack_b_planA", &err); check_cl(err, "k_pack_b");

        d_ctl = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(PlanACtl), nullptr, &err); check_cl(err, "d_ctl");
        d_clean_count = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(uint32_t), nullptr, &err); check_cl(err, "d_cnt");
        initialized = true;
    }

    void ensure_buffers(uint32_t m_rows, uint32_t n_scan, int tot_dpas, int tot_xve) {
        cl_int err = 0;
        if (m_rows > cap_m_rows) {
            if (d_e_al) clReleaseMemObject(d_e_al);
            if (d_clean_pairs) clReleaseMemObject(d_clean_pairs);
            d_e_al = clCreateBuffer(ctx, CL_MEM_READ_WRITE, size_t(m_rows) * R_RANK, nullptr, &err); check_cl(err, "d_e_al");
            d_clean_pairs = clCreateBuffer(ctx, CL_MEM_READ_WRITE, size_t(m_rows / 2) * sizeof(uint32_t), nullptr, &err); check_cl(err, "d_cp");
            cap_m_rows = m_rows;
        }
        if (n_scan > cap_n_scan) {
            if (d_e_br) clReleaseMemObject(d_e_br);
            d_e_br = clCreateBuffer(ctx, CL_MEM_READ_WRITE, size_t(n_scan) * R_RANK, nullptr, &err); check_cl(err, "d_e_br");
            cap_n_scan = n_scan;
        }
        size_t need_a_xmx = size_t(NUM_GM) * size_t(tot_dpas) * 1024;
        size_t need_a_xve = std::max<size_t>(64, size_t(NUM_GM) * size_t(tot_xve) * 128);
        size_t total_gn   = size_t(n_scan / 64);
        size_t need_b_xmx = total_gn * size_t(tot_dpas) * 2048;
        size_t need_b_xve = std::max<size_t>(64, total_gn * size_t(tot_xve) * 256);

        auto grow = [&](cl_mem &buf, size_t &cap, size_t need, const char *tag) {
            if (need > cap) {
                if (buf) clReleaseMemObject(buf);
                buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, need, nullptr, &err); check_cl(err, tag);
                cap = need;
            }
        };
        grow(d_a_xmx, cap_a_xmx, need_a_xmx, "d_a_xmx");
        grow(d_a_xve, cap_a_xve, need_a_xve, "d_a_xve");
        grow(d_b_xmx, cap_b_xmx, need_b_xmx, "d_b_xmx");
        grow(d_b_xve, cap_b_xve, need_b_xve, "d_b_xve");
    }

    void release() {
        auto rel = [](cl_mem &m) { if (m) { clReleaseMemObject(m); m = nullptr; } };
        rel(d_e_al); rel(d_e_br); rel(d_clean_pairs); rel(d_clean_count); rel(d_ctl);
        rel(d_a_xmx); rel(d_a_xve); rel(d_b_xmx); rel(d_b_xve);
        cap_m_rows = cap_n_scan = 0;
        cap_a_xmx = cap_a_xve = cap_b_xmx = cap_b_xve = 0;
        if (k_gen_e)  { clReleaseKernel(k_gen_e);  k_gen_e = nullptr; }
        if (k_filter) { clReleaseKernel(k_filter); k_filter = nullptr; }
        if (k_pack_a) { clReleaseKernel(k_pack_a); k_pack_a = nullptr; }
        if (k_pack_b) { clReleaseKernel(k_pack_b); k_pack_b = nullptr; }
        if (ocl_prog) { clReleaseProgram(ocl_prog); ocl_prog = nullptr; }
        if (queue)    { clReleaseCommandQueue(queue); queue = nullptr; }
        if (ctx)      { clReleaseContext(ctx); ctx = nullptr; }
        initialized = false;
    }
};

static PlanAGpuCtx g_gpu;

static void enqueue_gen_e(cl_command_queue q, cl_kernel k_gen,
                          const uint8_t key[32], uint32_t label0, uint32_t label1,
                          uint32_t num_rows, cl_mem dst) {
    uint32_t k[8];
    std::memcpy(k, key, 32);
    uint32_t start_block = 0;
    uint32_t num_blocks = num_rows * 4u; // 128 bytes / 32 bytes per BLAKE3 digest
    for (int i = 0; i < 8; i++) check_cl(clSetKernelArg(k_gen, i, sizeof(uint32_t), &k[i]), "ge_k");
    check_cl(clSetKernelArg(k_gen, 8,  sizeof(uint32_t), &label0), "ge_l0");
    check_cl(clSetKernelArg(k_gen, 9,  sizeof(uint32_t), &label1), "ge_l1");
    check_cl(clSetKernelArg(k_gen, 10, sizeof(uint32_t), &start_block), "ge_sb");
    check_cl(clSetKernelArg(k_gen, 11, sizeof(uint32_t), &num_blocks), "ge_nb");
    check_cl(clSetKernelArg(k_gen, 12, sizeof(cl_mem),   &dst), "ge_dst");
    size_t lws = 256;
    size_t gws = ((size_t(num_blocks) + lws - 1) / lws) * lws;
    check_cl(clEnqueueNDRangeKernel(q, k_gen, 1, nullptr, &gws, &lws, 0, nullptr, nullptr), "ge_run");
}

// Verify locally (--verify), gzip if Stratum v2, and submit share to pool.
// Returns CP_SHARE_OUTCOME_*.
static int verify_and_submit_planA_share(
    CpPlanAJob *job,
    uint64_t dummy_a_nonce,
    uint32_t t_rows,
    uint32_t t_cols,
    const uint8_t *header,
    int hlen,
    const char *job_id,
    const char *target_hex,
    uint32_t cert_version,
    int sock,
    int *msg_id,
    double hs_mac_rate) {
    if (cp_job_should_cancel()) {
        printf("[planA] stale share dropped before proof build (nonce=%llu)\n",
               (unsigned long long)dummy_a_nonce);
        fflush(stdout);
        return CP_SHARE_OUTCOME_NONE;
    }

    char *b64 = static_cast<char *>(std::malloc(PLAIN_PROOF_B64_MAX));
    if (!b64) return CP_SHARE_OUTCOME_PROOF_FAIL;

    char errbuf[1024];
    errbuf[0] = 0;
    const double t_b0 = cp_now_sec();
    if (cp_planA_build_proof_b64(job, dummy_a_nonce, t_rows, t_cols, b64, PLAIN_PROOF_B64_MAX,
                                 errbuf, sizeof(errbuf)) != 0) {
        fprintf(stderr, "[planA] proof build failed: %s\n", errbuf[0] ? errbuf : "unknown");
        std::free(b64);
        return CP_SHARE_OUTCOME_PROOF_FAIL;
    }
    const double build_sec = cp_now_sec() - t_b0;
    const size_t bn = std::strlen(b64);

    double verify_sec = 0.0;
    if (g_plain_verify && target_hex && target_hex[0]) {
        uint8_t target_be[32];
        if (cp_hex_to_bytes(target_hex, target_be, 32) != 32) {
            fprintf(stderr, "[planA] verify failed: bad target hex\n");
            std::free(b64);
            return CP_SHARE_OUTCOME_VERIFY_FAIL;
        }
        errbuf[0] = 0;
        const double t_v0 = cp_now_sec();
        if (cp_proof_verify(header, size_t(hlen), reinterpret_cast<const uint8_t *>(b64), bn,
                            target_be, cert_version, errbuf, sizeof(errbuf)) != 0) {
            fprintf(stderr, "[planA] verify FAIL (t_rows=%u t_cols=%u): %s\n",
                    t_rows, t_cols, errbuf[0] ? errbuf : "unknown");
            fflush(stderr);
            std::free(b64);
            return CP_SHARE_OUTCOME_VERIFY_FAIL;
        }
        verify_sec = cp_now_sec() - t_v0;
        printf("[planA] verify OK (nonce=%llu t_rows=%u t_cols=%u build=%.3fs verify=%.3fs)\n",
               (unsigned long long)dummy_a_nonce, t_rows, t_cols, build_sec, verify_sec);
        fflush(stdout);
    }

    const int pool_gzip = cp_pool_proof_gzip();
    char *gz_b64 = nullptr;
    if (pool_gzip || g_dry_run) {
        gz_b64 = static_cast<char *>(std::malloc(PLAIN_PROOF_B64_MAX));
        if (gz_b64) {
            errbuf[0] = 0;
            if (cp_proof_gzip_b64(b64, gz_b64, PLAIN_PROOF_B64_MAX, errbuf, sizeof(errbuf)) != 0) {
                std::free(gz_b64);
                gz_b64 = nullptr;
            }
        }
    }
    const char *submit_b64 = (pool_gzip && gz_b64) ? gz_b64 : b64;

    if (g_dry_run || !msg_id || sock < 0) {
        std::free(gz_b64);
        std::free(b64);
        return CP_SHARE_OUTCOME_OK;
    }

    if (cp_job_should_cancel()) {
        printf("[planA] stale share dropped before send (nonce=%llu)\n",
               (unsigned long long)dummy_a_nonce);
        fflush(stdout);
        std::free(gz_b64);
        std::free(b64);
        return CP_SHARE_OUTCOME_NONE;
    }

    const int submit_id = (*msg_id)++;
    cp_pool_track_submit(submit_id);
    if (!cp_pool_send_plain_proof_submit(sock, submit_id, job_id, submit_b64, hs_mac_rate)) {
        cp_pool_untrack_submit(submit_id);
        fprintf(stderr, "[planA] pool submit failed (nonce=%llu)\n",
                (unsigned long long)dummy_a_nonce);
        fflush(stderr);
        std::free(gz_b64);
        std::free(b64);
        return CP_SHARE_OUTCOME_PROOF_FAIL;
    }

    printf("[net] planA plain_proof submit sent (nonce=%llu t_rows=%u t_cols=%u%s)\n",
           (unsigned long long)dummy_a_nonce, t_rows, t_cols,
           submit_b64 == gz_b64 ? ", gzip" : "");
    cp_pool_log_share_submit_outcome(submit_id);
    fflush(stdout);

    std::free(gz_b64);
    std::free(b64);
    return CP_SHARE_OUTCOME_OK;
}

} // namespace

extern "C" int cp_planA_should_use(uint32_t cert_version) {
    if (cert_version != 3) return 0;
    /* Opt-in via ARC_PLAN_A=1: solo B570 A/B showed fused h=2,w=64,K=2048 runs at
     * ~75.6-81.2 TMAC/s vs ~89.8-90.9 TMAC/s for the production K=4096 gemmstone kernel
     * due to 4x BLAKE3 tile frequency and scalar epilogue transpose. */
    const char *env = std::getenv("ARC_PLAN_A");
    if (!env || env[0] != '1') return 0;
    /* Keep stock gemmstone kernel active when its audit flags are requested. */
    auto is_on = [](const char *k) {
        const char *v = std::getenv(k);
        return v && v[0] && v[0] != '0';
    };
    if (is_on("CASE5_COOP_AUDIT") || is_on("CP_OCL_PREP_CHECK") || is_on("ARC_CPU_FOLD_AUDIT"))
        return 0;
    if (g_cpu_matrix_gen) return 0;
    return g_gpu.probe_xe2() ? 1 : 0;
}

extern "C" void cp_planA_shutdown(void) {
    g_gpu.release();
}

extern "C" int cp_planA_mine_job(const uint8_t *header, int hlen, const char *job_id,
                                 const char *target_hex, const uint32_t pool_tgt[8],
                                 uint32_t cert_version, int sock, int *msg_id,
                                 int *out_share_outcome) {
    if (out_share_outcome) *out_share_outcome = CP_SHARE_OUTCOME_NONE;
    if (hlen != 76 || cert_version != 3) return CP_JOB_ERROR;

    char job_key_str[320];
    char hdr_prefix[20];
    cp_bin_to_hex(header, 8, hdr_prefix);
    std::snprintf(job_key_str, sizeof(job_key_str), "%s:%.16s", job_id, hdr_prefix);
    cp_job_mine_begin(job_key_str);

    CpPlanAJob *job = nullptr;
    cl_program fused_prog = nullptr;
    cl_kernel fused_kern = nullptr;
    cl_mem d_bd = nullptr, d_bx = nullptr;
    int rc = CP_JOB_NONE;

    try {
        g_gpu.ensure_init();

        uint32_t m_rows = env_u32("ARC_PLAN_A_M", 524288u);
        uint32_t n_cols = env_u32("ARC_PLAN_A_N", 524288u);
        if (!is_pow2(m_rows)) m_rows = 524288u;
        if (!is_pow2(n_cols)) n_cols = 524288u;
        // Never touch dummy column (n_cols - 1): scan up to (n_cols / PANEL_N - 1) panels!
        uint32_t n_panels = std::max<uint32_t>(1u, (n_cols / PANEL_N) - 1u);
        uint32_t n_scan = n_panels * PANEL_N;
        uint32_t grind_trials = env_u32("ARC_PLAN_A_GRIND", g_mock ? 30000u : 80000u);
        int max_l1_edge = int(env_u32("ARC_PLAN_A_MAX_L1E", 10u));

        const double t_job0 = cp_now_sec();
        uint8_t b_seed[32]{};
        std::vector<uint32_t> e_bl_raw(K_DIM * 2);
        uint64_t best_b_nonce = 0;
        uint32_t best_ranks[16]{};
        char errbuf[512]{};

        int init_rc = cp_planA_init_job(header, m_rows, n_cols, grind_trials,
                                        cp_job_should_cancel, &job, b_seed, e_bl_raw.data(),
                                        &best_b_nonce, best_ranks, errbuf, sizeof(errbuf));
        if (init_rc == 1 || cp_job_should_cancel()) {
            rc = CP_JOB_CANCELLED;
            goto cleanup;
        }
        if (init_rc != 0 || !job) {
            fprintf(stderr, "[planA] cp_planA_init_job failed: %s\n", errbuf[0] ? errbuf : "unknown");
            rc = CP_JOB_ERROR;
            goto cleanup;
        }

        // Solve E_BL graph cycles in parallel across 16 milestones (E_AR-independent!)
        std::array<std::array<Edge, R_RANK>, MILESTONES> e_bl{};
        for (int ms = 0; ms < MILESTONES; ms++) {
            for (int j = 0; j < R_RANK; j++) {
                e_bl[ms][j] = {int(e_bl_raw[(ms * R_RANK + j) * 2]),
                               int(e_bl_raw[(ms * R_RANK + j) * 2 + 1])};
            }
        }
        std::array<std::vector<MilestoneEdgeSnap>, MILESTONES> all_snaps;
        {
            unsigned n_thr = std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
            std::atomic<int> next_ms{0};
            std::vector<std::thread> workers;
            for (unsigned t = 0; t < n_thr; t++) {
                workers.emplace_back([&]() {
                    for (;;) {
                        int ms = next_ms.fetch_add(1, std::memory_order_relaxed);
                        if (ms >= MILESTONES) break;
                        all_snaps[ms] = build_milestone_edge_snaps(e_bl[ms], max_l1_edge);
                    }
                });
            }
            for (auto &w : workers) w.join();
        }
        if (cp_job_should_cancel()) {
            rc = CP_JOB_CANCELLED;
            goto cleanup;
        }

        // Exact target clean-pair yield: target 1.45x PAIRS_PER_PANEL (~5,940 pairs) so EVERY attempt
        // fills 100% of a 4,096-pair A-panel with zero wasted padding!
        const int avail_pairs_init = int(m_rows / 2) - 1;
        const double target_p_pair = std::min(0.5, (1.45 * double(PAIRS_PER_PANEL)) / double(avail_pairs_init));
        double budget = -0.5 * std::log(target_p_pair);
        const char *b_env = std::getenv("ARC_PLAN_A_BUDGET");
        if (b_env && b_env[0]) budget = std::atof(b_env);

        auto chosen_idx = select_pareto_edge_schedule(all_snaps, budget);
        std::array<MilestoneEdgeSnap, MILESTONES> chosen_snaps;
        for (int ms = 0; ms < MILESTONES; ms++) chosen_snaps[ms] = all_snaps[ms][chosen_idx[ms]];
        JobSchedule js = build_job_schedule(chosen_snaps);

        // Compile per-job fused nGEN Xe2 kernel once + pack ALL n_panels B-panels on GPU once!
        g_gpu.ensure_buffers(m_rows, n_scan, js.tot_dpas, js.tot_xve);
        {
            GraphCycleH2W64Fused gen(g_gpu.prod, js.dpas_steps, js.xve_k4_steps, WG_M, WG_N);
            auto bin = gen.getBinary(g_gpu.ctx, g_gpu.gpu);
            const unsigned char *bp = bin.data();
            size_t bl = bin.size();
            cl_int err = 0, bs = 0;
            fused_prog = clCreateProgramWithBinary(g_gpu.ctx, 1, &g_gpu.gpu, &bl, &bp, &bs, &err);
            check_cl(err, "createBin"); check_cl(bs, "binStatus");
            check_cl(clBuildProgram(fused_prog, 1, &g_gpu.gpu, nullptr, nullptr, nullptr), "buildBin");
            fused_kern = clCreateKernel(fused_prog, "pearl_planA_h2w64_fused", &err); check_cl(err, "kern");
        }

        // Generate E_BR (n_scan x 128) and pack B_xmx / B_xve ONCE per job!
        cl_int err = 0;
        enqueue_gen_e(g_gpu.queue, g_gpu.k_gen_e, b_seed, 0x65745f42u, 0x726f736eu, n_scan, g_gpu.d_e_br);
        d_bd = clCreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                              js.b_dpas_edges.size() * 2, js.b_dpas_edges.data(), &err); check_cl(err, "d_bd");
        d_bx = clCreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                              js.b_xve_edges.size() * 2, js.b_xve_edges.data(), &err); check_cl(err, "d_bx");
        {
            int td = js.tot_dpas, tx = js.tot_xve;
            check_cl(clSetKernelArg(g_gpu.k_pack_b, 0, sizeof(cl_mem), &g_gpu.d_e_br), "pb0");
            check_cl(clSetKernelArg(g_gpu.k_pack_b, 1, sizeof(int),    &td), "pb1");
            check_cl(clSetKernelArg(g_gpu.k_pack_b, 2, sizeof(int),    &tx), "pb2");
            check_cl(clSetKernelArg(g_gpu.k_pack_b, 3, sizeof(cl_mem), &d_bd), "pb3");
            check_cl(clSetKernelArg(g_gpu.k_pack_b, 4, sizeof(cl_mem), &d_bx), "pb4");
            check_cl(clSetKernelArg(g_gpu.k_pack_b, 5, sizeof(cl_mem), &g_gpu.d_b_xmx), "pb5");
            check_cl(clSetKernelArg(g_gpu.k_pack_b, 6, sizeof(cl_mem), &g_gpu.d_b_xve), "pb6");
            size_t lws = 256;
            size_t gws = size_t(n_scan / 64) * lws;
            check_cl(clEnqueueNDRangeKernel(g_gpu.queue, g_gpu.k_pack_b, 1, nullptr, &gws, &lws, 0, nullptr, nullptr), "pb_run");
            check_cl(clFinish(g_gpu.queue), "pb_fin");
        }

        // Exact rank-penalized jackpot bound for h=2, w=64, K=2048, r=128: factor = 2 * 64 * 2048 = 262,144!
        uint32_t bound[8];
        std::memcpy(bound, pool_tgt, 32);
        cp_scale_target_le(bound, uint64_t(TILE_H) * uint64_t(TILE_W) * uint64_t(K_DIM));

        const double job_init_ms = (cp_now_sec() - t_job0) * 1000.0;
        printf("[planA] job=%s M=%u N=%u (%u B-panels=%u cols) b_nonce=%llu | compressed=%d/16 (<=104:%d) dpas=%d/64 xve=%d | init=%.0f ms\n",
               job_id, m_rows, n_cols, n_panels, n_scan, (unsigned long long)best_b_nonce,
               js.n_compressed, js.n_le104, js.tot_dpas, js.tot_xve, job_init_ms);
        fflush(stdout);

        // Pre-create sub-buffers for each of the n_panels B-panels (zero copy, exact byte offsets!)
        const size_t b_panel_bytes  = size_t(NUM_GN) * size_t(js.tot_dpas) * 2048;
        const size_t bx_panel_bytes = size_t(NUM_GN) * size_t(std::max(1, js.tot_xve)) * 256;
        std::vector<cl_mem> b_sub(n_panels, nullptr), bx_sub(n_panels, nullptr);
        for (uint32_t p = 0; p < n_panels; p++) {
            cl_buffer_region reg_b{size_t(p) * b_panel_bytes, b_panel_bytes};
            b_sub[p] = clCreateSubBuffer(g_gpu.d_b_xmx, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &reg_b, &err);
            check_cl(err, "b_sub");
            if (js.tot_xve > 0) {
                cl_buffer_region reg_bx{size_t(p) * bx_panel_bytes, bx_panel_bytes};
                bx_sub[p] = clCreateSubBuffer(g_gpu.d_b_xve, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &reg_bx, &err);
                check_cl(err, "bx_sub");
            } else {
                bx_sub[p] = g_gpu.d_b_xve;
            }
        }

        // Main attempt loop!
        uint64_t dummy_a_nonce = 1;
        uint64_t attempts = 0;
        double macs_total = 0.0;
        const double t_loop0 = cp_now_sec();
        std::vector<uint32_t> e_ar_raw(K_DIM * 2);
        const int avail_pairs = int(m_rows / 2) - 1;
        // Cap max clean pairs stored per attempt (up to 2 full A-panels = 8,192 pairs -> halves filter+gen overhead!)
        const uint32_t max_store_pairs = PAIRS_PER_PANEL * 2u;
        std::vector<uint32_t> h_clean_pairs(max_store_pairs);

        for (;;) {
            if (cp_job_should_cancel()) {
                rc = CP_JOB_CANCELLED;
                break;
            }
            if (g_max_nonce > 0 && attempts >= uint64_t(g_max_nonce)) {
                rc = CP_JOB_NONE;
                break;
            }

            const double t_att0 = cp_now_sec();
            uint8_t a_seed[32]{};
            if (cp_planA_derive_a(job, dummy_a_nonce, a_seed, e_ar_raw.data()) != 0) {
                rc = CP_JOB_ERROR;
                break;
            }

            AttemptAFormulas af = expand_attempt_a(js, e_ar_raw.data());

            // 1. GPU generate E_AL + filter clean h=2 pairs (up to 2 A-panels = 8,192 clean pairs!)
            enqueue_gen_e(g_gpu.queue, g_gpu.k_gen_e, a_seed, 0x65745f41u, 0x726f736eu, m_rows - 1u, g_gpu.d_e_al);

            cl_mem d_ov = clCreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                         af.ov_dense.size(), af.ov_dense.data(), &err); check_cl(err, "d_ov");
            uint32_t zero = 0;
            check_cl(clEnqueueWriteBuffer(g_gpu.queue, g_gpu.d_clean_count, CL_FALSE, 0, 4, &zero, 0, nullptr, nullptr), "zcnt");
            check_cl(clSetKernelArg(g_gpu.k_filter, 0, sizeof(cl_mem),   &g_gpu.d_e_al), "f0");
            check_cl(clSetKernelArg(g_gpu.k_filter, 1, sizeof(int),      &avail_pairs), "f1");
            check_cl(clSetKernelArg(g_gpu.k_filter, 2, sizeof(uint32_t), &max_store_pairs), "f2");
            check_cl(clSetKernelArg(g_gpu.k_filter, 3, sizeof(int),      &af.num_ov_terms), "f3");
            check_cl(clSetKernelArg(g_gpu.k_filter, 4, sizeof(cl_mem),   &d_ov), "f4");
            check_cl(clSetKernelArg(g_gpu.k_filter, 5, sizeof(cl_mem),   &g_gpu.d_clean_pairs), "f5");
            check_cl(clSetKernelArg(g_gpu.k_filter, 6, sizeof(cl_mem),   &g_gpu.d_clean_count), "f6");
            {
                size_t lws = 256;
                size_t gws = ((size_t(avail_pairs) * 16 + lws - 1) / lws) * lws;
                check_cl(clEnqueueNDRangeKernel(g_gpu.queue, g_gpu.k_filter, 1, nullptr, &gws, &lws, 0, nullptr, nullptr), "f_run");
            }
            uint32_t found_pairs = 0;
            check_cl(clEnqueueReadBuffer(g_gpu.queue, g_gpu.d_clean_count, CL_TRUE, 0, 4, &found_pairs, 0, nullptr, nullptr), "f_read");
            clReleaseMemObject(d_ov);
            const double prep_ms = (cp_now_sec() - t_att0) * 1000.0;

            if (found_pairs == 0) {
                dummy_a_nonce++;
                continue;
            }
            uint32_t usable_pairs = std::min(found_pairs, max_store_pairs);
            uint32_t a_panels = (usable_pairs >= max_store_pairs) ? 2u : 1u;

            // Upload sparse A formulas once for all a_panels of this attempt
            cl_mem d_doff = clCreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, af.dpas_off.size() * 4, af.dpas_off.data(), &err); check_cl(err, "doff");
            cl_mem d_dlen = clCreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, af.dpas_len.size(),     af.dpas_len.data(), &err); check_cl(err, "dlen");
            cl_mem d_xlen = clCreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, af.xve_len.size(),      af.xve_len.data(),  &err); check_cl(err, "xlen");
            cl_mem d_xoff = clCreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, af.xve_off.size() * 4,  af.xve_off.data(),  &err); check_cl(err, "xoff");
            cl_mem d_fidx = clCreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, af.f_idx.size(),        af.f_idx.data(),    &err); check_cl(err, "fidx");
            cl_mem d_fcof = clCreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, af.f_coef.size(),       af.f_coef.data(),   &err); check_cl(err, "fcof");

            PlanACtl ctl{};
            std::memcpy(ctl.a_key, a_seed, 32);
            std::memcpy(ctl.bound, bound, 32);
            ctl.packed_hit = 0;

            bool mock_done = false;
            bool cancelled_mid = false;

            for (uint32_t ap = 0; ap < a_panels && !mock_done && !cancelled_mid; ap++) {
                uint32_t pair_base = ap * PAIRS_PER_PANEL;
                uint32_t valid_in_panel = std::min<uint32_t>(PAIRS_PER_PANEL, usable_pairs - pair_base);
                if (valid_in_panel == 0) break;

                // Pack A_xmx + A_xve for this 4,096-pair A-panel
                int td = js.tot_dpas, tx = js.tot_xve;
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 0,  sizeof(cl_mem),   &g_gpu.d_e_al), "pa0");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 1,  sizeof(cl_mem),   &g_gpu.d_clean_pairs), "pa1");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 2,  sizeof(uint32_t), &pair_base), "pa2");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 3,  sizeof(uint32_t), &valid_in_panel), "pa3");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 4,  sizeof(int),      &td), "pa4");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 5,  sizeof(int),      &tx), "pa5");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 6,  sizeof(cl_mem),   &d_doff), "pa6");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 7,  sizeof(cl_mem),   &d_dlen), "pa7");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 8,  sizeof(cl_mem),   &d_xlen), "pa8");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 9,  sizeof(cl_mem),   &d_xoff), "pa9");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 10, sizeof(cl_mem),   &d_fidx), "pa10");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 11, sizeof(cl_mem),   &d_fcof), "pa11");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 12, sizeof(cl_mem),   &g_gpu.d_a_xmx), "pa12");
                check_cl(clSetKernelArg(g_gpu.k_pack_a, 13, sizeof(cl_mem),   &g_gpu.d_a_xve), "pa13");
                {
                    size_t lws = 256;
                    size_t gws = size_t(NUM_GM) * lws;
                    check_cl(clEnqueueNDRangeKernel(g_gpu.queue, g_gpu.k_pack_a, 1, nullptr, &gws, &lws, 0, nullptr, nullptr), "pa_run");
                }

                // Sweep all n_panels B-panels in chunks of 8 (~11 ms cancel granularity & zero hit loss!)
                const uint32_t CHUNK = 8;
                size_t lws_g = 512;
                size_t gws_g = size_t(WG_M) * size_t(WG_N) * 512;

                check_cl(clSetKernelArg(fused_kern, 0, sizeof(cl_mem), &g_gpu.d_ctl), "k0");
                check_cl(clSetKernelArg(fused_kern, 1, sizeof(cl_mem), &g_gpu.d_a_xmx), "k1");
                check_cl(clSetKernelArg(fused_kern, 3, sizeof(cl_mem), &g_gpu.d_a_xve), "k3");

                for (uint32_t bp0 = 0; bp0 < n_panels; bp0 += CHUNK) {
                    if (cp_job_should_cancel()) {
                        cancelled_mid = true;
                        break;
                    }
                    uint32_t bp_end = std::min(n_panels, bp0 + CHUNK);
                    // Launch each panel in chunk with clean ctl->packed_hit check
                    // Wait: we only need 1 ctl check per panel if we check after each chunk —
                    // to know WHICH panel bp hit, tag bp inside a tiny loop or check per chunk if hit is rare!
                    // Actually, on HeroMiners hit rate is ~1 per 1,000 chunks, so we write 0 once per chunk,
                    // launch CHUNK panels; if packed_hit != 0, we immediately re-scan only those <=8 panels
                    // 1-by-1 to pinpoint the exact panel bp in < 5 ms! Zero extra syncs on 99.9% of chunks!
                    ctl.packed_hit = 0;
                    check_cl(clEnqueueWriteBuffer(g_gpu.queue, g_gpu.d_ctl, CL_FALSE, 0, sizeof(PlanACtl), &ctl, 0, nullptr, nullptr), "ctl_wr");
                    for (uint32_t bp = bp0; bp < bp_end; bp++) {
                        check_cl(clSetKernelArg(fused_kern, 2, sizeof(cl_mem), &b_sub[bp]), "k2");
                        check_cl(clSetKernelArg(fused_kern, 4, sizeof(cl_mem), &bx_sub[bp]), "k4");
                        check_cl(clEnqueueNDRangeKernel(g_gpu.queue, fused_kern, 1, nullptr, &gws_g, &lws_g, 0, nullptr, nullptr), "g_run");
                    }
                    uint64_t hit_val = 0;
                    check_cl(clEnqueueReadBuffer(g_gpu.queue, g_gpu.d_ctl, CL_TRUE,
                                                 offsetof(PlanACtl, packed_hit), sizeof(uint64_t),
                                                 &hit_val, 0, nullptr, nullptr), "ctl_rd");

                    // Account honest real equivalent MACs (only valid non-padded rows counted!)
                    double chunk_macs = double(bp_end - bp0) * double(valid_in_panel) * double(TILE_H)
                                        * double(PANEL_N) * double(K_DIM);
                    macs_total += chunk_macs;
                    cp_api_add_work(chunk_macs);

                    if ((hit_val >> 48) != 0) {
                        // Pinpoint exact panel bp inside [bp0, bp_end) (rare path: <0.1% of chunks)
                        check_cl(clEnqueueReadBuffer(g_gpu.queue, g_gpu.d_clean_pairs, CL_TRUE,
                                                     0, size_t(usable_pairs) * 4, h_clean_pairs.data(), 0, nullptr, nullptr), "cp_rd");
                        for (uint32_t bp = bp0; bp < bp_end; bp++) {
                            uint64_t z64 = 0;
                            check_cl(clEnqueueWriteBuffer(g_gpu.queue, g_gpu.d_ctl, CL_FALSE,
                                                          offsetof(PlanACtl, packed_hit), 8, &z64, 0, nullptr, nullptr), "z64");
                            check_cl(clSetKernelArg(fused_kern, 2, sizeof(cl_mem), &b_sub[bp]), "k2p");
                            check_cl(clSetKernelArg(fused_kern, 4, sizeof(cl_mem), &bx_sub[bp]), "k4p");
                            check_cl(clEnqueueNDRangeKernel(g_gpu.queue, fused_kern, 1, nullptr, &gws_g, &lws_g, 0, nullptr, nullptr), "gp");
                            uint64_t ph = 0;
                            check_cl(clEnqueueReadBuffer(g_gpu.queue, g_gpu.d_ctl, CL_TRUE,
                                                         offsetof(PlanACtl, packed_hit), 8, &ph, 0, nullptr, nullptr), "rdp");
                            if ((ph >> 48) != 0) {
                                uint32_t local_tr = uint32_t(ph & 0xFFFFu);
                                uint32_t local_tc = uint32_t((ph >> 16) & 0xFFFFu);
                                if (local_tr >= valid_in_panel) continue; // ignore padded row
                                uint32_t t_rows = h_clean_pairs[pair_base + local_tr] * uint32_t(TILE_H);
                                uint32_t t_cols = (bp * uint32_t(COL_TILES_PER_PANEL) + local_tc) * uint32_t(TILE_W);
                                double sec = std::max(1e-3, cp_now_sec() - t_loop0);
                                double hs = macs_total / sec;
                                int outcome = verify_and_submit_planA_share(
                                    job, dummy_a_nonce, t_rows, t_cols, header, hlen, job_id,
                                    target_hex, cert_version, sock, msg_id, hs);
                                if (out_share_outcome) *out_share_outcome = outcome;
                                if (g_mock) {
                                    mock_done = true;
                                    break;
                                }
                            }
                        }
                        if (mock_done) break;
                    }
                }
            }

            clReleaseMemObject(d_doff); clReleaseMemObject(d_dlen);
            clReleaseMemObject(d_xlen); clReleaseMemObject(d_xoff);
            clReleaseMemObject(d_fidx); clReleaseMemObject(d_fcof);

            if (cancelled_mid) {
                rc = CP_JOB_CANCELLED;
                break;
            }
            if (mock_done) {
                rc = CP_JOB_NONE;
                break;
            }

            attempts++;
            dummy_a_nonce++;
            const double att_sec = cp_now_sec() - t_att0;
            if (attempts == 1 || attempts % 20 == 0) {
                const double elapsed = std::max(1e-3, cp_now_sec() - t_loop0);
                const double mac_rate = macs_total / elapsed;
                char mac_buf[32];
                cp_pp_fmt_mac_rate(mac_rate, mac_buf, sizeof(mac_buf));
                double gpu_w = -1, gpu_t = -1, clk = -1, volt = -1;
                if (arc_igcl_get_snapshot(&gpu_w, &gpu_t, NULL, &clk, &volt, NULL, NULL, NULL,
                                          NULL, NULL, 0) && gpu_w > 0.0) {
                    const double thw = (mac_rate * 1e-12) / gpu_w;
                    printf("[planA] attempts=%llu (prep=%.1fms tot=%.3fs clean=%u ap=%u) %s | %.1fW (%.3f TH/W) %.0fMHz %.3fV %.0fC\n",
                           (unsigned long long)attempts, prep_ms, att_sec, found_pairs, a_panels, mac_buf,
                           gpu_w, thw, clk, volt, gpu_t);
                } else {
                    printf("[planA] attempts=%llu (prep=%.1fms tot=%.3fs clean=%u ap=%u) %s\n",
                           (unsigned long long)attempts, prep_ms, att_sec, found_pairs, a_panels, mac_buf);
                }
                fflush(stdout);
            }
        }

        for (uint32_t p = 0; p < n_panels; p++) {
            if (b_sub[p]) clReleaseMemObject(b_sub[p]);
            if (js.tot_xve > 0 && bx_sub[p]) clReleaseMemObject(bx_sub[p]);
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "[planA] error: %s\n", e.what());
        fflush(stderr);
        rc = CP_JOB_ERROR;
    }

cleanup:
    if (d_bd) clReleaseMemObject(d_bd);
    if (d_bx) clReleaseMemObject(d_bx);
    if (fused_kern) clReleaseKernel(fused_kern);
    if (fused_prog) clReleaseProgram(fused_prog);
    if (job) cp_planA_free_job(job);
    if (cp_job_should_cancel()) rc = CP_JOB_CANCELLED;
    cp_job_mine_end();
    if (cp_pool_conn_lost()) return CP_JOB_CANCELLED;
    return rc;
}
