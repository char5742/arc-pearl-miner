// End-to-end Intel Arc B570 (Xe2) benchmark & proof generator for Plan A:
//   Zero-Hazard nb-Shifted 3xDPAS + k4xDP4A Graph-Cycle Compression
//   with h=2, w=64, K=2048 Clean-Pair Filtering.
//
// Reads a real zk-pow V3 Salted job (planA_job.bin from planA_zk_bridge --prep),
// runs multi-profile untouched-edge B-only cycle compression + empirical Pareto knapsack
// per milestone, executes optimized GPU clean-pair filtering & vectorized packing +
// BOTH Baseline (4xDPAS) and Plan A (variable-K 3xDPAS + k4xDP4A) 256-GRF zero-SLM
// nGEN Xe2 kernels on B570, checks ALL 524,288 2x64 tiles bit-for-bit, benchmarks
// 30 interleaved rounds, and writes planA_result.bin for independent zk-pow V3 verification.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#define CL_TARGET_OPENCL_VERSION 120
#define NGEN_CONFIG
#define NGEN_NAMESPACE ngen
#define NGEN_LINK_OPENCL
#define NGEN_SHORT_NAMES
#define NGEN_NO_OP_NAMES
#include "ngen_opencl.hpp"
#include "../src/common/cp_jackpot.hpp"

using namespace ngen;

static constexpr int R_RANK = 128;
static constexpr int MILESTONES = 16;
static constexpr int K_DIM = R_RANK * MILESTONES; // 2048
static constexpr int M_SCAN = 8192;               // 4096 clean h=2 pairs
static constexpr int N_SCAN = 8192;               // 128 w=64 pure-zero col tiles
static constexpr int PAIRS_SCAN = M_SCAN / 2;     // 4096
static constexpr int COL_TILES = N_SCAN / 64;     // 128

static void check_cl(cl_int rc, const char *ctx = "") {
    if (rc != CL_SUCCESS)
        throw std::runtime_error(std::string("OpenCL error ") + std::to_string(rc) + " at " + ctx);
}

// ============================================================================
// 1. Multi-Profile Untouched-Edge B-Only Graph-Cycle Compressor + Exact Knapsack
// ============================================================================

struct Edge {
    int u, v;
};

struct Vec128 {
    int16_t c[R_RANK] = {};
};

struct ActiveTerm {
    Vec128 a;   // sparse linear combination over E_AL[row, 0..127]
    int bu, bv; // unmodified original B edge (E_BR[col, bu] - E_BR[col, bv])
    int l1a;    // sum |a.c[k]|
    int l2a;    // sum a.c[k]^2
};

struct MilestoneSnap {
    int k_final = 128;
    int k_pad = 128; // 96, 100, 104, 108, or 128
    int dpas_steps = 4;
    int xve_k4 = 0;
    double est_ms = 1.629;
    double neg_log_clean = 0.0; // exact empirical -ln(P(clean_row)) measured on real E_AL sample!
    std::vector<ActiveTerm> terms;
};

static double est_b570_ms(int k_pad) {
    if (k_pad <= 96)  return 1.246;
    if (k_pad <= 100) return 1.285;
    if (k_pad <= 104) return 1.337;
    if (k_pad <= 108) return 1.515;
    return 1.629;
}

static double measure_emp_neg_log_clean(const std::vector<ActiveTerm> &terms,
                                        const std::vector<int8_t> &h_e_al,
                                        int sample_rows) {
    struct SparseOv {
        int len;
        uint8_t idx[32];
        int8_t coef[32];
    };
    std::vector<SparseOv> ovs;
    for (const auto &at : terms) {
        if (at.l1a <= 4) continue; // Proven ZERO overflow in Lean (zero_sum_l1_4_in_s8)!
        SparseOv s{};
        for (int k = 0; k < R_RANK; k++) {
            if (at.a.c[k] != 0) {
                if (s.len >= 32) return 100.0;
                s.idx[s.len] = uint8_t(k);
                s.coef[s.len] = int8_t(at.a.c[k]);
                s.len++;
            }
        }
        ovs.push_back(s);
    }
    if (ovs.empty()) return 0.0;
    int clean = 0;
    for (int r = 0; r < sample_rows; r++) {
        const int8_t *row = &h_e_al[size_t(r) * R_RANK];
        bool ok = true;
        for (const auto &s : ovs) {
            int acc = 0;
            for (int j = 0; j < s.len; j++) acc += int(s.coef[j]) * int(row[s.idx[j]]);
            if (acc < -128 || acc > 127) {
                ok = false;
                break;
            }
        }
        if (ok) clean++;
    }
    // Laplace smoothing so 0 clean rows yields large finite penalty
    double p = double(clean + 0.5) / double(sample_rows + 1.0);
    return -std::log(p);
}

struct WeightProfile {
    int base_step;
    int pen_l6;
    int pen_l8;
    int pen_l10;
    bool untouched_only;
};

static std::vector<MilestoneSnap> run_single_profile(
    const std::array<Edge, R_RANK> &ea,
    const std::array<Edge, R_RANK> &eb,
    int max_l1,
    const WeightProfile &wp,
    const std::vector<int8_t> &h_e_al,
    int sample_rows) {
    struct Term {
        Vec128 a;
        int bu, bv;
        int l1, l2;
        bool alive = true;
    };
    std::vector<Term> terms(R_RANK);
    for (int i = 0; i < R_RANK; i++) {
        terms[i].a.c[ea[i].u] = 1;
        terms[i].a.c[ea[i].v] = -1;
        terms[i].bu = eb[i].u;
        terms[i].bv = eb[i].v;
        terms[i].l1 = 2;
        terms[i].l2 = 2;
    }

    auto make_snap = [&](int cur_k) -> MilestoneSnap {
        MilestoneSnap s{};
        s.k_final = cur_k;
        if (cur_k > 108) {
            s.k_pad = 128; s.dpas_steps = 4; s.xve_k4 = 0;
        } else if (cur_k <= 96) {
            s.k_pad = 96;  s.dpas_steps = 3; s.xve_k4 = 0;
        } else {
            s.k_pad = ((cur_k + 3) / 4) * 4;
            s.dpas_steps = 3;
            s.xve_k4 = (s.k_pad - 96) / 4;
        }
        s.est_ms = est_b570_ms(s.k_pad);
        for (int i = 0; i < R_RANK; i++) {
            if (!terms[i].alive) continue;
            s.terms.push_back({terms[i].a, terms[i].bu, terms[i].bv, terms[i].l1, terms[i].l2});
        }
        s.neg_log_clean = measure_emp_neg_log_clean(s.terms, h_e_al, sample_rows);
        return s;
    };

    std::vector<MilestoneSnap> snaps;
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

        // First try untouched edges (l1 == 2); fall back to all alive edges if !untouched_only
        for (int pass = 0; pass < (wp.untouched_only ? 1 : 2); pass++) {
            if (pass == 1 && best_elim >= 0) break;
            for (int cand = 0; cand < R_RANK; cand++) {
                if (!terms[cand].alive) continue;
                if (pass == 0 && terms[cand].l1 != 2) continue;
                if (pass == 1 && terms[cand].l1 == 2) continue;
                int su = terms[cand].bu, sv = terms[cand].bv;
                const Vec128 &oc = terms[cand].a;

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
                        const Vec128 &ot = terms[ti].a;
                        int nl1 = 0, nl2 = 0;
                        for (int k = 0; k < R_RANK; k++) {
                            int nv = int(ot.c[k]) + sgn * int(oc.c[k]);
                            nl1 += (nv < 0 ? -nv : nv);
                            nl2 += nv * nv;
                        }
                        if (nl1 > max_l1) continue;
                        auto pen = [&](int l1) {
                            if (l1 <= 4) return 0;
                            if (l1 <= 6) return wp.pen_l6;
                            if (l1 <= 8) return wp.pen_l8;
                            return wp.pen_l10 * (l1 - 6);
                        };
                        int dl2 = std::max(0, nl2 - terms[ti].l2);
                        int dp = std::max(0, pen(nl1) - pen(terms[ti].l1));
                        int w = wp.base_step + dl2 * 2 + dp;
                        if (bd + w < dist[y]) {
                            dist[y] = bd + w;
                            pv[y] = x;
                            pe[y] = ti;
                            ps[y] = sgn;
                        }
                    }
                }
            }
        }
        if (best_elim < 0) break;

        const Vec128 oc = terms[best_elim].a;
        terms[best_elim].alive = false;
        cur_k--;
        for (auto [ti, sgn] : best_path) {
            int nl1 = 0, nl2 = 0;
            for (int k = 0; k < R_RANK; k++) {
                int nv = int(terms[ti].a.c[k]) + sgn * int(oc.c[k]);
                terms[ti].a.c[k] = int16_t(nv);
                nl1 += (nv < 0 ? -nv : nv);
                nl2 += nv * nv;
            }
            terms[ti].l1 = nl1;
            terms[ti].l2 = nl2;
        }
        if (cur_k == 108 || cur_k == 104 || cur_k == 100 || cur_k == 96) {
            snaps.push_back(make_snap(cur_k));
        }
    }
    return snaps;
}

static std::vector<MilestoneSnap> build_milestone_snapshots(
    const std::array<Edge, R_RANK> &ea,
    const std::array<Edge, R_RANK> &eb,
    int max_l1,
    const std::vector<int8_t> &h_e_al,
    int sample_rows) {
    // Baseline uncompressed snapshot (4xDPAS, zero overflow)
    MilestoneSnap base{};
    base.k_final = 128; base.k_pad = 128; base.dpas_steps = 4; base.xve_k4 = 0;
    base.est_ms = est_b570_ms(128); base.neg_log_clean = 0.0;
    for (int i = 0; i < R_RANK; i++) {
        Vec128 a{}; a.c[ea[i].u] = 1; a.c[ea[i].v] = -1;
        base.terms.push_back({a, eb[i].u, eb[i].v, 2, 2});
    }

    // Run 3 complementary weight profiles and keep the CLEANEST snapshot at each k_pad!
    const WeightProfile profiles[] = {
        {10,  20,  80, 260, true},   // Short-cycle-first untouched-edge
        { 8,  60, 220, 700, true},   // Overflow-averse untouched-edge
        { 4,  16,  64, 160, false},  // High-compression general path (reaches K=104/100 cleanly)
    };

    std::array<MilestoneSnap, 5> best_by_slot;
    std::array<bool, 5> has_slot = {true, false, false, false, false};
    best_by_slot[0] = base; // slot 0: 128, 1: 108, 2: 104, 3: 100, 4: 96

    auto slot_of = [](int k_pad) -> int {
        if (k_pad == 108) return 1;
        if (k_pad == 104) return 2;
        if (k_pad == 100) return 3;
        if (k_pad == 96)  return 4;
        return 0;
    };

    for (const auto &wp : profiles) {
        auto snaps = run_single_profile(ea, eb, max_l1, wp, h_e_al, sample_rows);
        for (auto &s : snaps) {
            int sl = slot_of(s.k_pad);
            if (sl > 0 && (!has_slot[sl] || s.neg_log_clean < best_by_slot[sl].neg_log_clean)) {
                best_by_slot[sl] = std::move(s);
                has_slot[sl] = true;
            }
        }
    }

    std::vector<MilestoneSnap> out;
    for (int sl = 0; sl < 5; sl++) {
        if (has_slot[sl]) out.push_back(std::move(best_by_slot[sl]));
    }
    return out;
}

static std::array<int, MILESTONES> select_pareto_schedule(
    const std::array<std::vector<MilestoneSnap>, MILESTONES> &all_snaps,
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

// ============================================================================
// 2. Xe2 nGEN 256-GRF Zero-SLM Kernel for h=2, w=64, K=2048
//    With mb-outer Zero-Stall Interleaved h=2 Fold on non-XVE fold steps!
// ============================================================================

struct GraphCycleH2W64 : public OpenCLCodeGenerator<HW::Xe2> {
    GraphCycleH2W64(Product p,
                    const std::array<int, MILESTONES> &dpas_steps,
                    const std::array<int, MILESTONES> &xve_k4_steps,
                    int wg_m, int wg_n, const char *kname)
        : OpenCLCodeGenerator(p) {
        setDefaultNoMask();
        setDefaultAutoSWSB();
        externalName(kname);
        requireSIMD(16);
        requireWorkgroup(512);
        requireLocalID(1);
        requireGRF(256);
        requireDPAS();
        for (auto arg : {"tile_msgs", "A_xmx", "B_xmx", "A_xve", "B_xve"})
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

        // Copy ALL OpenCL args + IDs into high scratch BEFORE writing r2..r7!
        mov(1, GRF(AB0).uq(0), getArgument("tile_msgs"));
        mov(1, GRF(AB0).uq(1), getArgument("A_xmx"));
        mov(1, GRF(AB0).uq(2), getArgument("B_xmx"));
        mov(1, GRF(AB0).uq(3), getArgument("A_xve"));
        mov(1, GRF(AB0).uq(4), getArgument("B_xve"));
        mov(1, GRF(AB0 + 1).uw(0), getLocalID(0).uw(0));
        mov(1, GRF(AB0 + 1).ud(1), getGroupID(0));

        auto tm_ptr = GRF(2).uq(0);
        auto hdrA   = GRF(3).uq(0);
        auto hdrB   = GRF(4).uq(0);
        auto hdrAX  = GRF(5).uq(0);
        auto hdrBX  = GRF(HBX).uq(0);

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

        const uint32_t total_m_tiles = uint32_t(wg_m * 8 * 16); // 4096
        mul(1, GRF(SCR).ud(4), gn, uint16_t(total_m_tiles));
        shl(1, GRF(SCR).ud(5), gm, uint16_t(4));
        add(1, GRF(SCR).ud(4), GRF(SCR).ud(4), GRF(SCR).ud(5));
        mov(1, GRF(SCR + 1).uq(0), GRF(SCR).ud(4));
        shl(1, GRF(SCR + 1).uq(0), GRF(SCR + 1).uq(0), uint16_t(6));
        add(1, tm_ptr, GRF(AB0).uq(0), GRF(SCR + 1).uq(0));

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

        // Fold the 4 h=2 tiles belonging to row-block `mb` (tiles t = mb*4 .. mb*4+3)!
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
                // mb-outer on non-XVE fold step: hides 75% of h=2 XOR fold behind XMX dpas!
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

        // Epilogue: TWO 512-byte coalesced LSC block stores write ALL 16 complete Pearl tiles!
        store(1, block(D64, 64), A64, GRFRange(2, 1), GRFRange(FX, 8));
        add(1, tm_ptr, tm_ptr, uint32_t(512));
        store(1, block(D64, 64), A64, GRFRange(2, 1), GRFRange(FX + 8, 8));
        epilogue();
    }
};

// ============================================================================
// 3. 100% Coalesced SLM OpenCL GPU Kernels: Clean-Pair Filter + A/B Packers
// ============================================================================

static const char *kPrepKernelsSrc = R"CL(
// Subgroup-resident register filter (1 SIMD16 subgroup = 1 h=2 pair, 100% coalesced 128B loads,
// ZERO SLM, ZERO scratch spills, ZERO divergence!):
//   Lane s in 0..15 holds 8 bytes (char8) of row 0 and row 1 in registers;
//   OV_DENSE[t * 16 + s] holds the 8 coefficients for term t (48 KB total, L1-resident).
//   r0 is checked first so dirty pairs skip r1; sub_group_reduce_add sums across the 16 lanes!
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
    int lid = (int)get_local_id(0);
    if (lid == 0) wg_done = (*clean_count >= max_pairs) ? 1u : 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wg_done) return;

    int sg_id = (int)(get_global_id(0) >> 4); // 1 subgroup per h=2 pair
    int lane  = (int)get_sub_group_local_id();
    if (sg_id >= num_pairs) return;

    char8 r0 = E_AL_c8[(size_t)(sg_id * 2) * 16 + (size_t)lane];
    char8 r1 = E_AL_c8[(size_t)(sg_id * 2 + 1) * 16 + (size_t)lane];

    // Check r0 and r1 together per term t: reads ov_dense_c8[t] once and doubles per-step exit rate!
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

// 1 WG of 256 threads per gm (32 rows x 8 k4): coalesced 4 KB SLM load + unit-stride uint stores!
__kernel void ocl_pack_a_planA(
    __global const uint4  *E_AL_v4,
    __global const uint   *clean_pairs,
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
    __local uint4 slm_v4[256]; // 32 rows x 8 uint4 = 4 KB
    int gm  = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int r32 = lid >> 3; // 0..31
    int ch8 = lid & 7;  // 0..7 (8 contiguous threads load 128 B of 1 row 100% coalesced!)

    uint pair_id = clean_pairs[gm * 16 + (r32 >> 1)];
    size_t orig_row = ((size_t)pair_id << 1) + (size_t)(r32 & 1);
    slm_v4[lid] = E_AL_v4[orig_row * 8 + (size_t)ch8];
    barrier(CLK_LOCAL_MEM_FENCE);

    __local const char *loc = ((__local const char *)slm_v4) + r32 * 128;

    // A_xmx_u32[gm][d][r32][k4] -> index within d-block is literally `lid` (100% unit-stride coalesced!)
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

    // A_xve_u32[gm][x][r32]: map 32 contiguous lanes to r32 = lid & 31 (100% unit-stride coalesced!)
    if (tot_xve > 0) {
        int xr = lid & 31;
        int xg = lid >> 5; // 0..7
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

// 1 WG of 256 threads per gn (64 cols): coalesced 8 KB SLM load + unit-stride uint stores!
__kernel void ocl_pack_b_planA(
    __global const uint4    *E_BR_v4,
    const int tot_dpas,
    const int tot_xve,
    __constant const uchar2 *b_dpas_edges,
    __constant const uchar2 *b_xve_edges,
    __global uint *B_xmx_u32,
    __global uint *B_xve_u32)
{
    __local uint4 slm_v4[512]; // 64 cols x 8 uint4 = 8 KB
    int gn  = (int)get_group_id(0);
    int lid = (int)get_local_id(0);

    size_t base_v4 = (size_t)gn * 512;
    slm_v4[lid]       = E_BR_v4[base_v4 + (size_t)lid];
    slm_v4[lid + 256] = E_BR_v4[base_v4 + (size_t)lid + 256];
    barrier(CLK_LOCAL_MEM_FENCE);

    // B_xmx_u32[gn][d][nb*128 + k4*16 + c]: 512 uints per d -> 256 threads do 2 unit-stride stores!
    size_t b_gn_base = (size_t)gn * (size_t)tot_dpas * 512;
    for (int d = 0; d < tot_dpas; d++) {
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; half_idx++) {
            int pos = half_idx * 256 + lid; // 0..511
            int nb = pos >> 7;              // 0..3
            int k4 = (pos >> 4) & 7;        // 0..7
            int c  = pos & 15;              // 0..15 (adjacent lanes = adjacent c!)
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

    // B_xve_u32[gn][x][col64]: 64 cols -> 4 groups of 64 contiguous threads!
    if (tot_xve > 0) {
        int col64 = lid & 63;
        int xg    = lid >> 6; // 0..3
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
// 4. Flat Packed Schedule Builders & Host Job I/O
// ============================================================================

struct PackedSchedule {
    std::array<int, MILESTONES> dpas_steps{};
    std::array<int, MILESTONES> xve_k4_steps{};
    int tot_dpas = 0;
    int tot_xve = 0;
    std::vector<uint32_t> dpas_off, xve_off;
    std::vector<uint8_t> dpas_len, xve_len;
    std::vector<uint8_t> f_idx;
    std::vector<int8_t> f_coef;
    std::vector<cl_uchar2> b_dpas_edges;
    std::vector<cl_uchar2> b_xve_edges;
    std::vector<int8_t> ov_dense; // [num_ov_terms * 128], sorted descending L2
    int num_ov_terms = 0;
};

static PackedSchedule pack_schedule(const std::array<MilestoneSnap, MILESTONES> &chosen) {
    PackedSchedule ps{};
    for (int ms = 0; ms < MILESTONES; ms++) {
        ps.dpas_steps[ms] = chosen[ms].dpas_steps;
        ps.xve_k4_steps[ms] = chosen[ms].xve_k4;
        ps.tot_dpas += chosen[ms].dpas_steps;
        ps.tot_xve += chosen[ms].xve_k4;
    }

    auto push_term = [&](const ActiveTerm *at, bool is_xve) {
        uint32_t off = uint32_t(ps.f_idx.size());
        uint8_t len = 0;
        cl_uchar2 be = {{0, 0}};
        if (at != nullptr) {
            be = {{uint8_t(at->bu), uint8_t(at->bv)}};
            for (int k = 0; k < R_RANK; k++) {
                if (at->a.c[k] != 0) {
                    ps.f_idx.push_back(uint8_t(k));
                    ps.f_coef.push_back(int8_t(at->a.c[k]));
                    len++;
                }
            }
        }
        if (is_xve) {
            ps.xve_off.push_back(off);
            ps.xve_len.push_back(len);
            ps.b_xve_edges.push_back(be);
        } else {
            ps.dpas_off.push_back(off);
            ps.dpas_len.push_back(len);
            ps.b_dpas_edges.push_back(be);
        }
    };

    std::vector<const ActiveTerm *> ov_list;
    for (int ms = 0; ms < MILESTONES; ms++) {
        const auto &snap = chosen[ms];
        // Sort columns within each milestone by ascending (l1a, l2a) - mathematically invariant
        // for dot products, while keeping all len==2 terms contiguous so GPU packA has near-zero
        // subgroup branch divergence!
        std::vector<const ActiveTerm *> sorted_terms;
        sorted_terms.reserve(snap.terms.size());
        for (const auto &at : snap.terms) sorted_terms.push_back(&at);
        std::sort(sorted_terms.begin(), sorted_terms.end(), [](const ActiveTerm *a, const ActiveTerm *b) {
            if (a->l1a != b->l1a) return a->l1a < b->l1a;
            return a->l2a < b->l2a;
        });

        int d_cols = snap.dpas_steps * 32;
        int x_cols = snap.xve_k4 * 4;
        for (int j = 0; j < d_cols; j++)
            push_term(j < int(sorted_terms.size()) ? sorted_terms[j] : nullptr, false);
        for (int j = 0; j < x_cols; j++) {
            int idx = d_cols + j;
            push_term(idx < int(sorted_terms.size()) ? sorted_terms[idx] : nullptr, true);
        }
        for (const auto &at : snap.terms) {
            if (at.l1a > 4) ov_list.push_back(&at);
        }
    }

    // Sort overflow-capable terms by descending L2 (highest overflow risk FIRST for instant early-exit!)
    std::sort(ov_list.begin(), ov_list.end(), [](const ActiveTerm *a, const ActiveTerm *b) {
        if (a->l2a != b->l2a) return a->l2a > b->l2a;
        return a->l1a > b->l1a;
    });

    ps.num_ov_terms = int(ov_list.size());
    ps.ov_dense.resize(std::max<size_t>(1, ov_list.size()) * R_RANK, 0);
    for (size_t t = 0; t < ov_list.size(); t++) {
        for (int k = 0; k < R_RANK; k++) {
            ps.ov_dense[t * R_RANK + k] = int8_t(ov_list[t]->a.c[k]);
        }
    }

    if (ps.xve_off.empty()) {
        ps.xve_off.push_back(0);
        ps.xve_len.push_back(0);
        ps.b_xve_edges.push_back({{0, 0}});
    }
    return ps;
}

static double ev_ms(cl_event ev) {
    cl_ulong s = 0, e = 0;
    check_cl(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(s), &s, nullptr), "prof_start");
    check_cl(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(e), &e, nullptr), "prof_end");
    return double(e - s) * 1e-6;
}

static bool u256_less_le(const uint32_t a[8], const uint32_t b[8]) {
    for (int w = 7; w >= 0; w--) {
        if (a[w] != b[w]) return a[w] < b[w];
    }
    return false;
}

int main(int argc, char **argv) try {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <job_dir> [max_l1=10]\n", argv[0]);
        return 1;
    }
    std::string job_dir = argv[1];
    int max_l1 = (argc >= 3) ? std::atoi(argv[2]) : 20;

    std::string job_path = job_dir + "/planA_job.bin";
    std::ifstream in(job_path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + job_path);

    uint8_t hdr_bytes[76];
    uint32_t m_rows = 0, n_cols = 0, n_scan = 0, k_dim = 0, r_rank = 0;
    uint64_t dummy_a_nonce = 0, dummy_b_nonce = 0;
    uint8_t job_key[32], b_seed[32], a_seed[32];
    in.read(reinterpret_cast<char *>(hdr_bytes), 76);
    in.read(reinterpret_cast<char *>(&m_rows), 4);
    in.read(reinterpret_cast<char *>(&n_cols), 4);
    in.read(reinterpret_cast<char *>(&n_scan), 4);
    in.read(reinterpret_cast<char *>(&k_dim), 4);
    in.read(reinterpret_cast<char *>(&r_rank), 4);
    in.read(reinterpret_cast<char *>(&dummy_a_nonce), 8);
    in.read(reinterpret_cast<char *>(&dummy_b_nonce), 8);
    in.read(reinterpret_cast<char *>(job_key), 32);
    in.read(reinterpret_cast<char *>(b_seed), 32);
    in.read(reinterpret_cast<char *>(a_seed), 32);
    if (k_dim != K_DIM || r_rank != R_RANK || n_scan != N_SCAN)
        throw std::runtime_error("Unexpected job dimensions in planA_job.bin");

    std::array<std::array<Edge, R_RANK>, MILESTONES> e_ar{}, e_bl{};
    for (int ms = 0; ms < MILESTONES; ms++) {
        for (int j = 0; j < R_RANK; j++) {
            uint32_t u = 0, v = 0;
            in.read(reinterpret_cast<char *>(&u), 4);
            in.read(reinterpret_cast<char *>(&v), 4);
            e_ar[ms][j] = {int(u), int(v)};
        }
    }
    for (int ms = 0; ms < MILESTONES; ms++) {
        for (int j = 0; j < R_RANK; j++) {
            uint32_t u = 0, v = 0;
            in.read(reinterpret_cast<char *>(&u), 4);
            in.read(reinterpret_cast<char *>(&v), 4);
            e_bl[ms][j] = {int(u), int(v)};
        }
    }
    std::vector<int8_t> h_e_al(size_t(m_rows) * R_RANK);
    std::vector<int8_t> h_e_br(size_t(n_scan) * R_RANK);
    in.read(reinterpret_cast<char *>(h_e_al.data()), std::streamsize(h_e_al.size()));
    in.read(reinterpret_cast<char *>(h_e_br.data()), std::streamsize(h_e_br.size()));
    if (!in) throw std::runtime_error("Short read on planA_job.bin");

    std::printf("=== Plan A End-to-End B570 Benchmark & zk-pow V3 Verification ===\n");
    std::printf("Job: M=%u N=%u (N_scan=%u) K=%u r=%u dummy_a=%llu dummy_b=%llu max_l1=%d\n",
                m_rows, n_cols, n_scan, k_dim, r_rank,
                (unsigned long long)dummy_a_nonce, (unsigned long long)dummy_b_nonce, max_l1);

    auto t_comp0 = std::chrono::steady_clock::now();
    std::array<std::vector<MilestoneSnap>, MILESTONES> all_snaps;
    std::array<MilestoneSnap, MILESTONES> base_snaps;
    const int emp_sample = 4096;
    for (int ms = 0; ms < MILESTONES; ms++) {
        all_snaps[ms] = build_milestone_snapshots(e_ar[ms], e_bl[ms], max_l1, h_e_al, emp_sample);
        base_snaps[ms] = all_snaps[ms][0];
    }
    double comp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_comp0).count();
    std::printf("[cpu] Multi-profile graph snapshot solver: %.2f ms (once per b_noise_seed)\n", comp_ms);

    // Report projected M=2^24 schedule (P_pair >= 0.1% -> -ln(P_row) <= 3.45)
    {
        auto ch_big = select_pareto_schedule(all_snaps, 3.45);
        double t_big = 0.0, nlp_big = 0.0;
        int c_big = 0;
        std::printf("[cpu] Projected M=2^24 schedule (P_pair >= 0.1%%): K_pad=[");
        for (int ms = 0; ms < MILESTONES; ms++) {
            const auto &s = all_snaps[ms][ch_big[ms]];
            if (s.k_pad < 128) c_big++;
            t_big += s.est_ms;
            nlp_big += s.neg_log_clean;
            std::printf("%s%d", ms ? "," : "", s.k_pad);
        }
        std::printf("] (%d/16 compressed, est_kernel=%.4fx, emp_P_pair=%.3f%%)\n",
                    c_big, (16.0 * 1.629) / t_big, 100.0 * std::exp(-2.0 * nlp_big));
    }

    // Initialize B570 OpenCL
    cl_platform_id platforms[16];
    cl_uint pcnt = 0;
    check_cl(clGetPlatformIDs(16, platforms, &pcnt), "clGetPlatformIDs");
    cl_device_id gpu = nullptr;
    for (cl_uint i = 0; i < pcnt; i++) {
        cl_device_id devs[16];
        cl_uint n = 0;
        if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 16, devs, &n) != CL_SUCCESS) continue;
        for (cl_uint j = 0; j < n; j++) {
            char name[256] = {};
            clGetDeviceInfo(devs[j], CL_DEVICE_NAME, sizeof(name), name, nullptr);
            if (std::strstr(name, "B570")) gpu = devs[j];
        }
    }
    if (!gpu) throw std::runtime_error("Intel Arc B570 OpenCL GPU not found");
    cl_int err = 0;
    cl_context ctx = clCreateContext(nullptr, 1, &gpu, nullptr, nullptr, &err); check_cl(err, "clCreateContext");
    cl_command_queue queue = clCreateCommandQueue(ctx, gpu, CL_QUEUE_PROFILING_ENABLE, &err); check_cl(err, "clCreateCommandQueue");
    auto prod = OpenCLCodeGenerator<HW::Unknown>::detectHWInfo(ctx, gpu);

    size_t src_len = std::strlen(kPrepKernelsSrc);
    cl_program prep_prog = clCreateProgramWithSource(ctx, 1, &kPrepKernelsSrc, &src_len, &err); check_cl(err, "prep_prog");
    err = clBuildProgram(prep_prog, 1, &gpu, "-cl-std=CL2.0", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0;
        clGetProgramBuildInfo(prep_prog, gpu, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string log(log_sz, '\0');
        clGetProgramBuildInfo(prep_prog, gpu, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
        throw std::runtime_error("OpenCL prep build failed:\n" + log);
    }
    cl_kernel k_filter = clCreateKernel(prep_prog, "ocl_filter_clean_pairs", &err); check_cl(err, "k_filter");
    cl_kernel k_pack_a = clCreateKernel(prep_prog, "ocl_pack_a_planA", &err); check_cl(err, "k_pack_a");
    cl_kernel k_pack_b = clCreateKernel(prep_prog, "ocl_pack_b_planA", &err); check_cl(err, "k_pack_b");

    cl_mem d_e_al = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, h_e_al.size(), h_e_al.data(), &err); check_cl(err, "d_e_al");
    cl_mem d_e_br = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, h_e_br.size(), h_e_br.data(), &err); check_cl(err, "d_e_br");

    const int avail_pairs = int(m_rows / 2) - 1; // 262,143 pure-zero pairs
    cl_mem d_clean_pairs = clCreateBuffer(ctx, CL_MEM_READ_WRITE, size_t(avail_pairs) * sizeof(uint32_t), nullptr, &err); check_cl(err, "d_clean_pairs");
    cl_mem d_clean_count = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(uint32_t), nullptr, &err); check_cl(err, "d_clean_count");

    // Pick fastest empirical Pareto schedule yielding >= 4,096 real clean pairs out of 65,535!
    std::array<MilestoneSnap, MILESTONES> plan_snaps;
    PackedSchedule ps_plan{};
    std::vector<uint32_t> clean_pairs;
    double gpu_filter_full_ms = 0.0, gpu_filter_early_ms = 0.0;
    uint32_t total_clean_found = 0;

    bool found_schedule = false;
    for (double budget : {2.35, 2.20, 2.08, 1.96, 1.85, 1.75, 1.65, 1.55, 1.45, 1.35, 1.25, 1.10, 0.90, 0.65}) {
        auto ch = select_pareto_schedule(all_snaps, budget);
        for (int ms = 0; ms < MILESTONES; ms++) plan_snaps[ms] = all_snaps[ms][ch[ms]];
        ps_plan = pack_schedule(plan_snaps);

        cl_mem d_ov_dense = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, ps_plan.ov_dense.size(), ps_plan.ov_dense.data(), &err); check_cl(err, "d_ov_dense");

        int n_ov = ps_plan.num_ov_terms;
        auto run_filter = [&](uint32_t max_p) -> std::pair<uint32_t, double> {
            uint32_t zero = 0;
            check_cl(clEnqueueWriteBuffer(queue, d_clean_count, CL_TRUE, 0, sizeof(uint32_t), &zero, 0, nullptr, nullptr), "zero_cnt");
            check_cl(clSetKernelArg(k_filter, 0, sizeof(cl_mem), &d_e_al), "f0");
            check_cl(clSetKernelArg(k_filter, 1, sizeof(int), &avail_pairs), "f1");
            check_cl(clSetKernelArg(k_filter, 2, sizeof(uint32_t), &max_p), "f2");
            check_cl(clSetKernelArg(k_filter, 3, sizeof(int), &n_ov), "f3");
            check_cl(clSetKernelArg(k_filter, 4, sizeof(cl_mem), &d_ov_dense), "f4");
            check_cl(clSetKernelArg(k_filter, 5, sizeof(cl_mem), &d_clean_pairs), "f5");
            check_cl(clSetKernelArg(k_filter, 6, sizeof(cl_mem), &d_clean_count), "f6");
            size_t lws = 256; // 16 SIMD16 subgroups per WG -> 16 pairs per WG
            size_t gws = ((size_t(avail_pairs) * 16 + lws - 1) / lws) * lws;
            cl_event ev = nullptr;
            check_cl(clEnqueueNDRangeKernel(queue, k_filter, 1, nullptr, &gws, &lws, 0, nullptr, &ev), "run_filter");
            check_cl(clWaitForEvents(1, &ev), "wait_filter");
            double ms = ev_ms(ev);
            clReleaseEvent(ev);
            uint32_t cnt = 0;
            check_cl(clEnqueueReadBuffer(queue, d_clean_count, CL_TRUE, 0, sizeof(uint32_t), &cnt, 0, nullptr, nullptr), "read_cnt");
            return {cnt, ms};
        };

        auto [found, full_ms] = run_filter(uint32_t(avail_pairs));
        if (int(found) >= PAIRS_SCAN) {
            total_clean_found = found;
            gpu_filter_full_ms = full_ms;
            // Time early-stop production filter (stops at 4096 pairs, 5 runs median)
            std::vector<double> tf;
            for (int it = 0; it < 6; it++) {
                auto [c2, t2] = run_filter(uint32_t(PAIRS_SCAN));
                if (it > 0) tf.push_back(t2);
            }
            std::sort(tf.begin(), tf.end());
            gpu_filter_early_ms = tf[tf.size() / 2];

            // Re-run full scan once to sort deterministically & upload clean_pairs[0..4095]
            run_filter(uint32_t(avail_pairs));
            clean_pairs.resize(found);
            check_cl(clEnqueueReadBuffer(queue, d_clean_pairs, CL_TRUE, 0, size_t(found) * 4, clean_pairs.data(), 0, nullptr, nullptr), "read_pairs");
            std::sort(clean_pairs.begin(), clean_pairs.end());
            clean_pairs.resize(PAIRS_SCAN);
            check_cl(clEnqueueWriteBuffer(queue, d_clean_pairs, CL_TRUE, 0, size_t(PAIRS_SCAN) * 4, clean_pairs.data(), 0, nullptr, nullptr), "write_sorted_pairs");
            std::printf("[gpu] Selected schedule (budget=%.2f): found %u / %d real clean h=2 pairs (%.2f%%) | filter early=%.3f ms (full=%.3f ms)\n",
                        budget, total_clean_found, avail_pairs,
                        100.0 * double(total_clean_found) / double(avail_pairs),
                        gpu_filter_early_ms, gpu_filter_full_ms);
            found_schedule = true;
        }
        clReleaseMemObject(d_ov_dense);
        if (found_schedule) break;
    }
    if (!found_schedule) throw std::runtime_error("Could not find >= 4096 clean h=2 pairs");

    std::printf("[plan] Per-milestone K_pad=[");
    int n_comp = 0, n_104 = 0;
    for (int ms = 0; ms < MILESTONES; ms++) {
        if (plan_snaps[ms].k_pad < 128) n_comp++;
        if (plan_snaps[ms].k_pad <= 104) n_104++;
        std::printf("%s%d", ms ? "," : "", plan_snaps[ms].k_pad);
    }
    std::printf("] | compressed=%d/16 (<=104: %d/16) | tot_dpas=%d (vs 64) | tot_xve=%d | ov_terms=%d\n",
                n_comp, n_104, ps_plan.tot_dpas, ps_plan.tot_xve, ps_plan.num_ov_terms);

    PackedSchedule ps_base = pack_schedule(base_snaps);
    const int wg_m = 32, wg_n = 32;
    const int num_gm = wg_m * 8;
    const int num_gn = wg_n * 4;

    struct PackedBuffers {
        cl_mem dA, dB, dAX, dBX;
        double pack_a_ms, pack_b_ms;
    };
    auto gpu_pack = [&](const PackedSchedule &ps) -> PackedBuffers {
        PackedBuffers pb{};
        size_t szA  = size_t(num_gm) * size_t(ps.tot_dpas) * 1024;
        size_t szB  = size_t(num_gn) * size_t(ps.tot_dpas) * 2048;
        size_t szAX = std::max<size_t>(64, size_t(num_gm) * size_t(ps.tot_xve) * 128);
        size_t szBX = std::max<size_t>(64, size_t(num_gn) * size_t(ps.tot_xve) * 256);

        pb.dA  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, szA, nullptr, &err); check_cl(err, "dA");
        pb.dB  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, szB, nullptr, &err); check_cl(err, "dB");
        pb.dAX = clCreateBuffer(ctx, CL_MEM_READ_WRITE, szAX, nullptr, &err); check_cl(err, "dAX");
        pb.dBX = clCreateBuffer(ctx, CL_MEM_READ_WRITE, szBX, nullptr, &err); check_cl(err, "dBX");

        cl_mem d_doff = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, ps.dpas_off.size() * 4, const_cast<uint32_t *>(ps.dpas_off.data()), &err); check_cl(err, "d_doff");
        cl_mem d_dlen = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, ps.dpas_len.size(), const_cast<uint8_t *>(ps.dpas_len.data()), &err); check_cl(err, "d_dlen");
        cl_mem d_xlen = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, ps.xve_len.size(), const_cast<uint8_t *>(ps.xve_len.data()), &err); check_cl(err, "d_xlen");
        cl_mem d_xoff = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, ps.xve_off.size() * 4, const_cast<uint32_t *>(ps.xve_off.data()), &err); check_cl(err, "d_xoff");
        cl_mem d_fidx = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, ps.f_idx.size(), const_cast<uint8_t *>(ps.f_idx.data()), &err); check_cl(err, "d_fidx");
        cl_mem d_fcof = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, ps.f_coef.size(), const_cast<int8_t *>(ps.f_coef.data()), &err); check_cl(err, "d_fcof");
        cl_mem d_bd   = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, ps.b_dpas_edges.size() * 2, const_cast<cl_uchar2 *>(ps.b_dpas_edges.data()), &err); check_cl(err, "d_bd");
        cl_mem d_bx   = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, ps.b_xve_edges.size() * 2, const_cast<cl_uchar2 *>(ps.b_xve_edges.data()), &err); check_cl(err, "d_bx");

        int td = ps.tot_dpas, tx = ps.tot_xve;
        check_cl(clSetKernelArg(k_pack_a, 0, sizeof(cl_mem), &d_e_al), "pa0");
        check_cl(clSetKernelArg(k_pack_a, 1, sizeof(cl_mem), &d_clean_pairs), "pa1");
        check_cl(clSetKernelArg(k_pack_a, 2, sizeof(int), &td), "pa2");
        check_cl(clSetKernelArg(k_pack_a, 3, sizeof(int), &tx), "pa3");
        check_cl(clSetKernelArg(k_pack_a, 4, sizeof(cl_mem), &d_doff), "pa4");
        check_cl(clSetKernelArg(k_pack_a, 5, sizeof(cl_mem), &d_dlen), "pa5");
        check_cl(clSetKernelArg(k_pack_a, 6, sizeof(cl_mem), &d_xlen), "pa6");
        check_cl(clSetKernelArg(k_pack_a, 7, sizeof(cl_mem), &d_xoff), "pa7");
        check_cl(clSetKernelArg(k_pack_a, 8, sizeof(cl_mem), &d_fidx), "pa8");
        check_cl(clSetKernelArg(k_pack_a, 9, sizeof(cl_mem), &d_fcof), "pa9");
        check_cl(clSetKernelArg(k_pack_a, 10, sizeof(cl_mem), &pb.dA), "pa10");
        check_cl(clSetKernelArg(k_pack_a, 11, sizeof(cl_mem), &pb.dAX), "pa11");

        check_cl(clSetKernelArg(k_pack_b, 0, sizeof(cl_mem), &d_e_br), "pb0");
        check_cl(clSetKernelArg(k_pack_b, 1, sizeof(int), &td), "pb1");
        check_cl(clSetKernelArg(k_pack_b, 2, sizeof(int), &tx), "pb2");
        check_cl(clSetKernelArg(k_pack_b, 3, sizeof(cl_mem), &d_bd), "pb3");
        check_cl(clSetKernelArg(k_pack_b, 4, sizeof(cl_mem), &d_bx), "pb4");
        check_cl(clSetKernelArg(k_pack_b, 5, sizeof(cl_mem), &pb.dB), "pb5");
        check_cl(clSetKernelArg(k_pack_b, 6, sizeof(cl_mem), &pb.dBX), "pb6");

        size_t lws = 256;
        size_t gws_a = size_t(num_gm) * lws;
        size_t gws_b = size_t(num_gn) * lws;
        std::vector<double> ta, tb;
        for (int it = 0; it < 6; it++) {
            cl_event ea = nullptr, eb = nullptr;
            check_cl(clEnqueueNDRangeKernel(queue, k_pack_a, 1, nullptr, &gws_a, &lws, 0, nullptr, &ea), "run_pa");
            check_cl(clEnqueueNDRangeKernel(queue, k_pack_b, 1, nullptr, &gws_b, &lws, 0, nullptr, &eb), "run_pb");
            check_cl(clWaitForEvents(1, &eb), "wait_pb");
            if (it > 0) {
                ta.push_back(ev_ms(ea));
                tb.push_back(ev_ms(eb));
            }
            clReleaseEvent(ea);
            clReleaseEvent(eb);
        }
        std::sort(ta.begin(), ta.end());
        std::sort(tb.begin(), tb.end());
        pb.pack_a_ms = ta[ta.size() / 2];
        pb.pack_b_ms = tb[tb.size() / 2];

        clReleaseMemObject(d_doff); clReleaseMemObject(d_dlen);
        clReleaseMemObject(d_xlen); clReleaseMemObject(d_xoff);
        clReleaseMemObject(d_fidx); clReleaseMemObject(d_fcof);
        clReleaseMemObject(d_bd);   clReleaseMemObject(d_bx);
        return pb;
    };

    auto buf_base = gpu_pack(ps_base);
    auto buf_plan = gpu_pack(ps_plan);
    std::printf("[gpu] Prep median: Baseline(packA=%.3f + packB=%.3f = %.3f ms) | PlanA(filter=%.3f + packA=%.3f + packB=%.3f = %.3f ms)\n",
                buf_base.pack_a_ms, buf_base.pack_b_ms, buf_base.pack_a_ms + buf_base.pack_b_ms,
                gpu_filter_early_ms, buf_plan.pack_a_ms, buf_plan.pack_b_ms,
                gpu_filter_early_ms + buf_plan.pack_a_ms + buf_plan.pack_b_ms);

    const size_t num_tiles = size_t(PAIRS_SCAN) * size_t(COL_TILES);
    const size_t szT = num_tiles * 16 * sizeof(uint32_t);
    cl_mem dT_base = clCreateBuffer(ctx, CL_MEM_READ_WRITE, szT, nullptr, &err); check_cl(err, "dT_base");
    cl_mem dT_plan = clCreateBuffer(ctx, CL_MEM_READ_WRITE, szT, nullptr, &err); check_cl(err, "dT_plan");

    auto build_ngen = [&](const PackedSchedule &ps, const char *kname, cl_mem dT, const PackedBuffers &pb)
        -> std::pair<cl_program, cl_kernel> {
        GraphCycleH2W64 gen(prod, ps.dpas_steps, ps.xve_k4_steps, wg_m, wg_n, kname);
        auto bin = gen.getBinary(ctx, gpu);
        const unsigned char *bp = bin.data();
        size_t bl = bin.size();
        cl_int bs = 0;
        cl_program prog = clCreateProgramWithBinary(ctx, 1, &gpu, &bl, &bp, &bs, &err);
        check_cl(err, "createBin"); check_cl(bs, "binStatus");
        check_cl(clBuildProgram(prog, 1, &gpu, nullptr, nullptr, nullptr), "buildBin");
        cl_kernel kern = clCreateKernel(prog, kname, &err); check_cl(err, "createKernel");
        check_cl(clSetKernelArg(kern, 0, sizeof(cl_mem), &dT), "k0");
        check_cl(clSetKernelArg(kern, 1, sizeof(cl_mem), &pb.dA), "k1");
        check_cl(clSetKernelArg(kern, 2, sizeof(cl_mem), &pb.dB), "k2");
        check_cl(clSetKernelArg(kern, 3, sizeof(cl_mem), &pb.dAX), "k3");
        check_cl(clSetKernelArg(kern, 4, sizeof(cl_mem), &pb.dBX), "k4");
        return {prog, kern};
    };

    auto [prog_base, kern_base] = build_ngen(ps_base, "pearl_h2w64_base", dT_base, buf_base);
    auto [prog_plan, kern_plan] = build_ngen(ps_plan, "pearl_h2w64_planA", dT_plan, buf_plan);

    auto run_gemm = [&](cl_kernel k) -> double {
        size_t lws = 512;
        size_t gws = size_t(wg_m) * size_t(wg_n) * 512;
        cl_event ev = nullptr;
        check_cl(clEnqueueNDRangeKernel(queue, k, 1, nullptr, &gws, &lws, 0, nullptr, &ev), "run_gemm");
        check_cl(clWaitForEvents(1, &ev), "wait_gemm");
        double ms = ev_ms(ev);
        clReleaseEvent(ev);
        return ms;
    };

    run_gemm(kern_base);
    run_gemm(kern_plan);
    std::vector<uint32_t> hT_base(szT / 4), hT_plan(szT / 4);
    check_cl(clEnqueueReadBuffer(queue, dT_base, CL_TRUE, 0, szT, hT_base.data(), 0, nullptr, nullptr), "read_base");
    check_cl(clEnqueueReadBuffer(queue, dT_plan, CL_TRUE, 0, szT, hT_plan.data(), 0, nullptr, nullptr), "read_plan");

    size_t tile_mismatches = 0;
    for (size_t ti = 0; ti < num_tiles; ti++) {
        for (int w = 0; w < 16; w++) {
            if (hT_base[ti * 16 + w] != hT_plan[ti * 16 + w]) {
                tile_mismatches++;
                break;
            }
        }
    }
    std::printf("[verify] GPU Plan A vs GPU Baseline 4xDPAS (ALL %zu 2x64 tiles = 8,388,608 words): mismatches = %zu / %zu\n",
                num_tiles, tile_mismatches, num_tiles);
    if (tile_mismatches != 0) throw std::runtime_error("BIT-EXACT GPU PARITY FAILED!");

    std::vector<double> t_base, t_plan;
    for (int r = 0; r < 30; r++) {
        if ((r & 1) == 0) {
            t_base.push_back(run_gemm(kern_base));
            t_plan.push_back(run_gemm(kern_plan));
        } else {
            t_plan.push_back(run_gemm(kern_plan));
            t_base.push_back(run_gemm(kern_base));
        }
    }
    std::sort(t_base.begin(), t_base.end());
    std::sort(t_plan.begin(), t_plan.end());
    const double eq_macs = double(M_SCAN) * double(N_SCAN) * double(K_DIM);

    double b_best = t_base[0], b_p25 = t_base[t_base.size() / 4], b_med = t_base[t_base.size() / 2];
    double p_best = t_plan[0], p_p25 = t_plan[t_plan.size() / 4], p_med = t_plan[t_plan.size() / 2];

    std::printf("\n=== Intel Arc B570 Real-Job Benchmark (8192x8192, K=2048, h=2 w=64, 30 interleaved rounds) ===\n");
    std::printf("  Baseline 4xDPAS  | best=%6.3f ms (%6.2f TeqMAC/s) | p25=%6.3f ms (%6.2f) | med=%6.3f ms (%6.2f)\n",
                b_best, eq_macs / (b_best * 1e9), b_p25, eq_macs / (b_p25 * 1e9), b_med, eq_macs / (b_med * 1e9));
    std::printf("  Plan A GraphCyc  | best=%6.3f ms (%6.2f TeqMAC/s, %.4fx) | p25=%6.3f ms (%.4fx) | med=%6.3f ms (%.4fx)\n",
                p_best, eq_macs / (p_best * 1e9), b_best / p_best,
                p_p25, b_p25 / p_p25, p_med, b_med / p_med);

    double base_prep_1 = buf_base.pack_a_ms + buf_base.pack_b_ms;
    double plan_prep_1 = gpu_filter_early_ms + buf_plan.pack_a_ms + buf_plan.pack_b_ms;
    double e2e_1x1_base = b_p25 + base_prep_1;
    double e2e_1x1_plan = p_p25 + plan_prep_1;
    double e2e_8x8_base = b_p25 + base_prep_1 / 8.0;
    double e2e_8x8_plan = p_p25 + plan_prep_1 / 8.0;
    double e2e_16x16_base = b_p25 + base_prep_1 / 16.0;
    double e2e_16x16_plan = p_p25 + plan_prep_1 / 16.0;
    double e2e_128_base   = b_p25 + base_prep_1 / 128.0;
    double e2e_128_plan   = p_p25 + plan_prep_1 / 128.0;
    std::printf("  E2E 1x1 panel    | Base=%6.3f ms | PlanA=%6.3f ms | ratio=%.4fx (unamortized prep)\n",
                e2e_1x1_base, e2e_1x1_plan, e2e_1x1_base / e2e_1x1_plan);
    std::printf("  E2E 8x8 panels   | Base=%6.3f ms | PlanA=%6.3f ms | ratio=%.4fx (8x A/B panel reuse)\n",
                e2e_8x8_base, e2e_8x8_plan, e2e_8x8_base / e2e_8x8_plan);
    std::printf("  E2E 16x16 panels | Base=%6.3f ms | PlanA=%6.3f ms | ratio=%.4fx (16x A/B panel reuse)\n",
                e2e_16x16_base, e2e_16x16_plan, e2e_16x16_base / e2e_16x16_plan);
    std::printf("  E2E N=1M (128x)  | Base=%6.3f ms | PlanA=%6.3f ms | ratio=%.4fx (Pearl 128-panel reuse)\n",
                e2e_128_base, e2e_128_plan, e2e_128_base / e2e_128_plan);

    uint32_t a_key8[8];
    std::memcpy(a_key8, a_seed, 32);

    uint32_t best_hash[8];
    std::fill(best_hash, best_hash + 8, 0xFFFFFFFFu);
    size_t best_tr = 0, best_tc = 0;
    std::array<uint32_t, 16> best_msg{};

    for (size_t tc = 0; tc < COL_TILES; tc++) {
        for (size_t tr = 0; tr < PAIRS_SCAN; tr++) {
            const uint32_t *msg = &hT_plan[(tc * PAIRS_SCAN + tr) * 16];
            uint32_t digest[8];
            cp_jackpot::b3_compress64(a_key8, msg, digest);
            if (u256_less_le(digest, best_hash)) {
                std::memcpy(best_hash, digest, 32);
                best_tr = tr;
                best_tc = tc;
                std::memcpy(best_msg.data(), msg, 64);
            }
        }
    }

    uint32_t win_t_rows = clean_pairs[best_tr] * 2u;
    uint32_t win_t_cols = uint32_t(best_tc) * 64u;
    std::printf("\n[blake3] Scanned all %zu GPU Plan A tiles -> winner (t_rows=%u, t_cols=%u), top_u32=0x%08x\n",
                num_tiles, win_t_rows, win_t_cols, best_hash[7]);

    std::string res_path = job_dir + "/planA_result.bin";
    std::ofstream out(res_path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open " + res_path);

    out.write(reinterpret_cast<const char *>(&dummy_a_nonce), 8);
    out.write(reinterpret_cast<const char *>(&dummy_b_nonce), 8);
    out.write(reinterpret_cast<const char *>(&win_t_rows), 4);
    out.write(reinterpret_cast<const char *>(&win_t_cols), 4);
    out.write(reinterpret_cast<const char *>(best_msg.data()), 64);
    out.write(reinterpret_cast<const char *>(best_hash), 32);

    const uint32_t sample_count = 64;
    out.write(reinterpret_cast<const char *>(&sample_count), 4);
    for (uint32_t s = 0; s < sample_count; s++) {
        size_t tr = (size_t(s) * (PAIRS_SCAN / sample_count)) % PAIRS_SCAN;
        size_t tc = (size_t(s) * 7 + 3) % COL_TILES;
        uint32_t t_rows = clean_pairs[tr] * 2u;
        uint32_t t_cols = uint32_t(tc) * 64u;
        const uint32_t *msg = &hT_plan[(tc * PAIRS_SCAN + tr) * 16];
        out.write(reinterpret_cast<const char *>(&t_rows), 4);
        out.write(reinterpret_cast<const char *>(&t_cols), 4);
        out.write(reinterpret_cast<const char *>(msg), 64);
    }
    out.flush();
    std::printf("[io] Wrote %s for independent zk-pow V3 verification.\n", res_path.c_str());

    clReleaseKernel(kern_base); clReleaseProgram(prog_base);
    clReleaseKernel(kern_plan); clReleaseProgram(prog_plan);
    clReleaseKernel(k_filter);  clReleaseKernel(k_pack_a); clReleaseKernel(k_pack_b);
    clReleaseProgram(prep_prog);
    clReleaseMemObject(dT_base); clReleaseMemObject(dT_plan);
    clReleaseMemObject(buf_base.dA); clReleaseMemObject(buf_base.dB);
    clReleaseMemObject(buf_base.dAX); clReleaseMemObject(buf_base.dBX);
    clReleaseMemObject(buf_plan.dA); clReleaseMemObject(buf_plan.dB);
    clReleaseMemObject(buf_plan.dAX); clReleaseMemObject(buf_plan.dBX);
    clReleaseMemObject(d_e_al); clReleaseMemObject(d_e_br);
    clReleaseMemObject(d_clean_pairs); clReleaseMemObject(d_clean_count);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FATAL: %s\n", e.what());
    return 1;
}
