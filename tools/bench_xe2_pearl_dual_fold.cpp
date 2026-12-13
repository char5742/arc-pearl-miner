#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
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

using namespace ngen;

// ============================================================================
// ALL-IN-REGISTER FOLDING DUAL-ISSUE PEARL KERNEL V4 (ZERO SLM IN K-LOOP!!)
//   - XMX fold buffer (8 tiles x 16 words = 8 GRFs): 100% IN REGISTERS!
//   - XVE fold buffer (4 tiles x 16 words = 4 GRFs): 100% IN REGISTERS!
//   - ZERO SLM reads/writes/barriers in the entire 32-milestone K-loop!
//   - Unrolled 16-milestone inner loop (ms_slot 0..15 compile-time constant!)
//     so fold writes directly to compile-time GRF(FX + m16/2) -> ZERO indirect indexing!
//   - Only 1 single 8 KB SLM epilogue reduce (for extra_rows > 0) after all 32 milestones!
// ============================================================================

struct PearlDualV4 : public OpenCLCodeGenerator<HW::Xe2> {
    PearlDualV4(Product p, int extra_rows, int wg_m, int wg_n, int steps)
        : OpenCLCodeGenerator(p) {
        setDefaultNoMask();
        setDefaultAutoSWSB();
        externalName("pearl_dual_v4");
        requireSIMD(16);
        requireWorkgroup(512);
        requireLocalID(1);
        requireGRF(256);
        requireDPAS();
        // ZERO SLM for baseline; ONLY 8 KB SLM for epilogue XVE reduction!
        if (extra_rows) requireSLM(8192);
        for (auto arg : {"tile_msgs", "A", "B"})
            newArgument(arg, ExternalArgumentType::GlobalPtr, GlobalAccessType::Stateless);
        finalizeInterface();
        prologue();

        const int a_ks_bytes = 1024 + (extra_rows ? 64 : 0);
        const int a_ms_bytes = a_ks_bytes * 4;
        const int b_ks_bytes = 2048;

        int log_wgm = 0;
        while ((1 << log_wgm) < wg_m) log_wgm++;

        const int M_tiles_per_wg = extra_rows ? 17 : 16;
        const int total_n_tiles = wg_n * 16;

        auto tid = GRF(2).ud(0);
        auto tm  = GRF(2).ud(1);
        auto tn  = GRF(2).ud(2);
        auto wgm = GRF(2).ud(3);
        auto wgn = GRF(2).ud(4);
        auto gm  = GRF(2).ud(6);
        auto gn  = GRF(2).ud(7);
        auto hdrA = GRF(3).uq(0);
        auto hdrB = GRF(4).uq(0);
        auto slm_xve_base = GRF(5).ud(1); // tn * 2048 + tm * 256
        auto slm_xve_tn   = GRF(5).ud(2); // tn * 2048

        shr(1, tid, getLocalID(0).uw(0), uint16_t(4));
        and_(1, tm, tid, uint16_t(7));
        shr(1, tn, tid, uint16_t(3));

        // 8-wide Boustrophedon N-strip walk
        auto gi = getGroupID(0);
        auto strip = GRF(6).ud(0);
        auto local_n = GRF(6).ud(1);
        auto wgm_raw = GRF(6).ud(2);
        shr(1, strip, gi, uint16_t(log_wgm + 3));
        and_(1, local_n, gi, uint16_t(7));
        shr(1, wgm_raw, gi, uint16_t(3));
        and_(1, wgm_raw, wgm_raw, uint32_t(wg_m - 1));
        and_(1 | ze | f0[0], GRF(6).ud(3), strip, uint16_t(1));
        add(1, wgm, -wgm_raw, uint32_t(wg_m - 1));
        mov(1 | f0[0], wgm, wgm_raw);
        shl(1, wgn, strip, uint16_t(3));
        or_(1, wgn, wgn, local_n);

        shl(1, gm, wgm, uint16_t(3));
        or_(1, gm, gm, tm);
        shl(1, gn, wgn, uint16_t(2));
        or_(1, gn, gn, tn);

        int log_steps = 0;
        for (int s = steps; s > 1; s >>= 1) log_steps++;
        mul(1, GRF(6).ud(4), gm, uint16_t(a_ms_bytes / 256));
        mov(1, GRF(7).uq(0), GRF(6).ud(4));
        shl(1, GRF(7).uq(0), GRF(7).uq(0), uint16_t(8 + log_steps));
        add(1, hdrA, getArgument("A"), GRF(7).uq(0));

        mov(1, GRF(7).uq(1), gn);
        shl(1, GRF(7).uq(1), GRF(7).uq(1), uint16_t(13 + log_steps));
        add(1, hdrB, getArgument("B"), GRF(7).uq(1));

        if (extra_rows) {
            shl(1, slm_xve_tn, tn, uint16_t(11)); // tn * 2048
            shl(1, GRF(6).ud(5), tm, uint16_t(8)); // tm * 256
            add(1, slm_xve_base, slm_xve_tn, GRF(6).ud(5));
        }

        // Exact 256-GRF map (ALL FOLD BUFFERS IN REGISTERS — ZERO SLM IN K-LOOP!!):
        //   r8..r135   : C_xmx (128 GRFs)
        //   r136..r143 : C_xve (8 GRFs for extra_rows=2, 4 GRFs for extra_rows=1)
        //   r144..r151 : FX (8 GRFs = 16 milestones x 8 XMX tiles in registers!)
        //   r152..r183 : AB0 (16 GRFs) + AB1 (16 GRFs)
        //   r184..r185 : AE0 (1 GRF) + AE1 (1 GRF)
        //   r186..r187 : SCR (2 GRFs scratch for bfn tree reduce!)
        //   r188..r251 : BB0 (32 GRFs) + BB1 (32 GRFs)
        //   r252..r255 : FE (4 GRFs = 16 milestones x 4 XVE tiles in registers!)
        const int CX  = 8;
        const int CE  = 136;
        const int FX  = 144; // 8 GRFs: m16 in 0..15 -> GRF(FX + (m16>>1)).ud((m16&1)*8 + t8)
        const int AB0 = 152;
        const int AB1 = 168;
        const int AE0 = 184;
        const int AE1 = 185;
        const int SCR = 186; // 2 GRFs: r186, r187
        const int BB0 = 188;
        const int BB1 = 220;
        const int FE  = 252; // 4 GRFs: m16 in 0..15 -> GRF(FE + (m16>>2)).ud((m16&3)*4 + nb)

        for (int k = 0; k < 128; k++) mov(16, GRF(CX + k).ud(), uint32_t(0));
        for (int k = 0; k < extra_rows * 4; k++) mov(16, GRF(CE + k).ud(), uint32_t(0));
        for (int k = 0; k < 8; k++) mov(16, GRF(FX + k).ud(), uint32_t(0));
        if (extra_rows) {
            for (int k = 0; k < 4; k++) mov(16, GRF(FE + k).ud(), uint32_t(0));
        }

        auto load_kstep = [&](int slot, int ks_disp) {
            int ab = slot ? AB1 : AB0;
            int ae = slot ? AE1 : AE0;
            int bb = slot ? BB1 : BB0;
            int a_off = ks_disp * a_ks_bytes;
            int b_off = ks_disp * b_ks_bytes;
            load(1, GRFRange(ab, 8),     block(D64, 64) | CacheSettingsLSC::L1C_L3C, A64, GRFDisp(GRF(3), a_off));
            load(1, GRFRange(ab + 8, 8), block(D64, 64) | CacheSettingsLSC::L1C_L3C, A64, GRFDisp(GRF(3), a_off + 512));
            if (extra_rows) {
                load(1, GRFRange(ae, 1), block(D64, 8) | CacheSettingsLSC::L1C_L3C, A64, GRFDisp(GRF(3), a_off + 1024));
            }
            for (int nb = 0; nb < 4; nb++) {
                load(1, GRFRange(bb + nb * 8, 8), block(D64, 64) | CacheSettingsLSC::L1C_L3C, A64,
                     GRFDisp(GRF(4), b_off + nb * 512));
            }
        };

        auto xor3_16 = [&](int d, int s0, int s1, int s2) {
            bfn(16, uint8_t(0x96), GRF(d).ud(), GRF(s0).ud(), GRF(s1).ud(), GRF(s2).ud());
        };
        auto hxor16_to = [&](int g, const Subregister &dst_sub, bool do_fold) {
            xor_(8, GRF(g).ud(0)(1), GRF(g).ud(0)(1), GRF(g).ud(8)(1));
            xor_(4, GRF(g).ud(0)(1), GRF(g).ud(0)(1), GRF(g).ud(4)(1));
            xor_(2, GRF(g).ud(0)(1), GRF(g).ud(0)(1), GRF(g).ud(2)(1));
            if (do_fold) {
                xor_(1, GRF(g).ud(0), GRF(g).ud(0), GRF(g).ud(1));
                rol(1, dst_sub, dst_sub, uint16_t(13));
                xor_(1, dst_sub, dst_sub, GRF(g).ud(0));
            } else {
                xor_(1, dst_sub, GRF(g).ud(0), GRF(g).ud(1));
            }
        };

        // Reduce 2 XMX tiles + optional XVE tile for column `nb` directly into register FX/FE at compile-time m16!
        // Uses ONLY 2 scratch GRFs (SCR+0, SCR+1)!
        auto reduce_nb_to_reg = [&](int nb, int m16, bool do_fold) {
            int fx_grf = FX + (m16 >> 1);
            int fx_off = (m16 & 1) * 8;
            for (int tm_sub = 0; tm_sub < 2; tm_sub++) {
                int b0 = CX + ((tm_sub * 2 + 0) * 4 + nb) * 8;
                int b1 = CX + ((tm_sub * 2 + 1) * 4 + nb) * 8;
                // 16 GRFs -> 1 GRF using 8 bfn(0x96) + 1 xor in 2 scratch GRFs!
                xor3_16(SCR + 0, b0 + 0, b0 + 1, b0 + 2);
                xor3_16(SCR + 1, b0 + 3, b0 + 4, b0 + 5);
                xor3_16(SCR + 0, SCR + 0, b0 + 6, b0 + 7);
                xor3_16(SCR + 1, SCR + 1, b1 + 0, b1 + 1);
                xor3_16(SCR + 0, SCR + 0, b1 + 2, b1 + 3);
                xor3_16(SCR + 1, SCR + 1, b1 + 4, b1 + 5);
                xor3_16(SCR + 0, SCR + 0, b1 + 6, b1 + 7);
                xor_(16, GRF(SCR + 0).ud(), GRF(SCR + 0).ud(), GRF(SCR + 1).ud());
                hxor16_to(SCR + 0, GRF(fx_grf).ud(fx_off + tm_sub * 4 + nb), do_fold);
            }
            if (extra_rows) {
                int fe_grf = FE + (m16 >> 2);
                int fe_off = (m16 & 3) * 4 + nb;
                if (extra_rows == 2) {
                    xor_(16, GRF(SCR + 0).ud(), GRF(CE + 0 * 4 + nb).ud(), GRF(CE + 1 * 4 + nb).ud());
                } else {
                    mov(16, GRF(SCR + 0).ud(), GRF(CE + nb).ud());
                }
                hxor16_to(SCR + 0, GRF(fe_grf).ud(fe_off), do_fold);
            }
        };

        auto compute_kstep = [&](int slot, int fold_m16, bool do_fold) {
            int ab = slot ? AB1 : AB0;
            int ae = slot ? AE1 : AE0;
            int bb = slot ? BB1 : BB0;
            for (int nb = 0; nb < 4; nb++) {
                int b_reg = bb + nb * 8;
                for (int mb = 0; mb < 4; mb++) {
                    InstructionModifier mod = 16;
                    if (mb < 3) mod |= Atomic;
                    int c_reg = CX + (mb * 4 + nb) * 8;
                    dpas(mod, 8, 8, GRF(c_reg).d(0), GRF(c_reg).d(0),
                         GRF(b_reg).b(0), GRF(ab + mb * 4).b(0));
                }
                for (int er = 0; er < extra_rows; er++) {
                    int ce_reg = CE + er * 4 + nb;
                    int ae_base_d = er * 8;
                    for (int k4 = 0; k4 < 8; k4++) {
                        dp4a(16, GRF(ce_reg).d(), GRF(ce_reg).d(),
                             GRF(b_reg + k4).d(), GRF(ae).d(ae_base_d + k4)(0, 1, 0));
                    }
                }
                if (fold_m16 >= 0 && nb > 0) {
                    reduce_nb_to_reg(nb - 1, fold_m16, do_fold);
                }
            }
            if (fold_m16 >= 0) {
                reduce_nb_to_reg(3, fold_m16, do_fold);
            }
        };

        auto emit_milestone = [&](int m16, bool do_fold) {
            load_kstep(1, 1);
            compute_kstep(0, -1, false);
            load_kstep(0, 2);
            compute_kstep(1, -1, false);
            load_kstep(1, 3);
            compute_kstep(0, -1, false);
            add(1, hdrA, hdrA, uint32_t(a_ms_bytes));
            add(1, hdrB, hdrB, uint32_t(b_ks_bytes * 4));
            load_kstep(0, 0);
            compute_kstep(1, m16, do_fold);
        };

        // Fully unroll 16 milestones inside a 2-iteration loop (phase=0: store, phase=1: rotl13^store)!
        // Even cleaner: just unroll 16 milestones x 2 phases (or loop over 2-milestone pairs? 16 milestones is ~18 KB I-cache;
        // let's unroll 4 milestones? Wait: 16 milestones * 2 = 32 milestones: let's check I-cache!
        // Each milestone is ~140 instructions * 16 B = 2.2 KB -> 16 milestones = 35 KB (fits in Xe2 96 KB I-cache!).
        // Even tighter: loop 2 times over 16 unrolled milestones? No, phase 0 has do_fold=false, phase 1 has do_fold=true ->
        // WAIT: rotl13(0) ^ x == x!! Because FX and FE are initialized to 0, do_fold=true WORKS FOR BOTH PHASES!!
        // SO WE ONLY EMIT 16 UNROLLED MILESTONES ONCE AND LOOP 2 TIMES (35 KB I-CACHE TOTAL!!)!
        load_kstep(0, 0);
        auto phase = GRF(2).d(5);
        mov(1, phase, int32_t(steps / 16));
        Label phase_loop;
        mark(phase_loop);
        for (int m16 = 0; m16 < 16; m16++) {
            emit_milestone(m16, true); // rotl13(0) ^ x == x on phase 0!
        }
        add(1 | gt | f0[0], phase, phase, int16_t(-1));
        jmpi(1 | f0[0], phase_loop);

        // Epilogue: FX[0..7] ALREADY holds all 8 XMX tiles' 16-word folded messages in registers!
        auto base_tr = GRF(AB0).ud(0);
        auto base_tc = GRF(AB0).ud(1);
        mul(1, base_tr, wgm, uint16_t(M_tiles_per_wg));
        shl(1, GRF(AB0).ud(2), tm, uint16_t(1));
        add(1, base_tr, base_tr, GRF(AB0).ud(2));
        shl(1, base_tc, wgn, uint16_t(4));
        shl(1, GRF(AB0).ud(3), tn, uint16_t(2));
        add(1, base_tc, base_tc, GRF(AB0).ud(3));

        for (int tm_sub = 0; tm_sub < 2; tm_sub++) {
            for (int nb = 0; nb < 4; nb++) {
                int t8 = tm_sub * 4 + nb;
                for (int m16 = 0; m16 < 16; m16++) {
                    mov(1, GRF(SCR).ud(m16), GRF(FX + (m16 >> 1)).ud((m16 & 1) * 8 + t8));
                }
                add(1, GRF(AB0 + 1).ud(0), base_tr, uint16_t(tm_sub));
                mul(1, GRF(AB0 + 1).ud(0), GRF(AB0 + 1).ud(0), uint16_t(total_n_tiles));
                add(1, GRF(AB0 + 1).ud(0), GRF(AB0 + 1).ud(0), base_tc);
                add(1, GRF(AB0 + 1).ud(0), GRF(AB0 + 1).ud(0), uint16_t(nb));
                mov(1, GRF(AB0 + 2).uq(0), GRF(AB0 + 1).ud(0));
                shl(1, GRF(AB0 + 2).uq(0), GRF(AB0 + 2).uq(0), uint16_t(6));
                add(1, GRF(AB0 + 2).uq(0), getArgument("tile_msgs"), GRF(AB0 + 2).uq(0));
                store(1, block(D32, 16), A64, GRFRange(AB0 + 2, 1), GRFRange(SCR, 1));
            }
        }

        if (extra_rows) {
            // Store FE[0..3] (256 B = 4 GRFs) to 8 KB SLM ONCE at end of kernel!
            mov(1, GRF(AB0 + 3).ud(0), slm_xve_base);
            store(1, block(D64, 32), SLM, GRFRange(AB0 + 3, 1), GRFRange(FE, 4));
            slmfence(GRF(AB0 + 4));
            barrier(GRF(AB0 + 4), r0);

            cmp(1 | eq | f0[0], tm, uint16_t(0));
            Label done_epilogue;
            jmpi(1 | ~f0[0], done_epilogue);
            for (int t = 0; t < 4; t++) {
                add(1, GRF(AB0 + 3).ud(0), slm_xve_tn, uint32_t(t * 512));
                load(1, GRFRange(BB0 + t * 8, 8), block(D64, 64), SLM, GRFRange(AB0 + 3, 1));
            }
            for (int k = 0; k < 4; k++) {
                xor3_16(AB1 + k, BB0 + 0 * 4 + k, BB0 + 1 * 4 + k, BB0 + 2 * 4 + k);
                xor3_16(AB1 + 4 + k, BB0 + 3 * 4 + k, BB0 + 4 * 4 + k, BB0 + 5 * 4 + k);
                xor3_16(AB1 + k, AB1 + k, AB1 + 4 + k, BB0 + 6 * 4 + k);
                xor_(16, GRF(AB1 + k).ud(), GRF(AB1 + k).ud(), GRF(BB0 + 7 * 4 + k).ud());
            }
            mul(1, GRF(AB0 + 1).ud(1), wgm, uint16_t(17));
            add(1, GRF(AB0 + 1).ud(1), GRF(AB0 + 1).ud(1), uint16_t(16));
            for (int nb = 0; nb < 4; nb++) {
                for (int m16 = 0; m16 < 16; m16++) {
                    mov(1, GRF(SCR).ud(m16), GRF(AB1 + (m16 >> 2)).ud((m16 & 3) * 4 + nb));
                }
                mul(1, GRF(AB0 + 1).ud(0), GRF(AB0 + 1).ud(1), uint16_t(total_n_tiles));
                add(1, GRF(AB0 + 1).ud(0), GRF(AB0 + 1).ud(0), base_tc);
                add(1, GRF(AB0 + 1).ud(0), GRF(AB0 + 1).ud(0), uint16_t(nb));
                mov(1, GRF(AB0 + 2).uq(0), GRF(AB0 + 1).ud(0));
                shl(1, GRF(AB0 + 2).uq(0), GRF(AB0 + 2).uq(0), uint16_t(6));
                add(1, GRF(AB0 + 2).uq(0), getArgument("tile_msgs"), GRF(AB0 + 2).uq(0));
                store(1, block(D32, 16), A64, GRFRange(AB0 + 2, 1), GRFRange(SCR, 1));
            }
            mark(done_epilogue);
        }

        epilogue();
    }
};

static void check(cl_int rc) {
    if (rc != CL_SUCCESS) throw std::runtime_error("CL error " + std::to_string(rc));
}
static inline uint32_t rotl13(uint32_t x) { return (x << 13) | (x >> 19); }

int main() try {
    cl_platform_id platforms[16];
    cl_uint count = 0;
    check(clGetPlatformIDs(16, platforms, &count));
    cl_device_id gpu = nullptr;
    for (cl_uint i = 0; i < count; i++) {
        cl_device_id devs[16];
        cl_uint n = 0;
        if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 16, devs, &n) != CL_SUCCESS) continue;
        for (cl_uint j = 0; j < n; j++) {
            char name[256] = {};
            clGetDeviceInfo(devs[j], CL_DEVICE_NAME, sizeof(name), name, nullptr);
            if (std::strstr(name, "B570")) gpu = devs[j];
        }
    }
    if (!gpu) throw std::runtime_error("B570 not found");
    cl_int err = 0;
    auto ctx = clCreateContext(nullptr, 1, &gpu, nullptr, nullptr, &err);
    check(err);
    auto queue = clCreateCommandQueue(ctx, gpu, CL_QUEUE_PROFILING_ENABLE, &err);
    check(err);
    auto prod = OpenCLCodeGenerator<HW::Unknown>::detectHWInfo(ctx, gpu);
    detail::tryZebinFirst(gpu, true, true);

    const int WG_M = 32, WG_N = 32, STEPS = 32;
    const int MT = WG_M * 8, NT = WG_N * 4;
    const size_t gs = size_t(WG_M) * WG_N * 512, ls = 512;

    std::mt19937 rng(20261213);
    std::vector<int8_t> hB(size_t(NT) * (STEPS + 2) * 8192, 0);
    for (size_t i = 0; i < size_t(NT) * STEPS * 8192; i++) {
        uint32_t r = rng();
        hB[i] = int8_t(int(r & 63) - int((r >> 6) & 63));
    }
    auto dB = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hB.size(), hB.data(), &err);
    check(err);

    const int ers[3] = {0, 1, 2};
    const char *names[3] = {
        "V4-0: Pearl 32x64 XMX-only (reg-fold, 0 SLM)",
        "V4-1: Pearl 33x64 Dual-Issue (+1 dp4a, reg) ",
        "V4-2: Pearl 34x64 Dual-Issue (+2 dp4a, reg) ",
    };
    std::vector<cl_mem> dAs(3), dOuts(3);
    std::vector<cl_kernel> ks(3);
    std::vector<std::vector<int8_t>> hAs(3);

    for (int i = 0; i < 3; i++) {
        int er = ers[i];
        int a_ks_bytes = 1024 + (er ? 64 : 0);
        int a_ms_bytes = a_ks_bytes * 4;
        hAs[i].assign(size_t(MT) * (STEPS + 2) * a_ms_bytes, 0);
        for (size_t j = 0; j < size_t(MT) * STEPS * a_ms_bytes; j++) {
            uint32_t r = rng();
            hAs[i][j] = int8_t(int(r & 63) - int((r >> 6) & 63));
        }
        dAs[i] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hAs[i].size(), hAs[i].data(), &err);
        check(err);
        const size_t tile_rows = size_t(WG_M) * (er ? 17 : 16);
        const size_t tile_cols = size_t(WG_N) * 16;
        dOuts[i] = clCreateBuffer(ctx, CL_MEM_READ_WRITE, tile_rows * tile_cols * 64, nullptr, &err);
        check(err);

        PearlDualV4 gen(prod, er, WG_M, WG_N, STEPS);
        ks[i] = gen.getKernel(ctx, gpu);
        if (!ks[i]) throw std::runtime_error("compile fail " + std::to_string(i));
        check(clSetKernelArg(ks[i], 0, sizeof(cl_mem), &dOuts[i]));
        check(clSetKernelArg(ks[i], 1, sizeof(cl_mem), &dAs[i]));
        check(clSetKernelArg(ks[i], 2, sizeof(cl_mem), &dB));

        check(clEnqueueNDRangeKernel(queue, ks[i], 1, nullptr, &gs, &ls, 0, nullptr, nullptr));
        std::vector<uint32_t> out(tile_rows * tile_cols * 16);
        check(clEnqueueReadBuffer(queue, dOuts[i], CL_TRUE, 0, out.size() * 4, out.data(), 0, nullptr, nullptr));

        int bad = 0, checked = 0;
        for (int s = 0; s < 32; s++) {
            int wgm_i = (s * 7) % WG_M;
            int wgn_i = (s * 11) % WG_N;
            int local_tr = (er && (s & 1)) ? 16 : ((s * 3) % 16);
            int local_tc = (s * 5) % 16;
            int tr = wgm_i * (er ? 17 : 16) + local_tr;
            int tc = wgn_i * 16 + local_tc;

            int num_r = (local_tr < 16) ? 16 : (er * 8);
            int32_t acc[16][16] = {};
            uint32_t msg[16] = {};
            int tn_i = local_tc / 4, nb_i = local_tc % 4;
            int gn_i = wgn_i * 4 + tn_i;

            for (int ms_i = 0; ms_i < STEPS; ms_i++) {
                uint32_t txor = 0;
                for (int r_idx = 0; r_idx < num_r; r_idx++) {
                    int gm_i, row_in_ks_off;
                    if (local_tr < 16) {
                        int tm_i = local_tr / 2, tm_sub = local_tr % 2;
                        int mb_i = tm_sub * 2 + (r_idx / 8), r8 = r_idx % 8;
                        gm_i = wgm_i * 8 + tm_i;
                        row_in_ks_off = mb_i * 256 + r8 * 32;
                    } else {
                        int tm_i = (er == 2) ? (r_idx / 2) : r_idx;
                        int er_i = (er == 2) ? (r_idx % 2) : 0;
                        gm_i = wgm_i * 8 + tm_i;
                        row_in_ks_off = 1024 + er_i * 32;
                    }
                    for (int c16 = 0; c16 < 16; c16++) {
                        for (int ks_i = 0; ks_i < 4; ks_i++) {
                            const int8_t *pa = hAs[i].data() + (size_t(gm_i) * STEPS * 4 + ms_i * 4 + ks_i) * a_ks_bytes;
                            const int8_t *pb = hB.data() + (size_t(gn_i) * STEPS * 4 + ms_i * 4 + ks_i) * 2048 + nb_i * 512;
                            for (int k = 0; k < 32; k++) {
                                acc[r_idx][c16] += int32_t(pa[row_in_ks_off + k]) * int32_t(pb[(k / 4) * 64 + c16 * 4 + (k % 4)]);
                            }
                        }
                        txor ^= uint32_t(acc[r_idx][c16]);
                    }
                }
                int tid_w = ms_i & 15;
                msg[tid_w] = rotl13(msg[tid_w]) ^ txor;
            }
            size_t base = (size_t(tr) * tile_cols + tc) * 16;
            for (int w = 0; w < 16; w++) {
                if (out[base + w] != msg[w]) bad++;
                checked++;
            }
        }
        printf("%-45s CPU 16w verify: bad=%d/%d\n", names[i], bad, checked);
        if (bad) return 2;
    }

    double best[3] = {1e9, 1e9, 1e9};
    std::vector<double> ts[3];
    for (int r = 0; r < 30; r++) {
        for (int idx = 0; idx < 3; idx++) {
            int j = (idx + r) % 3;
            cl_event ev;
            check(clEnqueueNDRangeKernel(queue, ks[j], 1, nullptr, &gs, &ls, 0, nullptr, &ev));
            check(clWaitForEvents(1, &ev));
            cl_ulong st = 0, en = 0;
            check(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &st, nullptr));
            check(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &en, nullptr));
            clReleaseEvent(ev);
            double ms = double(en - st) * 1e-6;
            ts[j].push_back(ms);
            if (ms < best[j]) best[j] = ms;
        }
    }

    printf("\n%-45s | %8s | %10s | %10s | %7s\n",
           "Full Pearl Reg-Folded Kernel V4", "Best ms", "Best TMAC", "p25 TMAC", "vs V4-0");
    printf("---------------------------------------------------------------------------------------------\n");
    double base_tmac = double(WG_M) * 256.0 * double(WG_N) * 256.0 * double(STEPS * 128) / (best[0] * 1e9);
    for (int j = 0; j < 3; j++) {
        std::sort(ts[j].begin(), ts[j].end());
        double rows = double(WG_M) * (256 + ers[j] * 8);
        double cols = double(WG_N) * 256.0;
        double macs = rows * cols * double(STEPS * 128);
        double bt = macs / (best[j] * 1e9);
        double pt = macs / (ts[j][7] * 1e9);
        printf("%-45s | %8.3f | %10.2f | %10.2f | %6.4fx\n", names[j], best[j], bt, pt, bt / base_tmac);
    }

    for (auto k : ks) clReleaseKernel(k);
    for (auto b : dAs) clReleaseMemObject(b);
    for (auto b : dOuts) clReleaseMemObject(b);
    clReleaseMemObject(dB);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
}
