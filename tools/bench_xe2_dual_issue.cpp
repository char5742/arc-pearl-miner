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

// Optimized L1-Direct + L3-Prefetched Dual-Issue XMX (dpas.8x8) + XVE (dp4a) kernel on Intel Arc B570!
// Tests:
//   - Full 4-kstep (K=128 milestone) unrolled loop with double-buffered A/B + L3 prefetch @ +2 k-steps
//   - Atomic chaining (pair-chained for dual-issue vs full-chained for baseline)
//   - Bit-exact verification against CPU reference on BOTH XMX and XVE dp4a rows!

struct DualOptKernel : public OpenCLCodeGenerator<HW::Xe2> {
    DualOptKernel(Product p, int extra_rows, int M_tiles, int N_tiles, int steps, int sched_mode)
        : OpenCLCodeGenerator(p) {
        setDefaultNoMask();
        setDefaultAutoSWSB();
        externalName("neon_dual_opt");
        requireSIMD(16);
        requireWorkgroup(512);
        requireLocalID(1);
        requireGRF(256);
        requireDPAS();
        for (auto arg : {"output", "A", "B"})
            newArgument(arg, ExternalArgumentType::GlobalPtr, GlobalAccessType::Stateless);
        finalizeInterface();
        prologue();

        const int a_ks_bytes = 1024 + ((extra_rows * 32 + 63) & ~63);
        const int a_ms_bytes = a_ks_bytes * 4;
        const int b_ks_bytes = 2048;

        const int wg_m = M_tiles / 8;
        int log_wgm = 0;
        while ((1 << log_wgm) < wg_m) log_wgm++;

        auto tid = GRF(2).ud(0);
        auto tm  = GRF(2).ud(1);
        auto tn  = GRF(2).ud(2);
        auto wgm = GRF(2).ud(3);
        auto wgn = GRF(2).ud(4);
        auto cnt = GRF(2).d(5);
        auto gm  = GRF(2).ud(6);
        auto gn  = GRF(2).ud(7);
        auto hdrA = GRF(3).uq(0);
        auto hdrB = GRF(4).uq(0);
        auto out_idx = GRF(5).ud(0);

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

        mul(1, out_idx, gm, uint16_t(N_tiles));
        add(1, out_idx, out_idx, gn);

        int log_steps = 0;
        for (int s = steps; s > 1; s >>= 1) log_steps++;
        mul(1, GRF(6).ud(4), gm, uint16_t(a_ms_bytes / 256));
        mov(1, GRF(7).uq(0), GRF(6).ud(4));
        shl(1, GRF(7).uq(0), GRF(7).uq(0), uint16_t(8 + log_steps));
        add(1, hdrA, getArgument("A"), GRF(7).uq(0));

        mov(1, GRF(7).uq(1), gn);
        shl(1, GRF(7).uq(1), GRF(7).uq(1), uint16_t(13 + log_steps));
        add(1, hdrB, getArgument("B"), GRF(7).uq(1));

        // Register map (256 GRFs):
        //   r8..r135   : C_xmx (128 GRFs)
        //   r136..r151 : C_xve (16 GRFs)
        //   r152..r183 : A_buf0 (16 GRFs) + A_buf1 (16 GRFs)
        //   r184..r187 : A_ext0 (2 GRFs) + A_ext1 (2 GRFs)
        //   r188..r251 : B_buf0 (32 GRFs) + B_buf1 (32 GRFs)
        const int CX = 8;
        const int CE = 136;
        const int AB0 = 152;
        const int AB1 = 168;
        const int AE0 = 184;
        const int AE1 = 186;
        const int BB0 = 188;
        const int BB1 = 220;

        for (int k = 0; k < 128; k++) mov(16, GRF(CX + k).ud(), uint32_t(0));
        for (int k = 0; k < extra_rows * 4; k++) mov(16, GRF(CE + k).ud(), uint32_t(0));

        // sched_mode:
        //   0: L1C_L3C, interleaved dp4a after each dpas (no Atomic on dual)
        //   1: L1C_L3C + L3 prefetch @ +2 k-steps, pair-chained Atomic + dp4a
        //   2: L1C_L3C + L3 prefetch @ +2 k-steps, FULL 4-chain Atomic (mb=0..3) THEN 8*er dp4a per nb!
        auto load_kstep = [&](int slot, int ks_disp) {
            int ab = slot ? AB1 : AB0;
            int ae = slot ? AE1 : AE0;
            int bb = slot ? BB1 : BB0;
            int a_off = ks_disp * a_ks_bytes;
            int b_off = ks_disp * b_ks_bytes;
            load(1, GRFRange(ab, 8),     block(D64, 64) | CacheSettingsLSC::L1C_L3C, A64, GRFDisp(GRF(3), a_off));
            load(1, GRFRange(ab + 8, 8), block(D64, 64) | CacheSettingsLSC::L1C_L3C, A64, GRFDisp(GRF(3), a_off + 512));
            if (extra_rows > 0) {
                int ngrf = (extra_rows <= 2) ? 1 : 2;
                load(1, GRFRange(ae, ngrf), block(D64, ngrf * 8) | CacheSettingsLSC::L1C_L3C, A64,
                     GRFDisp(GRF(3), a_off + 1024));
            }
            for (int nb = 0; nb < 4; nb++) {
                load(1, GRFRange(bb + nb * 8, 8), block(D64, 64) | CacheSettingsLSC::L1C_L3C, A64,
                     GRFDisp(GRF(4), b_off + nb * 512));
            }
        };

        auto prefetch_kstep = [&](int ks_disp) {
            int a_off = ks_disp * a_ks_bytes;
            int b_off = ks_disp * b_ks_bytes;
            load(1, null, block(D64, 64) | CacheSettingsLSC::L1C_L3C, A64, GRFDisp(GRF(3), a_off));
            load(1, null, block(D64, 64) | CacheSettingsLSC::L1C_L3C, A64, GRFDisp(GRF(3), a_off + 512));
            for (int nb = 0; nb < 4; nb++) {
                load(1, null, block(D64, 64) | CacheSettingsLSC::L1C_L3C, A64, GRFDisp(GRF(4), b_off + nb * 512));
            }
        };

        auto compute_kstep = [&](int slot) {
            int ab = slot ? AB1 : AB0;
            int ae = slot ? AE1 : AE0;
            int bb = slot ? BB1 : BB0;
            // For sched_mode == 2: full 4-chain Atomic per nb, followed by 8*extra_rows dp4a!
            // Because XMX queue buffers the 4 chained dpas (32 cycles!), XVE ALU executes the dp4a
            // CONCURRENTLY while XMX drains the 4-chain!
            for (int nb = 0; nb < 4; nb++) {
                int b_reg = bb + nb * 8;
                if (sched_mode == 2) {
                    for (int mb = 0; mb < 4; mb++) {
                        InstructionModifier mod = 16;
                        if (mb < 3) mod |= Atomic;
                        int c_reg = CX + (mb * 4 + nb) * 8;
                        dpas(mod, 8, 8, GRF(c_reg).d(0), GRF(c_reg).d(0),
                             GRF(b_reg).b(0), GRF(ab + mb * 4).b(0));
                    }
                    for (int er = 0; er < extra_rows; er++) {
                        int ce_reg = CE + er * 4 + nb;
                        int ae_grf = ae + (er >> 1);
                        int ae_base_d = (er & 1) * 8;
                        for (int k4 = 0; k4 < 8; k4++) {
                            dp4a(16, GRF(ce_reg).d(), GRF(ce_reg).d(),
                                 GRF(b_reg + k4).d(), GRF(ae_grf).d(ae_base_d + k4)(0, 1, 0));
                        }
                    }
                } else if (sched_mode == 1 && extra_rows > 0) {
                    for (int half = 0; half < 2; half++) {
                        int mb0 = half * 2, mb1 = half * 2 + 1;
                        dpas(16 | Atomic, 8, 8, GRF(CX + (mb0 * 4 + nb) * 8).d(0), GRF(CX + (mb0 * 4 + nb) * 8).d(0),
                             GRF(b_reg).b(0), GRF(ab + mb0 * 4).b(0));
                        dpas(16, 8, 8, GRF(CX + (mb1 * 4 + nb) * 8).d(0), GRF(CX + (mb1 * 4 + nb) * 8).d(0),
                             GRF(b_reg).b(0), GRF(ab + mb1 * 4).b(0));
                        for (int er = 0; er < extra_rows; er++) {
                            int ce_reg = CE + er * 4 + nb;
                            int ae_grf = ae + (er >> 1);
                            int ae_base_d = (er & 1) * 8;
                            for (int kk = 0; kk < 4; kk++) {
                                int k4 = half * 4 + kk;
                                dp4a(16, GRF(ce_reg).d(), GRF(ce_reg).d(),
                                     GRF(b_reg + k4).d(), GRF(ae_grf).d(ae_base_d + k4)(0, 1, 0));
                            }
                        }
                    }
                } else {
                    for (int mb = 0; mb < 4; mb++) {
                        InstructionModifier mod = 16;
                        if (extra_rows == 0 && mb < 3) mod |= Atomic;
                        int c_reg = CX + (mb * 4 + nb) * 8;
                        dpas(mod, 8, 8, GRF(c_reg).d(0), GRF(c_reg).d(0),
                             GRF(b_reg).b(0), GRF(ab + mb * 4).b(0));
                        for (int er = 0; er < extra_rows; er++) {
                            int ce_reg = CE + er * 4 + nb;
                            int ae_grf = ae + (er >> 1);
                            int ae_base_d = (er & 1) * 8;
                            for (int kk = 0; kk < 2; kk++) {
                                int k4 = mb * 2 + kk;
                                dp4a(16, GRF(ce_reg).d(), GRF(ce_reg).d(),
                                     GRF(b_reg + k4).d(), GRF(ae_grf).d(ae_base_d + k4)(0, 1, 0));
                            }
                        }
                    }
                }
            }
        };

        load_kstep(0, 0);
        if (sched_mode >= 1) prefetch_kstep(2);

        mov(1, cnt, int32_t(steps * 2));
        Label go;
        mark(go);

        load_kstep(1, 1);
        if (sched_mode >= 1) prefetch_kstep(3);
        compute_kstep(0);
        add(1, hdrA, hdrA, uint32_t(a_ks_bytes * 2));
        add(1, hdrB, hdrB, uint32_t(b_ks_bytes * 2));
        load_kstep(0, 0);
        if (sched_mode >= 1) prefetch_kstep(2);
        compute_kstep(1);

        add(1 | gt | f0[0], cnt, cnt, int16_t(-1));
        jmpi(1 | f0[0], go);

        shl(1, GRF(7).ud(4), out_idx, uint16_t(5));
        add(1, GRF(7).uq(0), getArgument("output"), GRF(7).ud(4));
        for (int mb = 0; mb < 4; mb++) mov(1, GRF(6).ud(mb), GRF(CX + mb * 32).ud(0));
        for (int er = 0; er < 4; er++) {
            if (er < extra_rows) mov(1, GRF(6).ud(4 + er), GRF(CE + er * 4).ud(0));
            else mov(1, GRF(6).ud(4 + er), uint32_t(0));
        }
        store(1, block(D32, 8), A64, GRFRange(7, 1), GRFRange(6, 1));
        epilogue();
    }
};

static void check(cl_int rc) {
    if (rc != CL_SUCCESS) throw std::runtime_error("CL error " + std::to_string(rc));
}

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

    const int MT = 256, NT = 128, STEPS = 32;
    const size_t num_wgs = size_t(MT / 8) * (NT / 4);
    const size_t gs = num_wgs * 512, ls = 512;

    std::mt19937 rng(20261213);
    std::vector<int8_t> hB(size_t(NT) * (STEPS + 2) * 8192, 0);
    for (size_t i = 0; i < size_t(NT) * STEPS * 8192; i++) {
        uint32_t r = rng();
        hB[i] = int8_t(int(r & 63) - int((r >> 6) & 63));
    }
    auto dB = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hB.size(), hB.data(), &err);
    check(err);

    struct Cfg { int er; int sched; const char *name; };
    const Cfg cfgs[6] = {
        {0, 2, "O0: 32x64 XMX-only + prefetch + 4chain"},
        {1, 2, "O1: 33x64 (+1 dp4a) + pref + 4chain"},
        {2, 2, "O2: 34x64 (+2 dp4a) + pref + 4chain"},
        {2, 1, "O3: 34x64 (+2 dp4a) + pref + 2chain"},
        {2, 0, "O4: 34x64 (+2 dp4a) no-pref interleave"},
        {3, 2, "O5: 35x64 (+3 dp4a) + pref + 4chain"},
    };
    constexpr int NC = 6;
    std::vector<cl_mem> dAs(NC), dOuts(NC);
    std::vector<cl_kernel> ks(NC);
    std::vector<std::vector<int8_t>> hAs(NC);

    for (int i = 0; i < NC; i++) {
        int er = cfgs[i].er;
        int a_ks_bytes = 1024 + ((er * 32 + 63) & ~63);
        int a_ms_bytes = a_ks_bytes * 4;
        hAs[i].assign(size_t(MT) * (STEPS + 2) * a_ms_bytes, 0);
        for (size_t j = 0; j < size_t(MT) * STEPS * a_ms_bytes; j++) {
            uint32_t r = rng();
            hAs[i][j] = int8_t(int(r & 63) - int((r >> 6) & 63));
        }
        dAs[i] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hAs[i].size(), hAs[i].data(), &err);
        check(err);
        dOuts[i] = clCreateBuffer(ctx, CL_MEM_READ_WRITE, size_t(MT) * NT * 32, nullptr, &err);
        check(err);
        DualOptKernel gen(prod, er, MT, NT, STEPS, cfgs[i].sched);
        ks[i] = gen.getKernel(ctx, gpu);
        if (!ks[i]) throw std::runtime_error("compile fail " + std::to_string(i));
        check(clSetKernelArg(ks[i], 0, sizeof(cl_mem), &dOuts[i]));
        check(clSetKernelArg(ks[i], 1, sizeof(cl_mem), &dAs[i]));
        check(clSetKernelArg(ks[i], 2, sizeof(cl_mem), &dB));

        check(clEnqueueNDRangeKernel(queue, ks[i], 1, nullptr, &gs, &ls, 0, nullptr, nullptr));
        std::vector<int32_t> out(size_t(MT) * NT * 8);
        check(clEnqueueReadBuffer(queue, dOuts[i], CL_TRUE, 0, out.size() * 4, out.data(), 0, nullptr, nullptr));
        int bad = 0;
        for (int t = 0; t < 64; t++) {
            int mt = (t * 37) % MT, nt = (t * 53) % NT;
            int32_t ref_xmx[4] = {}, ref_xve[4] = {};
            for (int ks_idx = 0; ks_idx < STEPS * 4; ks_idx++) {
                const int8_t *pa = hAs[i].data() + (size_t(mt) * STEPS * 4 + ks_idx) * a_ks_bytes;
                const int8_t *pb = hB.data() + (size_t(nt) * STEPS * 4 + ks_idx) * 2048;
                for (int mb = 0; mb < 4; mb++)
                    for (int k = 0; k < 32; k++)
                        ref_xmx[mb] += int32_t(pa[mb * 256 + k]) * int32_t(pb[(k / 4) * 64 + (k % 4)]);
                for (int r_idx = 0; r_idx < er; r_idx++)
                    for (int k = 0; k < 32; k++)
                        ref_xve[r_idx] += int32_t(pa[1024 + r_idx * 32 + k]) * int32_t(pb[(k / 4) * 64 + (k % 4)]);
            }
            size_t base = (size_t(mt) * NT + nt) * 8;
            for (int mb = 0; mb < 4; mb++) if (out[base + mb] != ref_xmx[mb]) bad++;
            for (int r_idx = 0; r_idx < er; r_idx++) if (out[base + 4 + r_idx] != ref_xve[r_idx]) bad++;
        }
        printf("%-40s CPU bit-exact bad=%d/%d\n", cfgs[i].name, bad, 64 * (4 + er));
        if (bad) return 2;
    }

    double best[NC];
    std::vector<double> ts[NC];
    for (int i = 0; i < NC; i++) best[i] = 1e9;
    for (int r = 0; r < 30; r++) {
        for (int idx = 0; idx < NC; idx++) {
            int j = (idx + r) % NC;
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

    printf("\n%-40s | %8s | %10s | %10s | %7s\n",
           "Kernel", "Best ms", "Best TMAC", "p25 TMAC", "vs O0");
    printf("----------------------------------------------------------------------------------------\n");
    double base_tmac = 0;
    for (int j = 0; j < NC; j++) {
        std::sort(ts[j].begin(), ts[j].end());
        double macs = double(MT) * (32 + cfgs[j].er) * double(NT) * 64.0 * double(STEPS * 128);
        double bt = macs / (best[j] * 1e9);
        double pt = macs / (ts[j][7] * 1e9);
        if (j == 0) base_tmac = bt;
        printf("%-40s | %8.3f | %10.2f | %10.2f | %6.4fx\n", cfgs[j].name, best[j], bt, pt, bt / base_tmac);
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
