// Offline Xe2 packing benchmark. The scalar reference checks the padding too.
// Both revisions run in the same context on identical inputs in alternating order.
#include "opencl_context.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
void check(cl_int status) {
    if (status != CL_SUCCESS) throw std::runtime_error(OpenClContext::error_string(status));
}

template<auto release, class T>
auto owned(T ptr) {
    if (!ptr) throw std::runtime_error("missing OpenCL resource");
    return std::unique_ptr<std::remove_pointer_t<T>, decltype(release)>(ptr, release);
}

struct Variant {
    const char *label;
    std::unique_ptr<std::remove_pointer_t<cl_kernel>, decltype(&clReleaseKernel)> a, b;
};

Variant compile(OpenClContext &ctx, const char *label, std::string dir) {
    const auto source = read_text_file((dir + "/cp_ocl_blake3.cl").c_str())
                      + read_text_file((dir + "/cp_ocl_merkle.cl").c_str())
                      + read_text_file((dir + "/cp_ocl_prep.cl").c_str());
    if (!ctx.build_program_from_source(source.c_str(), "-cl-std=CL1.2"))
        throw std::runtime_error("could not build " + dir);
    return {label, owned<clReleaseKernel>(ctx.create_kernel("ocl_noisy_matrix_a_packed32_const")),
                   owned<clReleaseKernel>(ctx.create_kernel("ocl_noisy_matrix_b_packed"))};
}

void verify_and_time(OpenClContext &ctx, const std::vector<Variant> &cases,
                     int rows, int runs, bool is_b) {
    const int k = 4096, panel = is_b ? 64 : 32, stride = (k + 64) / 4 * panel;
    const size_t bytes = size_t(rows / panel) * stride * 4;
    const size_t local = 256, global = rows / panel * local;
    const uint8_t padding = 0xa5;
    std::mt19937 rng(10003);
    std::vector<int8_t> noise(rows * 128);
    for (auto &x : noise) x = static_cast<int8_t>(int(rng() & 63) - 16);
    std::vector<uint32_t> pairs(2 * k);
    for (int j = 0; j < k; ++j) {
        const uint32_t x = rng();
        pairs[2*j] = x & 127;
        pairs[2*j+1] = pairs[2*j] ^ (1u + ((uint64_t(x) * 127) >> 32));
    }
    std::vector<uint8_t> ref(bytes, padding), got(bytes);
    for (int row = 0; row < rows; ++row) {
        const int r = row % panel;
        const int8_t *e = noise.data() + row * 128;
        auto *dst = ref.data() + size_t(row / panel) * stride * 4;
        for (int z = 0; z < k; ++z) {
            const int in_tile = is_b ? r * 32 + z % 32
                : (r / 16) * 512 + (z / 4 % 8) * 64 + r % 16 * 4 + z % 4;
            dst[(z / 32) * panel * 32 + in_tile] = uint8_t(64 + e[pairs[2*z]] - e[pairs[2*z+1]]);
        }
    }
    auto src = owned<clReleaseMemObject>(ctx.alloc_buffer(noise.size(), CL_MEM_READ_ONLY));
    auto map = owned<clReleaseMemObject>(ctx.alloc_buffer(pairs.size()*4, CL_MEM_READ_ONLY));
    auto dst = owned<clReleaseMemObject>(ctx.alloc_buffer(bytes, CL_MEM_READ_WRITE));
    check(clEnqueueWriteBuffer(ctx.queue, src.get(), CL_TRUE, 0, noise.size(), noise.data(), 0, nullptr, nullptr));
    check(clEnqueueWriteBuffer(ctx.queue, map.get(), CL_TRUE, 0, pairs.size()*4, pairs.data(), 0, nullptr, nullptr));
    std::vector<std::vector<double>> samples(cases.size());
    for (int run = -1; run < runs; ++run) {
        for (size_t i = 0; i < cases.size(); ++i) {
            const size_t idx = (run > 0 && run % 2) ? cases.size() - 1 - i : i;
            const auto &v = cases[idx];
            auto kernel = (is_b ? v.b : v.a).get();
            if (run == -1) {
                unsigned arg = 0;
                auto bind = [&](auto value) { check(clSetKernelArg(kernel, arg++, sizeof(value), &value)); };
                bind(dst.get()); bind(src.get()); bind(map.get()); bind(rows); bind(k);
                if (is_b) { bind(panel); bind(32); }
                bind(stride); bind(0x40404040u);
                check(clEnqueueFillBuffer(ctx.queue, dst.get(), &padding, 1, 0, bytes, 0, nullptr, nullptr));
            }
            cl_event event = nullptr;
            check(clEnqueueNDRangeKernel(ctx.queue, kernel, 1, nullptr, &global, &local, 0, nullptr, &event));
            auto guard = owned<clReleaseEvent>(event);
            check(clWaitForEvents(1, &event));
            if (run == -1) {
                check(clEnqueueReadBuffer(ctx.queue, dst.get(), CL_TRUE, 0, bytes, got.data(), 0, nullptr, nullptr));
                auto diff = std::mismatch(ref.begin(), ref.end(), got.begin());
                if (diff.first != ref.end())
                    throw std::runtime_error(std::string(v.label) + " mismatch at byte " +
                                             std::to_string(diff.first - ref.begin()));
            } else {
                cl_ulong start, end;
                check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr));
                check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr));
                if (end <= start) throw std::runtime_error("invalid event timestamps");
                samples[idx].push_back((end - start) * 1e-6);
            }
        }
    }
    for (size_t i = 0; i < cases.size(); ++i) {
        auto &s = samples[i];
        std::sort(s.begin(), s.end());
        std::printf("%s %c rows=%d identical_bytes=%zu n=%d ms p25=%.6f median=%.6f p75=%.6f max=%.6f\n",
                    cases[i].label, is_b ? 'B' : 'A', rows, bytes, runs, s[runs/4],
                    s[runs/2], s[3*runs/4], s.back());
    }
}
} // namespace

int main(int argc, char **argv) try {
    if (argc < 5 || argc > 6) throw std::runtime_error("usage: arc_pack_test device-name rows odd-runs kernels [old-kernels]");
    const int rows = std::stoi(argv[2]), runs = std::stoi(argv[3]);
    if (!*argv[1] || rows < 64 || rows > 262144 || rows % 64 || runs < 1 || runs > 999 || runs % 2 == 0)
        throw std::runtime_error("invalid device, row count or run count");
#ifdef _WIN32
    _putenv_s("CP_OCL_QUEUE_PROFILING", "1");
#else
    setenv("CP_OCL_QUEUE_PROFILING", "1", 1);
#endif
    OpenClContext ctx;
    for (auto &d : OpenClContext::enumerate_devices()) {
        if (d.device_name.find(argv[1]) != std::string::npos && d.discrete && ctx.init(d)) break;
    }
    if (!ctx.queue) throw std::runtime_error("discrete GPU not found");
    std::printf("device=%s\n", ctx.device_name.c_str());
    std::vector<Variant> cases;
    if (argc == 6) cases.push_back(compile(ctx, "baseline", argv[5]));
    cases.push_back(compile(ctx, "candidate", argv[4]));
    for (bool b : {false, true}) verify_and_time(ctx, cases, rows, runs, b);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
