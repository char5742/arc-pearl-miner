#ifdef NDEBUG
#undef NDEBUG
#endif
#include "arc_panels.hpp"
#include "case5_walk.hpp"
#include <cassert>

int main() {
    using case5_walk::strip8_shift;
    assert(strip8_shift(0, 16) < 0 && strip8_shift(48, 128) < 0);
    assert(strip8_shift(128, 17) < 0 && strip8_shift(128, 8) < 0);
    assert(strip8_shift(65536, 16) < 0 && strip8_shift(128, 65536) < 0);
    for (unsigned rows = 1; rows <= 512; rows *= 2) {
        for (unsigned cols : {16u, 24u, 64u, 128u, 256u, 512u}) {
            int k = strip8_shift(rows, cols);
            assert(k >= 0 && (1u << k) == rows);
            for (unsigned g = 0; g < rows * cols; ++g) {
                unsigned n = ((g >> k) & ~7u) | (g & 7);
                unsigned m = ((g >> 3) & (rows - 1)) ^ ((n & 8) ? rows - 1 : 0);
                assert(n < cols && m < rows);
                unsigned step = ((n / 8) % 2) ? rows - 1 - m : m;
                assert((n / 8 * rows + step) * 8 + n % 8 == g);
            }
        }
    }
    for (double gap : {0.060, 0.25, 0.5, 1.0}) for (int h = 1; h <= 600000; h += 17) {
        const auto p = arc::panel_for_ms(h, gap);
        assert(8192 % p.rows == 0 && 8192 % p.cols == 0);
        const auto cost = [h, gap](double ms) { return gap / ms + 1.5 * ms / h; };
        const double chosen = 49.0 * p.rows * p.cols / (2048 * 2048);
        for (double t = 12.25; t <= 196; t *= 2)
            assert(cost(chosen) <= cost(t) + 1e-12);
    }
    arc::PanelPlanner history;
    for (double t : {0., 35., 69.}) assert(history.next(t).rows == 4096);
    for (double t : {103., 138., 172., 173., 1000.}) {
        auto p = history.next(t);
        assert(p.rows == 2048 && p.cols == 2048);
    }
    for (int i = 1; i <= 5; ++i) history.next(1000 + 4 * i);
    assert(history.next(1024).rows == 1024);
    assert(history.next(1028).cols == 1024);
    for (int i = 1; i <= 5; ++i) history.next(1028 + 600 * i);
    assert(history.next(4628).rows == 4096);

    arc::PanelPlanner busy;
    for (int t : {0, 35, 70}) busy.next(t);
    for (int t : {784, 783, 1784, 784, 782}) busy.completed(t, 8192, 8192, {4096, 4096});
    auto quiet = busy.next(105);
    assert(quiet.rows == 2048 && quiet.cols == 2048);  // isolated interruption
    for (int t : {790, 810, 845, 830, 822}) busy.completed(t, 8192, 8192, {2048, 2048});
    assert(busy.next(140).rows == 4096);  // sustained excess
    for (int i = 0; i < 4; ++i) busy.completed(783, 8192, 8192, {4096, 4096});
    assert(busy.next(175).rows == 2048);  // recovery
    for (int i = 0; i < 4; ++i) busy.completed(1600, 2049, 8192, {2048, 2048});
    assert(busy.next(210).rows == 2048);  // partial panels excluded
}
