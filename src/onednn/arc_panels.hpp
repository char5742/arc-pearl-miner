#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace arc {
struct Shape {
    int rows;
    int cols;
};

// B570, 16x16 hash tiles, K=4096. A 2048² panel takes ~49 ms.
// Each halving saves abort latency but pays another dispatch and kernel tail.
// In a two-deep queue, a notify sees half the current panel and one queued
// panel on average. Minimize the estimated lost fraction d/t + 1.5*t/H,
// where H is the job interval and d approximates dispatch plus the panel tail.
inline Shape panel_for_ms(double horizon, double dispatch_ms) {
    constexpr Shape choices[] = {{1024, 1024}, {1024, 2048}, {2048, 2048},
                                 {2048, 4096}, {4096, 4096}};
    double t = 49.0 / 4;
    for (int i = 0; i < 4; ++i, t *= 2) {
        // Adjacent costs cross at H = 3*t²/d.
        if (horizon * dispatch_ms <= 3 * t * t) return choices[i];
    }
    return choices[4];
}

struct RecentTimes {
    void add(double ms) {
        samples[cursor] = ms;
        cursor = (cursor + 1) % samples.size();
        count = std::min(count + 1, samples.size());
    }
    double median() const {
        auto sorted = samples;
        std::sort(sorted.begin(), sorted.begin() + count);
        return sorted[count / 2];
    }
    std::array<double, 5> samples{};
    std::size_t cursor = 0, count = 0;
};

// Update only at job boundaries. Retain the original geometry until the
// interval estimate has enough history. A delayed scan can also reflect
// GPU contention or a clock change, so bound its influence on the cost.
class PanelPlanner {
public:
    void completed(double scan_ms, int rows, int cols, Shape p) {
        if (scan_ms <= 0 || rows < p.rows || cols < p.cols || rows % p.rows || cols % p.cols) return;
        const double panels = double(rows / p.rows) * (cols / p.cols);
        const double nominal_ms = 49.0 * p.rows * p.cols / (2048 * 2048);
        excess_.add(scan_ms / panels - nominal_ms);
    }

    Shape next(double now_seconds) {
        if (previous_ >= 0 && now_seconds > previous_)
            jobs_.add((now_seconds - previous_) * 1000);
        previous_ = now_seconds;
        // ~60 us command/tail allowance in quiet windows. At 1 ms of
        // excess per panel a 30 s job already favors the largest grid.
        const double cost = excess_.count < 3 ? 0.060 : std::clamp(excess_.median(), 0.060, 1.0);
        excess_ = {};
        return jobs_.count < 3 ? Shape{4096, 4096} : panel_for_ms(jobs_.median(), cost);
    }
private:
    RecentTimes jobs_, excess_;
    double previous_ = -1;
};
} // namespace arc
