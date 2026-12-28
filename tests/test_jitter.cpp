#include "stabilize.hpp"
#include <iostream>
#include <random>

// 直径 100 px 的顶面，进行 100 轮独立测试，并排除初始收敛阶段。
static bool verify(float speed, double maxRms) {
    std::mt19937 rng(32);
    std::normal_distribution<float> noise(0, .75f);
    double error = 0, delta = 0;
    for (int trial = 0; trial < 100; ++trial) {
        cv::RotatedRect cap({noise(rng), noise(rng)}, {85, 100}, 0);
        nailong::Stabilizer filter(cap);
        for (int i = 0; i < 300; ++i) {
            const cv::Point2f truth(speed * i, 0);
            cap.center = truth + cv::Point2f{noise(rng), noise(rng)};
            auto last  = filter.output.center;
            auto p     = filter.update(cap).center;
            if (i < 20)
                continue;
            error += (p - truth).dot(p - truth);
            delta += (p - last).dot(p - last);
        }
    }
    const double rms  = std::sqrt(error / 28000);
    const double step = std::sqrt(delta / 28000);
    std::cout << "Speed=" << speed << " px/frame RMS (px) position=" << rms << " step=" << step
              << '\n';
    return rms < maxRms && (speed != 0 || step < .02);
}

int main() { return verify(0.f, .2) && verify(1.f, 1.35) && verify(4.f, 1.9) ? 0 : 1; }
