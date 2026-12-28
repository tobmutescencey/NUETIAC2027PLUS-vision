#include "stabilize.hpp"
#include <iostream>
#include <random>
using nailong::commonMotion;
using nailong::Stabilizer;

int main() {
    cv::RotatedRect rim({500, 300}, {85, 100}, 179);
    Stabilizer filter(rim);
    std::mt19937 rng(42);
    std::normal_distribution<float> noise(0, .75);
    auto old    = rim.center;
    double raw2 = 0, old2 = 0, new2 = 0;
    for (int i = 0; i < 300; ++i) {
        auto m = rim;
        m.center += cv::Point2f(noise(rng), noise(rng));
        auto d = m.center - old;
        old += d * std::clamp(float(cv::norm(d) / 6), .25f, 1.f);
        auto out = filter.update(m);
        raw2 += std::pow(cv::norm(m.center - rim.center), 2);
        old2 += std::pow(cv::norm(old - rim.center), 2);
        new2 += std::pow(cv::norm(out.center - rim.center), 2);
    }
    std::cout << "RMS position error (px), raw / old / new: " << sqrt(raw2 / 300) << " "
              << sqrt(old2 / 300) << " " << sqrt(new2 / 300) << "\n";
    if (new2 >= old2)
        return 1;
    auto before = filter.output.center;
    rim.center.x += 7;
    if (filter.update(rim).center != before)
        return 2;
    if (filter.update(rim).center != rim.center)
        return 3;
    rim.center.y += 20;
    if (filter.update(rim).center != rim.center)
        return 4;
    for (int i = 0; i < 60; ++i) {
        rim.center.x += .15f;
        if (cv::norm(filter.update(rim).center - rim.center) > 3)
            return 5;
    }
    // 相机平移时，中等幅度的运动不应被延迟一帧。
    Stabilizer pan(rim);
    auto shift = commonMotion({
        {-9,  1},
        {-8,  0},
        {-8,  1},
        {20, 10}
    });
    rim.center.x -= 8;
    if (pan.update(rim, shift).center != rim.center)
        return 6;
    if (commonMotion({
            {8, 0},
            {0, 0},
            {0, 1}
    })
        != cv::Point2f{})
        return 7;
    if (commonMotion({
            {8, 0},
            {8, 0}
    })
        != cv::Point2f{})
        return 8;
    if (commonMotion({
            {1, 0},
            {1, 0},
            {1, 0}
    })
        != cv::Point2f{})
        return 9;
}
