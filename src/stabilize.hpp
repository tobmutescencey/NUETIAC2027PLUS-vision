#pragma once
#include <algorithm>
#include <cmath>
#include <opencv2/core.hpp>
#include <vector>

namespace nailong {
// 至少三条独立轨迹的位移方向一致时，才确认共同运动。
inline cv::Point2f commonMotion(const std::vector<cv::Point2f>& steps) {
    if (steps.size() < 3)
        return {};
    std::vector<float> x, y;
    for (auto d : steps) {
        x.push_back(d.x);
        y.push_back(d.y);
    }
    auto median = [](auto& v) {
        std::sort(v.begin(), v.end());
        return .5f * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
    };
    cv::Point2f shift(median(x), median(y));
    double length = cv::norm(shift);
    if (length < 2.)
        return {};
    size_t votes = 0;
    for (auto d : steps)
        if (cv::norm(d - shift) <= std::max(2., .45 * length))
            ++votes;
    return votes >= 3 && votes * 2 > steps.size() ? shift : cv::Point2f{};
}

struct Stabilizer {
    cv::RotatedRect output;
    cv::Point2f mean, last;
    int age = 1;
    cv::Point2f velocity{};
    int motionFrames = 0;

    explicit Stabilizer(cv::RotatedRect first)
        : output(first)
        , mean(first.center)
        , last(first.center) {}

    cv::RotatedRect
        update(const cv::RotatedRect& measurement, cv::Point2f shift = {}, float dt = 1.f / 30) {
        const auto p          = measurement.center;
        const auto d          = p - output.center;
        const float radius    = std::clamp(output.size.height * .025f, 1.5f, 3.f);
        const double distance = cv::norm(d);
        // 连续两次位移方向一致时，确认中等幅度的移动。
        const bool follows = shift.dot(shift) > 0
                          && cv::norm(p - last - shift) <= std::max(3., .6 * cv::norm(shift));
        const bool moving = follows || distance > 4 * radius
                         || (distance > radius && d.dot(last - output.center) > distance * radius);
        // 仅在确认运动后启用随速度变化的滤波截止频率。
        auto gainFor = [dt](float hz) {
            float t = 2.f * float(CV_PI) * hz * dt;
            return t / (1.f + t);
        };
        velocity += gainFor(1.f) * (d / dt - velocity);
        last = p;
        if (moving) {
            output.center = mean = p;
            age                  = 1;
            motionFrames         = 8;
        } else if (motionFrames > 0 && distance <= 4 * radius) {
            auto speed = cv::norm(velocity);
            float gain = gainFor(.8f + .10f * speed);
            output.center += gain * d;
            mean = output.center;
            if (distance > radius * .65f && d.dot(velocity) > 0)
                motionFrames = 8;
            else
                --motionFrames;
        } else if (distance <= radius * 2) {
            age = std::min(age + 1, 24);
            mean += (p - mean) * (1.f / age);
            // 暂时保持显示中心时，仍继续累积细小位移。
            if (age <= 16)
                output.center = mean;
            else if (cv::norm(mean - output.center) > .08f * radius)
                output.center += (mean - output.center) * .2f;
        }
        const float gain = moving ? .6f : .15f;
        output.size.width += gain * (measurement.size.width - output.size.width);
        output.size.height += gain * (measurement.size.height - output.size.height);
        // 椭圆方向每 180 度重复一次。
        output.angle += gain * std::remainder(measurement.angle - output.angle, 180.f);
        return output;
    }
};
} // namespace nailong
