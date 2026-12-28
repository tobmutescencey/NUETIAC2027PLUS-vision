#include "internal.hpp"
#include <algorithm>
#include <array>
#include <opencv2/imgproc.hpp>

namespace nailong {
using namespace cv;
using namespace std;
namespace {
constexpr int rays    = 64;
constexpr int sectors = 8;
constexpr int maxSpan = 16;
const auto directions = [] {
    array<Point2f, rays> dirs{};
    for (int i = 0; i < rays; i++) {
        double t = 2 * CV_PI * i / rays;
        dirs[i]  = Point2f(cos(t), sin(t));
    }
    return dirs;
}();

float median(vector<float> samples) {
    auto mid = samples.begin() + samples.size() / 2;
    nth_element(samples.begin(), mid, samples.end());
    return *mid;
}

// 估算点到拟合椭圆的绝对距离，单位为像素。
float residual(const RotatedRect& fit, Point2f p, Point2f u) {
    const auto d = p - fit.center;
    float x = 2 * d.dot(u) / fit.size.width, y = 2 * d.dot(Point2f(-u.y, u.x)) / fit.size.height;
    return abs(sqrt(x * x + y * y) - 1) * fit.size.width * .5f;
}
} // namespace

bool refine(const Mat& src, RotatedRect& rim, bool tracking) {
    const float minor = rim.size.width * .5f, major = rim.size.height * .5f;
    const int span =
        tracking ? clamp(cvRound(minor * .17), 5, maxSpan) : clamp(cvRound(minor * .08), 3, 14);
    Rect roi = rim.boundingRect();
    roi += Size(2 * span + 8, 2 * span + 8);
    roi -= Point(span + 4, span + 4);
    roi &= Rect({}, src.size());
    if (roi.empty())
        return false;
    Mat patch;
    GaussianBlur(src(roi), patch, {5, 5}, 1);
    const double angle = rim.angle * CV_PI / 180;
    Point2f u(cos(angle), sin(angle)), v(-u.y, u.x);
    array<Point2f, rays> border, steps;
    Mat map(rays, 2 * span + 8, CV_32FC2), samples;
    for (int i = 0; i < rays; i++) {
        Point2f r = u * (minor * directions[i].x) + v * (major * directions[i].y);
        border[i] = rim.center + r;
        steps[i]  = r * (1. / norm(r));
        auto* row = map.ptr<Point2f>(i);
        for (int j = 0; j < map.cols; j++)
            row[j] = border[i] - Point2f(roi.tl()) + steps[i] * (j - span - 3.5f);
    }
    remap(patch, samples, map, Mat(), INTER_LINEAR);
    vector<Point2f> points;
    vector<int> bins;
    points.reserve(rays);
    bins.reserve(rays);
    const Rect2f valid(0, 0, patch.cols - 1, patch.rows - 1);
    for (int i = 0; i < rays; i++) {
        const auto* row                 = samples.ptr<Vec3b>(i);
        const auto* xy                  = map.ptr<Point2f>(i);
        float response[2 * maxSpan + 3] = {};
        int best                        = 0;
        float bestScore                 = 0;
        for (int j = 0; j < map.cols - 5; j++) {
            if (!valid.contains(xy[j]) || !valid.contains(xy[j + 5]))
                continue;
            auto d      = Vec3f(row[j]) - Vec3f(row[j + 5]);
            response[j] = sqrt(d.dot(d));
        }
        for (int j = 1; j < map.cols - 6; j++) {
            if (response[j] < max(response[j - 1], response[j + 1]))
                continue;
            // 对远离预测边缘且更强的背景边缘降低权重。
            float offset = (j - span - 1) / float(span);
            // 优先选择顶面与侧壁的交界，避免选中底座外侧的亮地面。
            // 只有反向边缘可用时，也保留它作为证据。
            const auto& a  = row[j];
            const auto& b  = row[j + 5];
            int contrast   = max({a[0], a[1], a[2]}) - max({b[0], b[1], b[2]});
            float strength = contrast > 5 ? response[j] : min(12.f, response[j] * .35f);
            float score    = strength / (1.f + (tracking ? 4.f : 1.f) * offset * offset);
            if (score > bestScore) {
                best      = j;
                bestScore = score;
            }
        }
        if (!best || response[best] < (tracking ? 6 : 9))
            continue;
        auto l = response[best - 1], r = response[best + 1];
        if (!valid.contains(xy[best - 1]) || !valid.contains(xy[best + 6]))
            continue;
        float offset = .5f * (r - l) / max(.001f, 2 * response[best] - l - r);
        points.push_back(border[i] + steps[i] * (best - span - 1 + offset));
        bins.push_back(i / (rays / sectors));
    }
    if (points.size() < 40)
        return false;
    auto fit = fitEllipse(points);
    if (!(fit.size.width > 0 && fit.size.height > 0))
        return false;

    // 执行一次鲁棒重拟合，剔除孤立反光点和附近的背景边缘。
    vector<float> errors;
    errors.reserve(points.size());
    double t = fit.angle * CV_PI / 180;
    Point2f axis(cos(t), sin(t));
    for (auto p : points)
        errors.push_back(residual(fit, p, axis));
    float med = median(errors);
    if (tracking && med > 2.2f)
        return false;
    auto deviations = errors;
    for (auto& e : deviations)
        e = abs(e - med);
    float limit         = max(1.0f, med + 3 * 1.4826f * median(deviations));
    int counts[sectors] = {};
    size_t kept         = 0;
    for (size_t i = 0; i < points.size(); i++) {
        if (errors[i] > limit)
            continue;
        counts[bins[i]]++;
        points[kept++] = points[i];
    }
    if (kept < 40)
        return false;
    const int covered = count_if(begin(counts), end(counts), [](int n) { return n >= 2; });
    if (tracking ? (covered < 7 || (covered == 7 && kept < 44))
                 : *min_element(begin(counts), end(counts)) < 3)
        return false;
    if (kept < points.size()) {
        points.resize(kept);
        fit = fitEllipse(points);
    }
    float sizeLimit = tracking ? min(2.f * span, major * .24f) : 2.f * span;
    if (!(norm(fit.center - rim.center) <= span && abs(fit.size.width - rim.size.width) <= sizeLimit
          && abs(fit.size.height - rim.size.height) <= sizeLimit))
        return false;
    rim = fit;
    return true;
}
} // namespace nailong
