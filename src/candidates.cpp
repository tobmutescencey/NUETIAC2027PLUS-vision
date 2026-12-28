#include "internal.hpp"
#include <algorithm>
#include <opencv2/imgproc.hpp>

using namespace cv;
using namespace std;
namespace nailong {
// 反光可能使顶面与一段侧壁连在一起。先用最大
// 内切圆估计候选位置，再要求原图边缘提供足够证据。
static bool tryDisk(
    const Mat& binary, Point origin, const Mat& src, double scale, const string& name,
    vector<Hit>& hits) {
    Mat padded, distances;
    copyMakeBorder(binary, padded, 1, 1, 1, 1, BORDER_CONSTANT | BORDER_ISOLATED, Scalar());
    distanceTransform(padded, distances, DIST_L2, 5);
    double radius;
    Point peak;
    minMaxLoc(distances, nullptr, &radius, nullptr, &peak);
    if (radius < 12)
        return false;
    Point2f center = Point2f(origin + peak) - Point2f(1, 1);
    float diameter = 2 * radius;
    float rank     = 32.f;
    for (const auto& hit : hits) {
        float outer     = hit.rim.size.height;
        double distance = norm(hit.rim.center - center);
        if (distance >= .5 * max(diameter, outer))
            continue;
        // 已验证的内圈可以替代更大的同心底座边缘。
        if (distance > .28 * outer || diameter < .60 * outer || diameter > .82 * outer)
            return false;
        rank = max(rank, hit.score + 1.f);
    }
    RotatedRect rim(
        (center + Point2f(.5, .5)) / scale - Point2f(.5, .5),
        Size2f(diameter / scale, diameter / scale), 0);
    if (!refine(src, rim, true))
        return false;
    const Rect bounds = rim.boundingRect();
    if ((bounds & Rect({}, src.size())) != bounds)
        return false;
    // 排除候选圆内部纹理过多或明暗变化过大的区域。
    int half = cvRound(.22 * rim.size.width);
    Mat interior;
    resize(
        src(Rect(cvRound(rim.center.x) - half, cvRound(rim.center.y) - half, 2 * half, 2 * half)),
        interior, {10, 10}, 0, 0, INTER_AREA);
    Scalar mean, deviation;
    meanStdDev(interior, mean, deviation);
    if (norm(deviation) > 20)
        return false;
    rim.center = (rim.center + Point2f(.5, .5)) * scale - Point2f(.5, .5);
    rim.size.width *= scale;
    rim.size.height *= scale;
    hits.push_back({name, rim, rank});
    return true;
}

void scanColor(
    const ColorProfile& c, const Mat& src, const Mat& a, const Mat& hsv, const Mat& v, double scale,
    const vector<Track>& previous, vector<Hit>& hits) {
    const bool dark = c.geometry == Geometry::Dark;
    Mat mask        = colorMask(c, hsv), cap;
    if (c.morphology == Morphology::Open)
        morphologyEx(mask, mask, MORPH_OPEN, Mat(), Point(-1, -1), 2);
    else
        morphologyEx(mask, mask, MORPH_CLOSE, Mat());
    vector<vector<Point>> blobs;
    findContours(mask, blobs, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    for (auto& blob : blobs) {
        Rect box = boundingRect(blob);
        if (box.width < 16 || box.height < 12 || contourArea(blob) < 160)
            continue;
        if (dark && box.area() > mask.total() * .3
            && (box.height == mask.rows || box.width == mask.cols))
            continue;
        bool hasSidewall = false;
        // 在每个颜色区域内用多个亮度阈值寻找闭合的亮色顶面。

        // 灰度开运算可与阈值操作交换顺序，因此每个区域只做一次。
        // 掩膜外像素也为 0，所以亮度为 0 的情况单独处理。
        Mat opened = Mat::zeros(box.size(), CV_8U);
        v(box).copyTo(opened, mask(box));
        morphologyEx(
            opened, opened, MORPH_OPEN, Mat(), Point(-1, -1), 2, BORDER_CONSTANT, Scalar(0));
        double maxV;
        minMaxLoc(opened, nullptr, &maxV);
        for (int level = c.scanStart; level <= maxV; level += (level < 66 ? c.lowStep : c.step)) {
            if (level == 0)
                morphologyEx(
                    mask(box), cap, MORPH_OPEN, Mat(), Point(-1, -1), 2,
                    BORDER_CONSTANT | BORDER_ISOLATED, Scalar(0));
            else
                threshold(opened, cap, level - 1, 255, THRESH_BINARY);
            vector<vector<Point>> contours;
            findContours(cap, contours, RETR_EXTERNAL, CHAIN_APPROX_NONE, box.tl());
            for (auto& p : contours) {
                if (p.size() < 40)
                    continue;
                double area = contourArea(p);
                if (area < 160 || area < box.area() * .045)
                    continue;
                auto e  = fitEllipse(p);
                float w = e.size.width, h = e.size.height;
                if (w < 11 || h < 16 || w < h * .42 || abs(area / (CV_PI * w * h * .25) - 1) > .09)
                    continue;
                double t = e.angle * CV_PI / 180;
                Point2f u(cos(t), sin(t)), b(-u.y, u.x);
                double error = 0;
                for (auto q : p) {
                    Point2f d = Point2f(q) - e.center;
                    error += abs(2 * hypot(d.dot(u) / w, d.dot(b) / h) - 1);
                }
                error /= p.size();
                if (error > .055)
                    continue;
                int edge = 0, bright = 0, sides = 0;
                for (int i = 0; i < 48; i++) {
                    double k  = i * CV_PI / 24;
                    Point2f r = u * (w * .5 * cos(k)) + b * (h * .5 * sin(k));
                    Point in = e.center + r * .91, out = e.center + r * 1.09;
                    if (!Rect({}, a.size()).contains(out) || !Rect({}, a.size()).contains(in))
                        continue;
                    // 顶面边缘外侧通常还能看到一圈同色侧壁。
                    if (mask.at<uchar>(out))
                        sides++;
                    if (v.at<uchar>(in) > v.at<uchar>(out) + 12)
                        bright++;
                    if (norm(Vec3f(a.at<Vec3b>(in)) - Vec3f(a.at<Vec3b>(out)))
                        > (v.at<uchar>(in) < 90 ? 8 : 18))
                        edge++;
                }
                if (edge < (level < 75 ? c.lowEdges : 36) || (dark && sides < 8 && bright < 10))
                    continue;
                // 暗色纹理区域容易产生细长的不完整轮廓。
                // 斜视时要求椭圆更规整，或边缘证据更充分。
                if (dark && w < .8f * h && (error > .035 || (bright < 10 && error > .02)))
                    continue;
                float score = edge + .15 * bright - 150 * error + .25 * sides;
                // 去重前先给相互重叠的同心椭圆排序。
                for (const auto& track : previous) {
                    const auto& last = track.filter.output;
                    if (track.name == c.name
                        && norm(e.center - last.center * scale) < .65 * last.size.height * scale) {
                        double ratio = h / (last.size.height * scale);
                        if (ratio > 1.13)
                            score -= 16;
                        break;
                    }
                }
                hasSidewall |= sides >= 12;
                hits.push_back({c.name, e, score});
            }
        }
        // 黑色顶面略亮于侧壁时，在暗色连通域内部找亮盘。排除截断的背景块。
        if (c.disk == DiskSearch::Both && box.area() < .04 * mask.total()
            && min(box.width, box.height) >= 32 && contourArea(blob) > .5 * box.area() && box.x > 0
            && box.y > 0 && box.br().x < mask.cols && box.br().y < mask.rows) {
            for (int level : {26, 22, 30, 34}) {
                threshold(opened, cap, level, 255, THRESH_BINARY);
                if (tryDisk(cap, box.tl(), src, scale, c.name, hits))
                    break;
            }
        }
        if (!hasSidewall && c.disk == DiskSearch::Bright && box.width >= 26 && box.height >= 26
            && box.area() < .15 * mask.total()) {
            for (float fraction : {.75f, .5f}) {
                threshold(opened, cap, maxV * fraction, 255, THRESH_BINARY);
                if (tryDisk(cap, box.tl(), src, scale, c.name, hits))
                    break;
            }
        }
    }
    if (c.disk == DiskSearch::Dark || c.disk == DiskSearch::Both) {
        for (int level : {18, 21, 25, 36, 42, 48, 55}) {
            threshold(v, cap, level, 255, THRESH_BINARY_INV);

            findContours(cap, blobs, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
            for (auto& blob : blobs) {
                auto box = boundingRect(blob);
                if (min(box.width, box.height) < 28 || box.area() > .12 * mask.total()
                    || contourArea(blob) < .42 * box.area())
                    continue;
                if (countNonZero(mask(box)) > .35 * box.area())
                    tryDisk(cap(box), box.tl(), src, scale, c.name, hits);
            }
        }
    }
}

} // namespace nailong
