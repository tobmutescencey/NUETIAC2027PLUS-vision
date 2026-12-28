#include "nailong/detector.hpp"
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

using namespace cv;

static Mat frame(int x, bool second = false, bool red = false) {
    Mat img(720, 1280, CV_8UC3, Scalar::all(188));
    if (x > 0) {
        circle(img, {x, 365}, 85, red ? Scalar(0, 0, 105) : Scalar(95, 0, 0), -1);
        circle(img, {x, 350}, 60, red ? Scalar(0, 0, 240) : Scalar(240, 0, 0), -1);
    }
    if (second) {
        circle(img, {920, 365}, 85, Scalar::all(20), -1);
        circle(img, {920, 350}, 60, Scalar::all(65), -1);
    }
    return img;
}

int main(int argc, char** argv) {
    if (argc != 2)
        return 1;
    nailong::Detector d(argv[1]);
    std::vector<nailong::Hit> raw;
    for (int i = 0; i < 45; i++) {
        int x     = 350 + i * 3;
        auto hits = d.update(frame(x), &raw);
        if (hits.size() != 1 || raw.size() != 1 || hits[0].name != "blue")
            return 2;
        if (norm(raw[0].rim.center - Point2f(x, 350)) > 2 || abs(raw[0].rim.size.height - 120) > 4)
            return 3;
    }
    if (!d.update(frame(0)).empty())
        return 4;
    d.reset();
    if (d.update(frame(350)).size() != 1)
        return 5;
    for (int i = 1; i <= 5; i++) {
        auto hits = d.update(frame(350, true));
        if (i == 5 && (hits.size() != 2 || hits.front().name != "black"))
            return 6;
    }
    auto changed = d.update(frame(350, false, true));
    if (changed.size() != 1 || changed[0].name != "red")
        return 7;
    auto moved = d.update(frame(710, false, true));
    if (moved.size() != 1 || abs(moved[0].rim.center.x - 710) > 2)
        return 8;
    d.setSearchInterval(1);
    if (d.update(frame(350)).size() != 1 || d.update(frame(350, true)).size() != 2)
        return 9;
    try {
        d.setSearchInterval(0);
        return 10;
    } catch (const std::invalid_argument&) {}
    try {
        d.update(frame(350), nullptr, 0);
        return 11;
    } catch (const std::invalid_argument&) {}

    // 暗光下，黑色顶面可能比侧壁更暗。
    Mat dim(720, 1280, CV_8UC3, Scalar::all(185));
    circle(dim, {430, 375}, 85, Scalar(18, 28, 16), -1);
    circle(dim, {405, 350}, 60, Scalar(4, 10, 3), -1);
    // 加入亮色条带，使蓝色顶面与侧壁连通并破坏椭圆轮廓。
    circle(dim, {830, 375}, 85, Scalar(55, 10, 2), -1);
    circle(dim, {850, 350}, 60, Scalar(112, 22, 7), -1);
    rectangle(dim, Rect(835, 390, 30, 58), Scalar(125, 24, 5), -1);
    GaussianBlur(dim, dim, {11, 11}, 2);
    auto caps = d.detect(dim);
    if (caps.size() != 2)
        return 12;
    bool dark = false, blue = false;
    for (const auto& hit : caps) {
        if (abs(hit.rim.size.height - 120) > 10)
            return 13;
        dark |= hit.name == "black" && norm(hit.rim.center - Point2f(405, 350)) < 4;
        blue |= hit.name == "blue" && norm(hit.rim.center - Point2f(850, 350)) < 4;
    }
    if (!dark || !blue)
        return 14;

    // 白色平台上快速平移和反向，顶面与底座有明显偏移。移走目标后不得靠预测补报。
    d.setSearchInterval(5);
    for (int dx : {0, 38, 88, 40, 0}) {
        Mat scene(720, 1280, CV_8UC3, Scalar::all(220));
        const Scalar tops[] = {{230, 0, 0}, {0, 0, 230}, {25, 115, 20}, {40, 40, 40}};
        const char* names[] = {"blue", "red", "green", "black"};
        for (int i = 0; i < 4; ++i) {
            Point center(150 + 280 * i + dx, 320);
            circle(scene, center + Point(24, 26), 72, tops[i] * .4, -1);
            circle(scene, center, 50, tops[i], -1);
        }
        auto found = d.update(scene);
        if (found.size() != 4)
            return 15;
        for (int i = 0; i < 4; ++i) {
            bool correct = false;
            for (const auto& hit : found)
                if (hit.name == names[i] && norm(hit.rim.center - Point2f(150 + 280 * i + dx, 320)) < 4
                    && abs(hit.rim.size.height - 100) < 8)
                    correct = true;
            if (!correct)
                return 16;
        }
    }
    if (!d.update(Mat(720, 1280, CV_8UC3, Scalar::all(220))).empty())
        return 17;

    // 两个相距足够远的同色顶面必须保留各自的轨迹。
    d.reset();
    for (int dx : {0, 4, 10, 16, 24}) {
        Mat pair = frame(300 + dx);
        circle(pair, {850 + dx, 365}, 85, Scalar(95, 0, 0), -1);
        circle(pair, {850 + dx, 350}, 60, Scalar(240, 0, 0), -1);
        auto found = d.update(pair, &raw);
        if (found.size() != 2 || raw.size() != 2 || found[0].name != "blue"
            || found[1].name != "blue" || abs(found[1].rim.center.x - found[0].rim.center.x - 550) > 1)
            return 18;
        // 原始输出顺序不固定。滤波后的坐标短暂滞后，单独核对本帧测量。
        for (int x : {300 + dx, 850 + dx})
            if (norm(raw[0].rim.center - Point2f(x, 350)) > 1
                && norm(raw[1].rim.center - Point2f(x, 350)) > 1)
                return 19;
    }
}
