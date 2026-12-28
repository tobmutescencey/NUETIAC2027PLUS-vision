#include "nailong/detector.hpp"
#include <opencv2/imgproc.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2)
        return 1;
    nailong::Detector detector(argv[1]);
    cv::Mat blank(360, 640, CV_8UC3, cv::Scalar::all(180));
    auto frame = [&](int x) {
        cv::Mat img = blank.clone();
        cv::circle(img, {x, 180}, 55, {90, 0, 0}, -1);
        cv::circle(img, {x, 180}, 38, {255, 0, 0}, -1);
        return img;
    };
    auto image      = frame(320);
    const auto copy = image.clone();
    std::vector<nailong::Hit> raw;
    const auto hits = detector.update(image, &raw);
    if (hits.size() != 1 || raw.size() != 1 || hits[0].name != "blue"
        || cv::norm(hits[0].rim.center - cv::Point2f(320, 180)) > 1
        || std::abs(hits[0].rim.size.height - 76) > 4)
        return 2;
    if (cv::norm(image, copy, cv::NORM_INF) != 0)
        return 3;
    const auto next = frame(326);
    auto single     = detector.detect(next);
    auto tracked    = detector.update(next);
    if (single.size() != 1 || tracked.size() != 1
        || single[0].rim.center.x - tracked[0].rim.center.x < 5)
        return 4;
    detector.reset();
    auto fresh = detector.update(next);
    if (fresh.size() != 1 || fresh[0].rim.center != single[0].rim.center)
        return 5;
    if (!detector.update(blank, &raw).empty() || !raw.empty())
        return 6;
    try {
        detector.detect(cv::Mat());
        return 7;
    } catch (const std::invalid_argument&) {}
}
