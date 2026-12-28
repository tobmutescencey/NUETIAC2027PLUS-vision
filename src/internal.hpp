#pragma once
#include "color.hpp"
#include "stabilize.hpp"

namespace nailong {
struct Track {
    std::string name;
    Stabilizer filter;
    int missed = 0;
    cv::RotatedRect measured;
    cv::Point2f velocity{};
    float score = 0;
    explicit Track(const Hit& hit)
        : name(hit.name)
        , filter(hit.rim)
        , measured(hit.rim)
        , score(hit.score) {}
};

void scanColor(
    const ColorProfile& profile, const cv::Mat& src, const cv::Mat& a, const cv::Mat& hsv,
    const cv::Mat& v, double scale, const std::vector<Track>& previous, std::vector<Hit>& hits);
bool refine(const cv::Mat& src, cv::RotatedRect& rim, bool tracking);
cv::Point2f estimateShift(const std::vector<Hit>& now, const std::vector<Track>& previous);
void smooth(std::vector<Hit>& hits, std::vector<Track>& tracks, float dt);
} // namespace nailong
