#pragma once
#include "nailong/detector.hpp"
#include <istream>

namespace nailong {
struct HSVRange {
    int h, H, s, S, v, V;
};

enum class Morphology { Close, Open };
enum class Geometry { Standard, Dark };
enum class DiskSearch { None, Bright, Dark, Both };
enum class Appearance { HSV, Blue, Reflective };

struct ColorProfile {
    std::string name;
    std::vector<HSVRange> ranges;
    Morphology morphology = Morphology::Close;
    Geometry geometry     = Geometry::Standard;
    DiskSearch disk       = DiskSearch::Bright;
    Appearance appearance = Appearance::HSV;
    std::string reflectionTarget;
    int scanStart = 0;
    int lowStep   = 2;
    int step      = 10;
    int lowEdges  = 31;
};

using Profiles = std::vector<ColorProfile>;
Profiles readProfiles(std::istream& input);
Profiles loadProfiles(const std::string& path);
const ColorProfile& profileFor(const Profiles& profiles, const std::string& name);
cv::Mat colorMask(const ColorProfile& profile, const cv::Mat& hsv);
bool matchesTrack(const ColorProfile& profile, const cv::Mat& src, const cv::RotatedRect& rim);
void verifyAppearance(const Profiles& profiles, const cv::Mat& src, std::vector<Hit>& hits);
} // namespace nailong
