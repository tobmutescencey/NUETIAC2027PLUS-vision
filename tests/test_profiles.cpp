#include "color.hpp"
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <stdexcept>

using namespace cv;
using namespace nailong;

static Profiles parse(const std::string& text) {
    std::istringstream input(text);
    return readProfiles(input);
}

static void expectInvalid(const std::string& text) {
    try {
        parse(text);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Unexpectedly accepted: " + text);
}

int main() {
    const std::string header = "@profiles 1\n";
    const std::string sample = header + "black 168 10 70 255 85 255\nblack 20 22 70 255 45 255\n";
    // 显式配置里即使沿用旧类别名，也不能自动触发暗部策略。
    const auto ordinary = parse(sample + "@profile black start=75 low_step=3 step=7\n");
    const auto& p = ordinary.front();
    if (ordinary.size() != 1 || p.ranges.size() != 2 || p.geometry != Geometry::Standard
        || p.morphology != Morphology::Close || p.appearance != Appearance::HSV
        || p.scanStart != 75 || p.lowStep != 3 || p.step != 7)
        return 1;
    Mat hsv = (Mat_<Vec3b>(1, 4) << Vec3b(179, 200, 90), Vec3b(1, 200, 90),
               Vec3b(21, 200, 55), Vec3b(90, 200, 90));
    if (countNonZero(colorMask(p, hsv)) != 3)
        return 2;

    const std::string bands = "sky 95 121 35 174 130 255\nink 0 179 0 255 0 90\n";
    const std::string options =
        "@profile ink start=0 geometry=dark morph=open disk=both appearance=reflective low_step=5\n"
        "@profile sky start=130 appearance=blue";
    auto renamed = parse(header + bands + options + " reflection=ink\n");
    const std::string target = "ink";
    const auto& ink = profileFor(renamed, target);
    if (ink.geometry != Geometry::Dark || ink.morphology != Morphology::Open
        || ink.disk != DiskSearch::Both || ink.lowStep != 5)
        return 3;

    // 反光中心不在暗色 HSV 内，必须由同一组侧壁证据支持改判和局部复核。
    Mat image(240, 240, CV_8UC3, Scalar::all(15));
    circle(image, {120, 120}, 50, Scalar(170, 110, 80), -1);
    const Hit sky{"sky", RotatedRect({120, 120}, {100, 100}, 0), 1};
    std::vector<Hit> hits{sky};
    verifyAppearance(renamed, image, hits);
    if (hits.size() != 1 || hits.front().name != "ink" || !matchesTrack(ink, image, sky.rim)
        || matchesTrack(profileFor(renamed, "sky"), image, sky.rim))
        return 4;
    hits = {sky};
    verifyAppearance(parse(header + bands + options), image, hits);
    if (!hits.empty())
        return 5;

    auto old = parse("light_blue 95 121 35 174 130 255\nblack 0 179 0 255 0 90\n");
    if (profileFor(old, "light_blue").reflectionTarget != "black"
        || profileFor(old, "black").disk != DiskSearch::Both)
        return 6;
    expectInvalid(header + bands + options + " reflection=missing");
    expectInvalid(sample);
    expectInvalid(sample + "@profile black start=75 step=0");
    expectInvalid(sample + "@profile black start=75 start=70");
    expectInvalid(sample + "@profile black start=75 morph=oops");
    expectInvalid(sample + "@profile black start=75\n@profile black start=60");
    expectInvalid(sample + "@profile black start=256");
    expectInvalid(sample + "@profile black start=75 low_edges=49");
    expectInvalid(sample + "@profile black start=75 low_step=-1");
}
