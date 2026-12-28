#include "internal.hpp"
#include <algorithm>
#include <opencv2/imgproc.hpp>

using namespace cv;
using namespace std;
namespace nailong {
// 黑色顶面反光时会呈蓝灰色。结合侧壁和顶面的蓝色分量复核。
enum class Evidence { Unknown, Blue, Reflection };
static Evidence blueEvidence(const Mat& src, const RotatedRect& rim) {
    float angle = rim.angle * CV_PI / 180;
    Point2f u(cos(angle), sin(angle)), v(-u.y, u.x);
    const Rect bounds({}, src.size());
    int dark = 0, blue = 0, vivid = 0, pale = 0;
    for (int i = 0; i < 32; ++i) {
        float t      = i * CV_PI / 16;
        auto r       = u * (.5f * rim.size.width * cos(t)) + v * (.5f * rim.size.height * sin(t));
        Point inside = rim.center + .65f * r, outside = rim.center + 1.28f * r;
        if (!bounds.contains(inside) || !bounds.contains(outside))
            continue;
        auto a = src.at<Vec3b>(inside), b = src.at<Vec3b>(outside);
        vivid += a[0] > a[2] + 48 && a[0] > a[1] + 18;
        pale += a[0] > 205 && a[0] > a[2] + 6 && a[0] > a[1] + 5;
        dark += max({b[0], b[1], b[2]}) < 55;
        blue += b[0] > b[2] + 25 && b[0] > b[1] + 12 && b[0] >= 60;
    }
    if (dark >= 8 && blue < 4 && vivid >= 18)
        return Evidence::Reflection;
    if (vivid >= 22 || (blue >= 8 && pale >= 18))
        return Evidence::Blue;
    return Evidence::Unknown;
}

bool matchesTrack(const ColorProfile& profile, const Mat& src, const RotatedRect& rim) {
    int radius = max(2, cvRound(.24 * rim.size.width));
    Rect box(
        cvRound(rim.center.x) - radius, cvRound(rim.center.y) - radius, radius * 2, radius * 2);
    if ((box & Rect({}, src.size())) != box)
        return false;
    Mat patch, hsv;
    resize(src(box), patch, {10, 10}, 0, 0, INTER_AREA);
    cvtColor(patch, hsv, COLOR_BGR2HSV);
    const bool matches = countNonZero(colorMask(profile, hsv)) >= 60;
    if (profile.appearance == Appearance::Blue)
        return matches && blueEvidence(src, rim) == Evidence::Blue;
    return matches
        || (profile.appearance == Appearance::Reflective
            && blueEvidence(src, rim) == Evidence::Reflection);
}

void verifyAppearance(const Profiles& profiles, const Mat& src, vector<Hit>& hits) {
    // 全图搜索允许改判类别，局部跟踪只验证原身份。
    hits.erase(
        remove_if(
            hits.begin(), hits.end(),
            [&](Hit& hit) {
                const auto& profile = profileFor(profiles, hit.name);
                if (profile.appearance != Appearance::Blue)
                    return false;
                const auto evidence = blueEvidence(src, hit.rim);
                if (evidence == Evidence::Blue)
                    return false;
                if (evidence != Evidence::Reflection || profile.reflectionTarget.empty())
                    return true;
                hit.name = profile.reflectionTarget;
                return false;
            }),
        hits.end());
    // 彩色物块的暗色侧壁也可能被拟合成黑色椭圆。
    // 近似俯视时，底座投影通常比顶面更宽。
    vector<RotatedRect> colored;
    for (const auto& hit : hits)
        if (profileFor(profiles, hit.name).geometry != Geometry::Dark)
            colored.push_back(hit.rim);
    hits.erase(
        remove_if(
            hits.begin(), hits.end(),
            [&](const Hit& hit) {
                if (profileFor(profiles, hit.name).geometry != Geometry::Dark)
                    return false;
                for (const auto& rim : colored)
                    if (rim.size.width > .8f * rim.size.height
                        && norm(hit.rim.center - rim.center)
                               < .54f * (hit.rim.size.height + rim.size.height))
                        return true;
                return false;
            }),
        hits.end());
}

} // namespace nailong
