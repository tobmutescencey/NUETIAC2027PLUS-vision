#include "internal.hpp"
#include <algorithm>
#include <iterator>
#include <opencv2/imgproc.hpp>
#include <set>
#include <stdexcept>
using namespace cv;
using namespace std;
namespace nailong {
struct Detector::Impl {
    Profiles colors;
    vector<Track> tracks;
    Size size;
    int interval    = 5;
    int sinceSearch = 0;
    vector<Hit> follow(const Mat& src, Point2f shift = {}) const;
    vector<Hit> run(const Mat& src, const vector<Track>& previous) const;
};

Detector::Detector(const string& config)
    : impl(make_unique<Impl>()) {
    impl->colors = loadProfiles(config);
}
Detector::~Detector() = default;

void Detector::reset() {
    impl->tracks.clear();
    impl->sinceSearch = 0;
}
void Detector::setSearchInterval(int frames) {
    if (frames < 1)
        throw invalid_argument("Search interval must be positive");
    impl->interval = frames;
    reset();
}

vector<Hit> Detector::detect(const Mat& bgr) const { return impl->run(bgr, {}); }

// 对局部与全图候选使用同一重叠判据，避免顶面和底座重复输出。
static bool overlaps(const Hit& a, const Hit& b) {
    return norm(a.rim.center - b.rim.center) < .51 * (a.rim.size.height + b.rim.size.height);
}

vector<Hit> Detector::update(const Mat& bgr, vector<Hit>* raw, float dtSeconds) {
    if (!isfinite(dtSeconds) || dtSeconds <= 0)
        throw invalid_argument("Invalid frame interval");
    if (bgr.size() != impl->size)
        reset();
    impl->size = bgr.size();
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw invalid_argument("Expected non-empty CV_8UC3 BGR image");
    vector<Hit> hits;
    if (impl->interval > 1 && !impl->tracks.empty())
        hits = impl->follow(bgr);
    if (hits.empty() || hits.size() != impl->tracks.size()
        || ++impl->sinceSearch >= impl->interval) {
        impl->sinceSearch = 0;
        auto full         = impl->run(bgr, impl->tracks);
        // 用本帧可靠的同色匹配补偿相机位移。重新搜索仍须通过边缘与颜色验证。
        if (impl->interval > 1 && hits.size() < impl->tracks.size()) {
            auto shift = estimateShift(full, impl->tracks);
            if (norm(shift) > 0) {
                auto compensated = impl->follow(bgr, shift);
                for (const auto& hit : compensated) {
                    auto match = find_if(hits.begin(), hits.end(), [&](const Hit& local) {
                        return overlaps(local, hit);
                    });
                    if (match == hits.end())
                        hits.push_back(hit);
                    else if (match->name == hit.name)
                        *match = hit;
                }
            }
        }
        // 全图复核时保留已经验证的局部边缘，即使发生短暂的
        // 分割漏检也一样。保留的边缘都必须有当前帧的图像证据。
        for (auto& hit : full) {
            bool duplicate = false;
            for (auto& local : hits) {
                if (overlaps(hit, local)) {
                    // 较强的外圈边缘可能逐渐把跟踪结果拉向底座。
                    // 允许较小的同心顶面边缘将结果拉回。
                    if (local.name == hit.name) {
                        if (local.rim.size.height > hit.rim.size.height * 1.10f)
                            local = hit;
                        else
                            local.score = hit.score;
                    }
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate)
                hits.push_back(hit);
        }
    }
    if (raw)
        *raw = hits;
    smooth(hits, impl->tracks, clamp(dtSeconds, .001f, .5f));
    return hits;
}

// 重新检查边缘和内部颜色。仅靠位置预测
// 不能让已移走或被替换的物块继续出现在结果中。
vector<Hit> Detector::Impl::follow(const Mat& src, Point2f shift) const {
    vector<Hit> local;
    vector<float> diameters;
    for (const auto& track : tracks)
        if (!track.missed)
            diameters.push_back(track.measured.size.height);
    sort(diameters.begin(), diameters.end());
    for (const auto& track : tracks) {
        if (track.missed)
            continue;
        auto rim          = track.measured;
        const float limit = .35f * rim.size.height;
        if (shift != Point2f{})
            rim.center += shift;
        else
            rim.center += track.velocity * (limit / max(limit, float(norm(track.velocity))));
        if (!refine(src, rim, true))
            continue;
        if (diameters.size() >= 3 && rim.size.height > 1.15f * diameters[diameters.size() / 2])
            continue;
        if (norm(rim.center - track.filter.output.center - shift) >= .35 * rim.size.height)
            continue;
        if (!matchesTrack(profileFor(colors, track.name), src, rim))
            continue;
        Hit candidate{track.name, rim, track.score};
        for (const auto& hit : local)
            if (overlaps(hit, candidate))
                return {};
        local.push_back(candidate);
    }
    return local;
}

vector<Hit> Detector::Impl::run(const Mat& src, const vector<Track>& previous) const {
    if (src.empty() || src.type() != CV_8UC3)
        throw invalid_argument("Expected non-empty CV_8UC3 BGR image");
    Mat a, hsv, v;
    double scale = min(1., 1280. / max(src.cols, src.rows));
    resize(src, a, {}, scale, scale);
    GaussianBlur(a, a, {5, 5}, 1.1);
    cvtColor(a, hsv, COLOR_BGR2HSV);
    extractChannel(hsv, v, 2);
    // 各颜色独立使用缓冲区，并行处理结束后按颜色组顺序合并。
    vector<vector<Hit>> buckets(colors.size());
    parallel_for_(Range(0, static_cast<int>(colors.size())), [&](const Range& r) {
        for (int i = r.start; i < r.end; ++i)
            scanColor(colors[i], src, a, hsv, v, scale, previous, buckets[i]);
    });
    vector<Hit> hits;
    for (auto& bucket : buckets)
        hits.insert(
            hits.end(), make_move_iterator(bucket.begin()), make_move_iterator(bucket.end()));
    sort(hits.begin(), hits.end(), [](auto& x, auto& y) { return x.score > y.score; });
    vector<Hit> result;
    for (auto& x : hits) {
        x.rim.center = (x.rim.center + Point2f(.5, .5)) * (1 / scale) - Point2f(.5, .5);
        x.rim.size.width /= scale;
        x.rim.size.height /= scale;
        bool dup = false;
        for (const auto& y : result)
            if (overlaps(x, y))
                dup = true;
        if (!dup)
            result.push_back(x);
    }
    // 多数物块尺寸一致时，优先选择合理的内圈边缘。
    if (result.size() >= 3) {
        vector<float> sizes;
        set<string> names;
        for (const auto& hit : result) {
            sizes.push_back(hit.rim.size.height);
            names.insert(hit.name);
        }
        sort(sizes.begin(), sizes.end());
        const float typical = sizes[sizes.size() / 2];
        if (names.size() >= 3) {
            for (auto& hit : result) {
                if (hit.rim.size.height < 1.17f * typical)
                    continue;
                for (const auto& candidate : hits) {
                    const float ratio = candidate.rim.size.height / typical;
                    if (candidate.name != hit.name || ratio < .86f || ratio > 1.15f)
                        continue;
                    auto center = candidate.rim.center;
                    if (norm(center - hit.rim.center) > .4 * typical)
                        continue;
                    hit = candidate;
                    break;
                }
            }
        }
    }
    verifyAppearance(colors, src, result);
    // 比赛物块的实际直径相同。至少有三种颜色支持尺寸估计时，
    // 才剔除单独出现的尺寸异常候选。
    if (result.size() >= 3) {
        vector<float> sizes;
        for (const auto& hit : result)
            sizes.push_back(hit.rim.size.height);
        sort(sizes.begin(), sizes.end());
        const float median = sizes[sizes.size() / 2];
        auto plausible     = [median](const Hit& hit) {
            return hit.rim.size.height >= .75f * median && hit.rim.size.height <= 1.28f * median;
        };
        set<string> support;
        for (const auto& hit : result)
            if (plausible(hit))
                support.insert(hit.name);
        if (support.size() >= 3)
            result.erase(
                remove_if(
                    result.begin(), result.end(), [&](const Hit& hit) { return !plausible(hit); }),
                result.end());
    }
    for (auto& x : result)
        refine(src, x.rim, false);
    return result;
}

} // namespace nailong
