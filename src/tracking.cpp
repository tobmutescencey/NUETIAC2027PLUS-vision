#include "internal.hpp"
#include <algorithm>
#include <opencv2/imgproc.hpp>
using namespace cv;
using namespace std;
namespace nailong {
Point2f estimateShift(const vector<Hit>& now, const vector<Track>& previous) {
    // 使用相邻帧的原始位置，避免滤波延迟触发共同运动判断。
    vector<Point2f> steps;
    for (const auto& track : previous) {
        if (track.missed)
            continue;
        const Hit* candidate = nullptr;
        for (const auto& x : now) {
            if (track.name != x.name
                || norm(track.filter.last - x.rim.center) >= .85 * x.rim.size.height
                || abs(track.measured.size.height - x.rim.size.height) > .16 * x.rim.size.height)
                continue;
            if (candidate) {
                candidate = nullptr;
                break;
            }
            candidate = &x;
        }
        if (candidate)
            steps.push_back(candidate->rim.center - track.filter.last);
    }
    return commonMotion(steps);
}

void smooth(vector<Hit>& now, vector<Track>& previous, float dt) {
    const auto shift = estimateShift(now, previous);
    vector<Track> next;
    for (auto& x : now) {
        double best = .35 * x.rim.size.height;
        auto match  = previous.end();
        for (auto i = previous.begin(); i != previous.end(); ++i) {
            if (i->name != x.name)
                continue;
            double distance = norm(i->filter.output.center + shift - x.rim.center);
            if (distance < best) {
                best  = distance;
                match = i;
            }
        }
        if (match == previous.end()) {
            next.emplace_back(x);
        } else {
            auto step       = x.rim.center - match->measured.center;
            match->velocity = match->missed ? Point2f{} : .55f * step + .45f * match->velocity;
            match->measured = x.rim;
            match->score    = x.score;
            x.rim           = match->filter.update(x.rim, shift, dt);
            match->missed   = 0;
            next.push_back(*match);
            previous.erase(match);
        }
    }
    // 短暂漏检时保留轨迹状态，但不输出当前未检出的目标。
    for (auto& track : previous)
        if (++track.missed <= 2)
            next.push_back(track);
    previous = move(next);
    sort(now.begin(), now.end(), [](const Hit& a, const Hit& b) {
        if (a.name != b.name)
            return a.name < b.name;
        return a.rim.center.x < b.rim.center.x;
    });
}

} // namespace nailong
