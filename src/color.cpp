#include "color.hpp"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>

using namespace cv;
using namespace std;
namespace nailong {
Mat colorMask(const ColorProfile& profile, const Mat& hsv) {
    Mat mask, band;
    for (const auto& c : profile.ranges) {
        inRange(hsv, Scalar(c.h, c.s, c.v), Scalar(c.h > c.H ? 179 : c.H, c.S, c.V), band);
        if (c.h > c.H) {
            Mat low;
            inRange(hsv, Scalar(0, c.s, c.v), Scalar(c.H, c.S, c.V), low);
            band |= low;
        }
        if (mask.empty())
            mask = std::move(band);
        else
            mask |= band;
    }
    return mask;
}

const ColorProfile& profileFor(const Profiles& profiles, const string& name) {
    auto it =
        find_if(profiles.begin(), profiles.end(), [&](const auto& p) { return p.name == name; });
    if (it == profiles.end())
        throw invalid_argument("Unknown color profile: " + name);
    return *it;
}

namespace {
// 旧七列文件只在加载时按名称补齐策略。显式配置与检测流程均不依赖特定名称。
void applyLegacyDefaults(Profiles& profiles) {
    const bool hasDark =
        any_of(profiles.begin(), profiles.end(), [](const auto& p) { return p.name == "black"; });
    for (auto& p : profiles) {
        p.scanStart = 255;
        for (const auto& range : p.ranges)
            p.scanStart = min(p.scanStart, range.v);
        if (all_of(p.ranges.begin(), p.ranges.end(), [](const auto& r) { return r.V <= 110; }))
            p.lowEdges = 36;
        if (p.name == "black") {
            p.geometry   = Geometry::Dark;
            p.morphology = Morphology::Open;
            p.disk       = DiskSearch::Both;
            p.appearance = Appearance::Reflective;
            p.lowStep    = 5;
        } else if (p.name == "light_blue") {
            p.appearance = Appearance::Blue;
            if (hasDark)
                p.reflectionTarget = "black";
        }
    }
}

int number(const string& value, int minimum, int maximum = 255) {
    int n;
    const auto end    = value.data() + value.size();
    const auto parsed = from_chars(value.data(), end, n);
    if (parsed.ec != errc{} || parsed.ptr != end || n < minimum || n > maximum)
        throw invalid_argument("Invalid scan parameter: " + value);
    return n;
}

void readOptions(ColorProfile& p, istream& row) {
    set<string> seen;
    string option;
    while (row >> option) {
        const auto eq    = option.find('=');
        const string key = option.substr(0, eq);
        if (eq == string::npos || eq + 1 == option.size() || !seen.insert(key).second)
            throw invalid_argument("Invalid or duplicate option: " + option);
        const auto value = option.substr(eq + 1);
        if (key == "start")
            p.scanStart = number(value, 0);
        else if (key == "low_step")
            p.lowStep = number(value, 1);
        else if (key == "step")
            p.step = number(value, 1);
        else if (key == "low_edges")
            p.lowEdges = number(value, 1, 48);
        else if (option == "morph=open")
            p.morphology = Morphology::Open;
        else if (option == "morph=close")
            p.morphology = Morphology::Close;
        else if (option == "geometry=dark")
            p.geometry = Geometry::Dark;
        else if (option == "geometry=standard")
            p.geometry = Geometry::Standard;
        else if (option == "disk=none")
            p.disk = DiskSearch::None;
        else if (option == "disk=bright")
            p.disk = DiskSearch::Bright;
        else if (option == "disk=dark")
            p.disk = DiskSearch::Dark;
        else if (option == "disk=both")
            p.disk = DiskSearch::Both;
        else if (option == "appearance=hsv")
            p.appearance = Appearance::HSV;
        else if (option == "appearance=blue")
            p.appearance = Appearance::Blue;
        else if (option == "appearance=reflective")
            p.appearance = Appearance::Reflective;
        else if (key == "reflection")
            p.reflectionTarget = value;
        else
            throw invalid_argument("Unknown option: " + option);
    }
    if (!seen.count("start"))
        throw invalid_argument("Missing start for " + p.name);
}
} // namespace

Profiles readProfiles(istream& input) {
    Profiles profiles;
    bool explicitProfiles = false;
    set<string> configured;
    string line;
    int lineNumber = 0;
    while (getline(input, line)) {
        ++lineNumber;
        istringstream row(line.substr(0, line.find('#')));
        string name;
        if (!(row >> name))
            continue;
        try {
            if (name == "@profiles") {
                string version, extra;
                if (explicitProfiles || !profiles.empty() || !(row >> version) || version != "1"
                    || row >> extra)
                    throw invalid_argument("Expected @profiles 1 before all colors");
                explicitProfiles = true;
                continue;
            }
            const bool options = name == "@profile";
            if (options && (!explicitProfiles || !(row >> name)))
                throw invalid_argument("Expected @profiles 1 and a profile name");
            auto it = find_if(
                profiles.begin(), profiles.end(), [&](const auto& p) { return p.name == name; });
            if (options) {
                if (it == profiles.end() || !configured.insert(name).second)
                    throw invalid_argument("Unknown or duplicate profile: " + name);
                readOptions(*it, row);
                continue;
            }
            HSVRange r;
            string extra;
            if (!(row >> r.h >> r.H >> r.s >> r.S >> r.v >> r.V) || min(r.h, r.H) < 0
                || max(r.h, r.H) > 179 || r.s < 0 || r.s > r.S || r.S > 255 || r.v < 0 || r.v > r.V
                || r.V > 255 || (explicitProfiles && row >> extra))
                throw invalid_argument("Invalid HSV range for " + name);
            if (it == profiles.end()) {
                profiles.emplace_back();
                it       = prev(profiles.end());
                it->name = name;
            }
            it->ranges.push_back(r);
        } catch (const invalid_argument& e) {
            throw invalid_argument("Line " + to_string(lineNumber) + ": " + e.what());
        }
    }
    if (input.bad() || profiles.empty())
        throw invalid_argument("Unreadable or empty color configuration");
    if (!explicitProfiles)
        applyLegacyDefaults(profiles);
    for (const auto& p : profiles) {
        if (explicitProfiles && !configured.count(p.name))
            throw invalid_argument("Missing @profile for " + p.name);
        if (none_of(p.ranges.begin(), p.ranges.end(), [&](const auto& r) {
                return r.V >= p.scanStart;
            }))
            throw invalid_argument("Scan start exceeds Vmax for " + p.name);
        if (!p.reflectionTarget.empty()
            && (p.appearance != Appearance::Blue || p.name == p.reflectionTarget
                || profileFor(profiles, p.reflectionTarget).appearance != Appearance::Reflective))
            throw invalid_argument("Invalid reflection target for " + p.name);
    }
    stable_partition(profiles.begin(), profiles.end(), [](const auto& p) {
        return p.geometry == Geometry::Dark;
    });
    return profiles;
}

Profiles loadProfiles(const string& path) {
    ifstream file(path);
    if (!file)
        throw invalid_argument("Cannot open color configuration: " + path);
    return readProfiles(file);
}
} // namespace nailong
