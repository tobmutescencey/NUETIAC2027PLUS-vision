#include "nailong/detector.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <thread>
using namespace cv;
using namespace std;
using nailong::Detector;
using nailong::Hit;
using Clock = chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return chrono::duration<double, milli>(Clock::now() - t).count();
}

void report(uint64_t frame, const Mat& image, double ms, const vector<Hit>& hits) {
    cout << frame << " " << image.cols << " " << image.rows << " " << ms << " " << hits.size();
    for (auto& x : hits)
        cout << " " << x.name << " " << x.rim.center.x << " " << x.rim.center.y;
    cout << endl;
}

int setting(const char* name, int fallback, int low, int high) {
    const char* value = getenv(name);
    if (!value)
        return fallback;
    size_t end;
    int number = stoi(value, &end);
    if (value[end] || number < low || number > high)
        throw invalid_argument(name);
    return number;
}

void preview(Mat image, const vector<Hit>& hits, int width) {
    float scale = min(1.f, float(width) / image.cols);
    resize(image, image, {}, scale, scale);
    for (const auto& hit : hits) {
        Point original = hit.rim.center;
        Point center   = hit.rim.center * scale;
        ellipse(
            image, RotatedRect(center, hit.rim.size * scale, hit.rim.angle), Scalar(0, 255, 255), 2,
            LINE_AA);
        drawMarker(image, center, Scalar(255, 0, 255), MARKER_CROSS, 18, 2);
        string label = hit.name + " (" + to_string(original.x) + "," + to_string(original.y) + ")";
        Point origin(max(0, min(center.x - 50, image.cols - 190)), max(18, center.y - 16));
        putText(image, label, origin, FONT_HERSHEY_SIMPLEX, .48, Scalar::all(0), 3, LINE_AA);
        putText(image, label, origin, FONT_HERSHEY_SIMPLEX, .48, Scalar::all(255), 1, LINE_AA);
    }
    static thread_local vector<uchar> jpeg;
    imencode(".jpg", image, jpeg, {IMWRITE_JPEG_QUALITY, 80});
    cout << "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " << jpeg.size() << "\r\n\r\n";
    cout.write(reinterpret_cast<const char*>(jpeg.data()), jpeg.size());
    cout << "\r\n" << flush;
}

int live(Detector& detector, int device, bool stream = false) {
    int height = setting("VISION_HEIGHT", 1080, 720, 1080);
    if (height != 720 && height != 1080)
        throw invalid_argument("VISION_HEIGHT must be 720 or 1080");
    int width        = setting("VISION_PREVIEW_WIDTH", 960, 320, 1920);
    int fps          = setting("VISION_PREVIEW_FPS", 15, 1, 30);
    auto nextPreview = Clock::now();
    VideoCapture camera(device, CAP_V4L2);
    if (!camera.isOpened())
        return 2;
    camera.set(CAP_PROP_FOURCC, VideoWriter::fourcc('M', 'J', 'P', 'G'));
    camera.set(CAP_PROP_FRAME_WIDTH, height * 16 / 9);
    camera.set(CAP_PROP_FRAME_HEIGHT, height);
    camera.set(CAP_PROP_FPS, 30);
    if (!camera.set(CAP_PROP_BUFFERSIZE, 2))
        cerr << "Driver rejected buffer size 2\n";
    mutex lock;
    condition_variable ready;
    Mat latest;
    uint64_t sequence = 0, seen = 0;
    bool done = false;
    Clock::time_point stamp;
    thread reader([&] {
        Mat frame;
        for (;;) {
            if (!camera.read(frame))
                break;
            lock_guard<mutex> guard(lock);
            swap(latest, frame);
            stamp = Clock::now();
            ++sequence;
            ready.notify_one();
        }
        lock_guard<mutex> guard(lock);
        done = true;
        ready.notify_one();
    });
    const bool debug = !stream && getenv("VISION_RAW");
    vector<Hit> raw;
    Mat frame;
    auto last = Clock::now();
    for (;;) {
        unique_lock<mutex> guard(lock);
        ready.wait(guard, [&] { return done || sequence != seen; });
        if (sequence == seen)
            break;
        swap(frame, latest);
        auto start = stamp;
        seen       = sequence;
        guard.unlock();
        if (start - last > chrono::milliseconds(120))
            detector.reset();
        const float dt = chrono::duration<float>(start - last).count();
        last           = start;
        auto hits      = detector.update(frame, debug ? &raw : nullptr, dt > 0 ? dt : 1.f / 30);
        if (stream) {
            if (start >= nextPreview) {
                const auto period = chrono::microseconds(1000000 / fps);
                nextPreview += period;
                if (nextPreview <= start)
                    nextPreview = start + period;
                preview(frame, hits, width);
            }
            continue;
        }
        report(seen, frame, elapsed(start), hits);
        if (debug)
            report(seen, frame, -1, raw);
    }
    reader.join();
    cerr << "Camera stream ended\n";
    return 2;
}

int main(int argc, char** argv) try {
    setNumThreads(3);
    Detector detector;
    if (const auto* interval = getenv("VISION_SEARCH_INTERVAL"))
        detector.setSearchInterval(stoi(interval));
    if (argc < 2) {
        cerr << "Run from directory containing colors.txt: vision IMAGE... | "
                "--camera ID | --preview ID | --bench IMAGE | --replay IMAGE...\n";
        return 1;
    }
    if (string(argv[1]) == "--preview")
        return live(detector, argc > 2 ? stoi(argv[2]) : 0, true);
    if (string(argv[1]) == "--camera")
        return live(detector, argc > 2 ? stoi(argv[2]) : 0);
    bool bench        = string(argv[1]) == "--bench";
    const bool replay = string(argv[1]) == "--replay";
    if ((bench || replay) && argc < 3)
        return 1;
    for (int i = (bench || replay) ? 2 : 1; i < argc; i++) {
        Mat a = imread(argv[i]);
        if (a.empty())
            return 1;
        if (bench) {
            if (a.rows > a.cols)
                rotate(a, a, ROTATE_90_CLOCKWISE);
            resize(a, a, {640, 480}, 0, 0, INTER_AREA);
        }
        if (replay) {
            const bool debug = getenv("VISION_RAW");
            vector<Hit> raw;
            auto start = Clock::now();
            auto hits  = detector.update(a, debug ? &raw : nullptr);
            report(i - 1, a, elapsed(start), hits);
            if (debug)
                report(i - 1, a, -1, raw);
            continue;
        }
        vector<double> times;
        vector<Hit> hits;
        for (int j = 0; j < (bench ? 51 : 1); j++) {
            auto start = Clock::now();
            hits       = detector.detect(a);
            if (j || !bench)
                times.push_back(elapsed(start));
        }
        sort(times.begin(), times.end());
        if (bench)
            cerr << "p95_ms " << times[47] << endl;
        report(i - (bench ? 1 : 0), a, times[times.size() / 2], hits);
    }
} catch (const std::exception& e) {
    cerr << e.what() << endl;
    return 1;
}
