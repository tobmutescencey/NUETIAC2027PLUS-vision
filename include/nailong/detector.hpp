#pragma once
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace nailong {
struct Hit {
    std::string name;
    cv::RotatedRect rim; // 原图像素坐标。控制时使用 rim.center。
    float score;         // 最近一次检测得分，不代表概率。
};

// 每个摄像头使用一个实例。按时间顺序传入非空的 CV_8UC3 BGR 图像。
class Detector {
public:
    explicit Detector(const std::string& config = "colors.txt");
    ~Detector();
    // 独立处理单张图像，不跟踪目标，也不改变状态。
    std::vector<Hit> detect(const cv::Mat& bgr) const;
    // 传入两帧采集时刻之间的秒数。
    // 用于连续视频。可选参数 raw 接收滤波前的检测结果。
    std::vector<Hit>
        update(const cv::Mat& bgr, std::vector<Hit>* raw = nullptr, float dtSeconds = 1.f / 30);
    // 每隔 N 帧强制全图搜索。设为 1 时关闭局部跟踪。
    void setSearchInterval(int frames);
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace nailong
