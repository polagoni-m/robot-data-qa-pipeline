// ROS 2 node: sensor_msgs/Image -> ONNX Runtime (C++) DINOv2 detector -> vision_msgs/Detection2DArray.
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "rdqa_vfm_detector/detector.hpp"

namespace rdqa_vfm
{

class DetectorNode : public rclcpp::Node
{
public:
  explicit DetectorNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
  : Node("vfm_detector", options)
  {
    const auto model = declare_parameter<std::string>("model_path", "");
    score_thr_ = static_cast<float>(declare_parameter<double>("score_threshold", 0.3));
    nms_iou_ = static_cast<float>(declare_parameter<double>("nms_iou", 0.5));
    max_det_ = static_cast<int>(declare_parameter<int>("max_detections", 100));
    const int threads = static_cast<int>(declare_parameter<int>("intra_op_threads", 2));
    stats_path_ = declare_parameter<std::string>("stats_path", "");
    if (model.empty()) {
      throw std::runtime_error("parameter model_path is required");
    }
    det_ = std::make_unique<OrtDetector>(model, threads);
    input_.resize(3 * static_cast<size_t>(det_->input_h()) * det_->input_w());
    pub_ = create_publisher<vision_msgs::msg::Detection2DArray>("detections", 10);
    sub_ = create_subscription<sensor_msgs::msg::Image>(
      "image", 10, [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {on_image(*msg);});
    RCLCPP_INFO(
      get_logger(), "loaded %s: input %dx%d, %d classes, grid %dx%d, %d threads", model.c_str(),
      det_->input_h(), det_->input_w(), det_->num_classes(), det_->grid_h(), det_->grid_w(), threads);
  }

  ~DetectorNode() override
  {
    if (stats_path_.empty() || latencies_ms_.empty()) {return;}
    std::vector<double> v = latencies_ms_;
    std::sort(v.begin(), v.end());
    auto q = [&v](double p) {return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))];};
    double mean = 0;
    for (double x : v) {mean += x;}
    mean /= v.size();
    std::ofstream f(stats_path_);
    f << "{\"frames\": " << v.size() << ", \"callback_ms_p50\": " << q(0.5) << ", \"callback_ms_p95\": " << q(0.95)
      << ", \"callback_ms_mean\": " << mean << ", \"infer_ms_p50\": " << median(infer_ms_) << "}\n";
  }

private:
  static double median(std::vector<double> v)
  {
    if (v.empty()) {return 0.0;}
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  }

  void on_image(const sensor_msgs::msg::Image & msg)
  {
    const auto t0 = std::chrono::steady_clock::now();
    const bool bgr = msg.encoding == "bgr8";
    if (!bgr && msg.encoding != "rgb8") {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "unsupported encoding %s", msg.encoding.c_str());
      return;
    }
    const size_t min_step = 3 * static_cast<size_t>(msg.width);
    if (msg.width == 0 || msg.height == 0 || msg.step < min_step ||
      msg.data.size() < static_cast<size_t>(msg.step) * msg.height)
    {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "malformed image %ux%u step %u with %zu bytes, dropped", msg.width,
        msg.height, msg.step, msg.data.size());
      return;
    }
    const float scale = preprocess(
      msg.data.data(), static_cast<int>(msg.height), static_cast<int>(msg.width), static_cast<int>(msg.step), bgr,
      det_->input_h(), det_->input_w(), input_.data());
    const auto t1 = std::chrono::steady_clock::now();
    det_->infer(input_.data(), 1, heat_, boxes_);
    const auto t2 = std::chrono::steady_clock::now();
    const auto dets = postprocess(
      heat_.data(), boxes_.data(), det_->num_classes(), det_->grid_h(), det_->grid_w(), score_thr_, nms_iou_,
      max_det_, scale, static_cast<int>(msg.width), static_cast<int>(msg.height));
    vision_msgs::msg::Detection2DArray out;
    out.header = msg.header;
    out.detections.reserve(dets.size());
    for (const auto & d : dets) {
      vision_msgs::msg::Detection2D m;
      m.header = msg.header;
      m.bbox.center.position.x = 0.5 * (d.x1 + d.x2);
      m.bbox.center.position.y = 0.5 * (d.y1 + d.y2);
      m.bbox.size_x = d.x2 - d.x1;
      m.bbox.size_y = d.y2 - d.y1;
      vision_msgs::msg::ObjectHypothesisWithPose h;
      h.hypothesis.class_id = det_->classes()[d.cls];
      h.hypothesis.score = d.score;
      m.results.push_back(h);
      out.detections.push_back(m);
    }
    pub_->publish(out);
    const auto t3 = std::chrono::steady_clock::now();
    latencies_ms_.push_back(std::chrono::duration<double, std::milli>(t3 - t0).count());
    infer_ms_.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
    if (latencies_ms_.size() % 50 == 0) {
      RCLCPP_INFO(
        get_logger(), "%zu frames, callback median %.1f ms (inference median %.1f ms)", latencies_ms_.size(),
        median(latencies_ms_), median(infer_ms_));
    }
  }

  std::unique_ptr<OrtDetector> det_;
  std::vector<float> input_, heat_, boxes_;
  std::vector<double> latencies_ms_, infer_ms_;
  float score_thr_{0.3f}, nms_iou_{0.5f};
  int max_det_{100};
  std::string stats_path_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;
};

}  // namespace rdqa_vfm

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int rc = 0;
  try {
    auto node = std::make_shared<rdqa_vfm::DetectorNode>();
    rclcpp::spin(node);
  } catch (const std::exception & e) {
    RCLCPP_FATAL(rclcpp::get_logger("vfm_detector"), "%s", e.what());
    rc = 1;
  }
  rclcpp::shutdown();
  return rc;
}
