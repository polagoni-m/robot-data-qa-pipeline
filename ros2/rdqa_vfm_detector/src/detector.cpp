#include "rdqa_vfm_detector/detector.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace rdqa_vfm
{

float preprocess(const uint8_t * data, int h, int w, int step, bool bgr, int H, int W, float * out)
{
  const float s = std::min({1.0f, static_cast<float>(H) / h, static_cast<float>(W) / w});
  cv::Mat src(h, w, CV_8UC3, const_cast<uint8_t *>(data), static_cast<size_t>(step));
  cv::Mat img = src;
  if (s < 1.0f) {
    // same rounding as the Python side: max(1, round(w * s))
    const int nw = std::max(1, static_cast<int>(std::lround(w * s)));
    const int nh = std::max(1, static_cast<int>(std::lround(h * s)));
    cv::resize(src, img, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
  }
  std::fill(out, out + 3 * static_cast<size_t>(H) * W, 0.0f);
  const int ih = std::min(img.rows, H), iw = std::min(img.cols, W);
  for (int y = 0; y < ih; ++y) {
    const uint8_t * row = img.ptr<uint8_t>(y);
    for (int x = 0; x < iw; ++x) {
      for (int c = 0; c < 3; ++c) {
        const int sc = bgr ? 2 - c : c;
        out[(static_cast<size_t>(c) * H + y) * W + x] = row[3 * x + sc] / 255.0f;
      }
    }
  }
  return s;
}

float box_iou(const Detection & a, const Detection & b)
{
  const float x1 = std::max(a.x1, b.x1), y1 = std::max(a.y1, b.y1);
  const float x2 = std::min(a.x2, b.x2), y2 = std::min(a.y2, b.y2);
  const float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
  const float aa = (a.x2 - a.x1) * (a.y2 - a.y1), ab = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / std::max(aa + ab - inter, 1e-9f);
}

std::vector<Detection> postprocess(
  const float * heat, const float * boxes, int nc, int gh, int gw, float score_thr, float nms_iou,
  int max_det, float scale, int img_w, int img_h)
{
  const size_t plane = static_cast<size_t>(gh) * gw;
  std::vector<std::vector<Detection>> per_class(nc);
  for (int c = 0; c < nc; ++c) {
    const float * hc = heat + c * plane;
    for (int i = 0; i < gh; ++i) {
      for (int j = 0; j < gw; ++j) {
        const float v = hc[i * gw + j];
        float m = -std::numeric_limits<float>::infinity();
        for (int di = -1; di <= 1; ++di) {
          for (int dj = -1; dj <= 1; ++dj) {
            const int ii = i + di, jj = j + dj;
            if (ii >= 0 && ii < gh && jj >= 0 && jj < gw) {m = std::max(m, hc[ii * gw + jj]);}
          }
        }
        if (v < m || !(v > score_thr)) {continue;}
        const size_t k = static_cast<size_t>(i) * gw + j;
        Detection d{c, v, boxes[k] / scale, boxes[plane + k] / scale, boxes[2 * plane + k] / scale,
          boxes[3 * plane + k] / scale};
        if (img_w > 0 && img_h > 0) {
          d.x1 = std::clamp(d.x1, 0.0f, static_cast<float>(img_w));
          d.x2 = std::clamp(d.x2, 0.0f, static_cast<float>(img_w));
          d.y1 = std::clamp(d.y1, 0.0f, static_cast<float>(img_h));
          d.y2 = std::clamp(d.y2, 0.0f, static_cast<float>(img_h));
        }
        per_class[c].push_back(d);
      }
    }
  }
  std::vector<Detection> out;
  for (auto & cand : per_class) {
    std::stable_sort(cand.begin(), cand.end(), [](const Detection & a, const Detection & b) {
        return a.score > b.score;
      });
    std::vector<bool> removed(cand.size(), false);
    for (size_t a = 0; a < cand.size(); ++a) {
      if (removed[a]) {continue;}
      out.push_back(cand[a]);
      for (size_t b = a + 1; b < cand.size(); ++b) {
        if (!removed[b] && box_iou(cand[a], cand[b]) >= nms_iou) {removed[b] = true;}
      }
    }
  }
  std::stable_sort(out.begin(), out.end(), [](const Detection & a, const Detection & b) {
      return a.score > b.score;
    });
  if (static_cast<int>(out.size()) > max_det) {out.resize(max_det);}
  return out;
}

OrtDetector::OrtDetector(const std::string & model_path, int intra_op_threads)
: env_(ORT_LOGGING_LEVEL_WARNING, "rdqa_vfm"),
  mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
{
  if (intra_op_threads > 0) {opts_.SetIntraOpNumThreads(intra_op_threads);}
  opts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), opts_);
  auto in_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  auto heat_shape = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  if (in_shape.size() != 4 || heat_shape.size() != 4) {throw std::runtime_error("unexpected model I/O rank");}
  input_h_ = static_cast<int>(in_shape[2]);
  input_w_ = static_cast<int>(in_shape[3]);
  num_classes_ = static_cast<int>(heat_shape[1]);
  grid_h_ = static_cast<int>(heat_shape[2]);
  grid_w_ = static_cast<int>(heat_shape[3]);
  Ort::AllocatorWithDefaultOptions alloc;
  auto meta = session_->GetModelMetadata();
  auto cls = meta.LookupCustomMetadataMapAllocated("classes", alloc);
  if (cls) {
    std::stringstream ss(cls.get());
    std::string item;
    while (std::getline(ss, item, ',')) {classes_.push_back(item);}
  }
  while (static_cast<int>(classes_.size()) < num_classes_) {
    classes_.push_back(std::to_string(classes_.size()));
  }
}

void OrtDetector::infer(const float * x, int batch, std::vector<float> & heat, std::vector<float> & boxes)
{
  std::array<int64_t, 4> shape{batch, 3, input_h_, input_w_};
  const size_t n = static_cast<size_t>(batch) * 3 * input_h_ * input_w_;
  Ort::Value input = Ort::Value::CreateTensor<float>(
    mem_, const_cast<float *>(x), n, shape.data(), shape.size());
  const char * in_names[] = {"images"};
  const char * out_names[] = {"heat", "boxes"};
  auto outs = session_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 2);
  const size_t plane = static_cast<size_t>(grid_h_) * grid_w_;
  const float * h = outs[0].GetTensorData<float>();
  const float * b = outs[1].GetTensorData<float>();
  heat.assign(h, h + batch * num_classes_ * plane);
  boxes.assign(b, b + batch * 4 * plane);
}

}  // namespace rdqa_vfm
