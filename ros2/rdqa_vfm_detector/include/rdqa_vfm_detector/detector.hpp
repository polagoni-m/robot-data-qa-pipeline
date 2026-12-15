// ONNX Runtime (C++ API) wrapper for the exported DINOv2 detector, plus the same pre- and
// post-processing as rdqa.vfm.dinodet (Python): zero-pad / downscale, 3x3 peak picking,
// score threshold, per-class NMS.
#pragma once

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rdqa_vfm
{

struct Detection
{
  int cls;
  float score;
  float x1, y1, x2, y2;
};

// HWC uint8 image (RGB, or BGR if bgr=true; row stride `step` bytes) -> CHW float [0,1] in `out`
// (size 3*H*W), downscaled with bilinear interpolation only if larger than H x W, zero-padded at the
// bottom/right. Returns the scale applied (<= 1).
float preprocess(const uint8_t * data, int h, int w, int step, bool bgr, int H, int W, float * out);

// One image: heat [nc, gh, gw], boxes [4, gh, gw] (x1 y1 x2 y2 in input pixels).
std::vector<Detection> postprocess(
  const float * heat, const float * boxes, int nc, int gh, int gw, float score_thr, float nms_iou,
  int max_det, float scale, int img_w, int img_h);

float box_iou(const Detection & a, const Detection & b);

class OrtDetector
{
public:
  explicit OrtDetector(const std::string & model_path, int intra_op_threads = 0);

  int input_h() const {return input_h_;}
  int input_w() const {return input_w_;}
  int num_classes() const {return num_classes_;}
  int grid_h() const {return grid_h_;}
  int grid_w() const {return grid_w_;}
  const std::vector<std::string> & classes() const {return classes_;}

  // x: [batch, 3, H, W] float. Outputs are resized to [batch, nc, gh, gw] and [batch, 4, gh, gw].
  void infer(const float * x, int batch, std::vector<float> & heat, std::vector<float> & boxes);

private:
  Ort::Env env_;
  Ort::SessionOptions opts_;
  std::unique_ptr<Ort::Session> session_;
  Ort::MemoryInfo mem_;
  int input_h_{0}, input_w_{0}, num_classes_{0}, grid_h_{0}, grid_w_{0};
  std::vector<std::string> classes_;
};

}  // namespace rdqa_vfm
