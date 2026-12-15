#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "rdqa_vfm_detector/detector.hpp"

using rdqa_vfm::Detection;

namespace
{

template<typename T>
std::vector<T> read_bin(const std::string & path)
{
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  EXPECT_TRUE(f.good()) << path;
  const auto size = static_cast<size_t>(f.tellg());
  std::vector<T> v(size / sizeof(T));
  f.seekg(0);
  f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(size));
  return v;
}

const std::string fixture(const std::string & name) {return std::string(FIXTURE_DIR) + "/" + name;}

}  // namespace

TEST(Preprocess, PadsBottomRightAndScalesTo01)
{
  const std::vector<uint8_t> img{255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30, 40, 50, 60, 70, 80, 90};  // 2x3 RGB
  std::vector<float> out(3 * 4 * 5, -1.0f);
  EXPECT_FLOAT_EQ(rdqa_vfm::preprocess(img.data(), 2, 3, 9, false, 4, 5, out.data()), 1.0f);
  EXPECT_FLOAT_EQ(out[0], 1.0f);  // R(0,0)
  EXPECT_FLOAT_EQ(out[1 * 20 + 1], 1.0f);  // G(0,1)
  EXPECT_FLOAT_EQ(out[2 * 20 + 2], 1.0f);  // B(0,2)
  EXPECT_FLOAT_EQ(out[0 * 20 + 5], 10.0f / 255.0f);  // R(1,0)
  EXPECT_FLOAT_EQ(out[0 * 20 + 3], 0.0f);  // padding column
  EXPECT_FLOAT_EQ(out[0 * 20 + 15], 0.0f);  // padding row
}

TEST(Preprocess, SwapsBgrAndDownscalesLargeImages)
{
  std::vector<uint8_t> img(8 * 10 * 3, 0);
  for (size_t i = 0; i < img.size(); i += 3) {img[i] = 200;}  // BGR: blue channel
  std::vector<float> out(3 * 4 * 6);
  const float s = rdqa_vfm::preprocess(img.data(), 8, 10, 30, true, 4, 6, out.data());
  EXPECT_FLOAT_EQ(s, 0.5f);
  EXPECT_NEAR(out[2 * 24 + 0], 200.0f / 255.0f, 1e-6);  // ends up in the B plane
  EXPECT_FLOAT_EQ(out[0], 0.0f);
  EXPECT_FLOAT_EQ(out[2 * 24 + 5], 0.0f);  // 10 * 0.5 = 5 columns, column 5 is padding
}

TEST(Postprocess, PeaksThresholdNmsAndScale)
{
  // 1 class, 3x3 grid: peak 0.9 at (1,1), 0.8 at (1,2) is not a local max, 0.5 at (0,0) is suppressed by NMS
  const int gh = 3, gw = 3;
  std::vector<float> heat(gh * gw, 0.0f), boxes(4 * gh * gw, 0.0f);
  heat[4] = 0.9f;
  heat[5] = 0.8f;
  heat[0] = 0.5f;
  auto set_box = [&](int k, float x1, float y1, float x2, float y2) {
      boxes[k] = x1;
      boxes[9 + k] = y1;
      boxes[18 + k] = x2;
      boxes[27 + k] = y2;
    };
  set_box(4, 10, 10, 30, 30);
  set_box(0, 12, 12, 30, 30);
  auto d = rdqa_vfm::postprocess(heat.data(), boxes.data(), 1, gh, gw, 0.3f, 0.5f, 100, 0.5f, 100, 100);
  ASSERT_EQ(d.size(), 1u);
  EXPECT_FLOAT_EQ(d[0].score, 0.9f);
  EXPECT_FLOAT_EQ(d[0].x1, 20.0f);  // divided by scale 0.5
  EXPECT_FLOAT_EQ(d[0].x2, 60.0f);
  d = rdqa_vfm::postprocess(heat.data(), boxes.data(), 1, gh, gw, 0.95f, 0.5f, 100, 1.0f, 0, 0);
  EXPECT_TRUE(d.empty());
}

TEST(Postprocess, BoxIou)
{
  Detection a{0, 1, 0, 0, 10, 10}, b{0, 1, 5, 0, 15, 10};
  EXPECT_NEAR(rdqa_vfm::box_iou(a, b), 50.0 / 150.0, 1e-6);
}

TEST(Fixture, PreprocessMatchesPython)
{
  const auto img = read_bin<uint8_t>(fixture("image_20x50.rgb"));
  const auto expected = read_bin<float>(fixture("input.bin"));
  ASSERT_EQ(img.size(), 20u * 50u * 3u);
  std::vector<float> out(3 * 28 * 56);
  rdqa_vfm::preprocess(img.data(), 20, 50, 150, false, 28, 56, out.data());
  ASSERT_EQ(out.size(), expected.size());
  for (size_t i = 0; i < out.size(); ++i) {ASSERT_NEAR(out[i], expected[i], 1e-7) << i;}
}

TEST(Fixture, OnnxRuntimeCppMatchesPyTorch)
{
  rdqa_vfm::OrtDetector det(fixture("tiny_detector.onnx"), 1);
  ASSERT_EQ(det.input_h(), 28);
  ASSERT_EQ(det.input_w(), 56);
  ASSERT_EQ(det.num_classes(), 3);
  ASSERT_EQ(det.classes().at(2), "cyclist");
  const auto x = read_bin<float>(fixture("input.bin"));
  const auto heat_ref = read_bin<float>(fixture("heat.bin"));
  const auto boxes_ref = read_bin<float>(fixture("boxes.bin"));
  std::vector<float> heat, boxes;
  det.infer(x.data(), 1, heat, boxes);
  ASSERT_EQ(heat.size(), heat_ref.size());
  ASSERT_EQ(boxes.size(), boxes_ref.size());
  // np.allclose-style rule as in the Python gate: |cpp - pytorch| <= atol + rtol * |pytorch|
  double max_abs = 0;
  auto check = [&max_abs](const std::vector<float> & got, const std::vector<float> & ref) {
      for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs(double(got[i]) - ref[i]);
        max_abs = std::max(max_abs, d);
        EXPECT_LE(d, 1e-4 + 1e-4 * std::fabs(ref[i])) << i;
      }
    };
  check(heat, heat_ref);
  check(boxes, boxes_ref);
  RecordProperty("max_abs_diff", std::to_string(max_abs));

  // full pipeline vs the Python post-processing of the PyTorch output (dets.txt)
  auto dets = rdqa_vfm::postprocess(heat.data(), boxes.data(), 3, det.grid_h(), det.grid_w(), 0.3f, 0.5f, 100,
      1.0f, 50, 20);
  std::ifstream f(fixture("dets.txt"));
  std::vector<Detection> expected;
  Detection e{};
  while (f >> e.cls >> e.score >> e.x1 >> e.y1 >> e.x2 >> e.y2) {expected.push_back(e);}
  ASSERT_EQ(dets.size(), expected.size());
  for (size_t i = 0; i < dets.size(); ++i) {
    EXPECT_EQ(dets[i].cls, expected[i].cls);
    EXPECT_NEAR(dets[i].score, expected[i].score, 1e-4);
    EXPECT_NEAR(dets[i].x1, expected[i].x1, 1e-3);
    EXPECT_NEAR(dets[i].y2, expected[i].y2, 1e-3);
  }

  // dynamic batch: two copies give the batch-1 result twice
  std::vector<float> x2(x);
  x2.insert(x2.end(), x.begin(), x.end());
  std::vector<float> heat2, boxes2;
  det.infer(x2.data(), 2, heat2, boxes2);
  ASSERT_EQ(heat2.size(), 2 * heat.size());
  for (size_t i = 0; i < heat.size(); ++i) {
    EXPECT_NEAR(heat2[i], heat[i], 1e-5);
    EXPECT_NEAR(heat2[heat.size() + i], heat[i], 1e-5);
  }
}

// Real exported model vs PyTorch outputs dumped by scripts/vfm_parity_dump.py (not in CI: needs weights).
TEST(RealModel, ParityWithPyTorch)
{
  const char * dir = std::getenv("RDQA_VFM_PARITY_DIR");
  const char * model = std::getenv("RDQA_VFM_ONNX");
  if (!dir || !model) {GTEST_SKIP() << "set RDQA_VFM_PARITY_DIR and RDQA_VFM_ONNX";}
  std::ifstream m(std::string(dir) + "/manifest.txt");
  int n, H, W, nc, gh, gw;
  ASSERT_TRUE(static_cast<bool>(m >> n >> H >> W >> nc >> gh >> gw));
  rdqa_vfm::OrtDetector det(model, 4);
  double max_abs = 0;
  for (int k = 0; k < n; ++k) {
    const auto x = read_bin<float>(std::string(dir) + "/input_" + std::to_string(k) + ".bin");
    const auto ht = read_bin<float>(std::string(dir) + "/heat_" + std::to_string(k) + ".bin");
    const auto bt = read_bin<float>(std::string(dir) + "/boxes_" + std::to_string(k) + ".bin");
    std::vector<float> heat, boxes;
    det.infer(x.data(), 1, heat, boxes);
    for (size_t i = 0; i < ht.size(); ++i) {
      const double d = std::fabs(double(heat[i]) - ht[i]);
      max_abs = std::max(max_abs, d);
      ASSERT_LE(d, 1e-3 + 1e-3 * std::fabs(ht[i]));
    }
    for (size_t i = 0; i < bt.size(); ++i) {
      const double d = std::fabs(double(boxes[i]) - bt[i]);
      max_abs = std::max(max_abs, d);
      ASSERT_LE(d, 1e-3 + 1e-3 * std::fabs(bt[i]));
    }
  }
  RecordProperty("max_abs_diff", std::to_string(max_abs));
  std::cout << "real-model parity over " << n << " frames: max |cpp - pytorch| = " << max_abs << std::endl;
}
