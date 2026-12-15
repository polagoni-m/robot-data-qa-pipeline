// Parity and latency of the C++ ONNX Runtime path against PyTorch reference outputs.
//
//   vfm_parity <model.onnx> <dump_dir> [threads=6] [iters=20] [batches=1,2,4,8]
//
// dump_dir (written by scripts/vfm_parity_dump.py): manifest.txt "N H W nc gh gw", then for k < N
// input_k.bin [3,H,W] float32 (preprocessed by Python), heat_k.bin and boxes_k.bin (PyTorch CPU fp32).
// Prints one JSON object: max abs / rel differences, allclose(atol=1e-3, rtol=1e-3) verdict, and
// per-batch-size latency (p50/p95 per call, images/s).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "rdqa_vfm_detector/detector.hpp"

static std::vector<float> read_bin(const std::string & path, size_t n)
{
  std::vector<float> v(n);
  std::ifstream f(path, std::ios::binary);
  if (!f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * sizeof(float)))) {
    throw std::runtime_error("cannot read " + path);
  }
  return v;
}

static double pct(std::vector<double> v, double p)
{
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))];
}

int main(int argc, char ** argv)
{
  if (argc < 3) {
    std::cerr << "usage: vfm_parity model.onnx dump_dir [threads] [iters] [batches]\n";
    return 2;
  }
  const std::string model = argv[1], dir = argv[2];
  const int threads = argc > 3 ? std::stoi(argv[3]) : 6;
  const int iters = argc > 4 ? std::stoi(argv[4]) : 20;
  std::vector<int> batches{1, 2, 4, 8};
  if (argc > 5) {
    batches.clear();
    std::stringstream ss(argv[5]);
    std::string t;
    while (std::getline(ss, t, ',')) {batches.push_back(std::stoi(t));}
  }
  int n, H, W, nc, gh, gw;
  {
    std::ifstream m(dir + "/manifest.txt");
    if (!(m >> n >> H >> W >> nc >> gh >> gw)) {throw std::runtime_error("bad manifest");}
  }
  rdqa_vfm::OrtDetector det(model, threads);
  const size_t in_n = 3ull * H * W, heat_n = 1ull * nc * gh * gw, box_n = 4ull * gh * gw;
  std::vector<std::vector<float>> inputs;
  double heat_max = 0, box_max = 0, box_rel = 0;
  bool pass = true;
  std::vector<float> heat, boxes;
  for (int k = 0; k < n; ++k) {
    inputs.push_back(read_bin(dir + "/input_" + std::to_string(k) + ".bin", in_n));
    auto ht = read_bin(dir + "/heat_" + std::to_string(k) + ".bin", heat_n);
    auto bt = read_bin(dir + "/boxes_" + std::to_string(k) + ".bin", box_n);
    det.infer(inputs.back().data(), 1, heat, boxes);
    for (size_t i = 0; i < heat_n; ++i) {
      const double d = std::fabs(heat[i] - ht[i]);
      heat_max = std::max(heat_max, d);
      pass = pass && d <= 1e-3 + 1e-3 * std::fabs(ht[i]);
    }
    for (size_t i = 0; i < box_n; ++i) {
      const double d = std::fabs(boxes[i] - bt[i]);
      box_max = std::max(box_max, d);
      box_rel = std::max(box_rel, d / (std::fabs(bt[i]) + 1e-3));
      pass = pass && d <= 1e-3 + 1e-3 * std::fabs(bt[i]);
    }
  }
  std::ostringstream js;
  js << "{\"model\": \"" << model << "\", \"images\": " << n << ", \"intra_op_threads\": " << threads
     << ", \"heat_max_abs\": " << heat_max << ", \"boxes_max_abs\": " << box_max << ", \"boxes_max_rel\": " << box_rel
     << ", \"atol\": 0.001, \"rtol\": 0.001, \"pass\": " << (pass ? "true" : "false") << ", \"latency\": [";
  for (size_t bi = 0; bi < batches.size(); ++bi) {
    const int b = batches[bi];
    std::vector<float> x(b * in_n);
    std::vector<double> lat;
    for (int it = 0; it < iters + 3; ++it) {
      for (int j = 0; j < b; ++j) {
        const auto & src = inputs[(it * b + j) % n];
        std::copy(src.begin(), src.end(), x.begin() + j * in_n);
      }
      const auto t0 = std::chrono::steady_clock::now();
      det.infer(x.data(), b, heat, boxes);
      const auto t1 = std::chrono::steady_clock::now();
      if (it >= 3) {lat.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());}
    }
    double mean = 0;
    for (double v : lat) {mean += v;}
    mean /= lat.size();
    js << (bi ? ", " : "") << "{\"batch\": " << b << ", \"iters\": " << iters << ", \"p50_ms\": " << pct(lat, 0.5)
       << ", \"p95_ms\": " << pct(lat, 0.95) << ", \"images_per_s\": " << 1000.0 * b / mean << "}";
  }
  js << "]}";
  std::cout << js.str() << std::endl;
  return pass ? 0 : 1;
}
