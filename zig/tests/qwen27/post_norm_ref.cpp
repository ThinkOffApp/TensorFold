// Residual BF16 round followed by the block RMSNorm reduction. Native rsqrt
// table is empirical; mode1 uses the integer-checked nearest-even definition.
#include "rne_rsqrt.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
template <class T> std::vector<T> load(std::string p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f)
    throw p;
  size_t n = f.tellg();
  std::vector<T> v(n / sizeof(T));
  f.seekg(0);
  f.read((char *)v.data(), n);
  return v;
}
float fp(uint16_t b) { return q27_test::value(uint32_t(b) << 16); }
uint16_t bf(float f) {
  uint32_t u = q27_test::bits(f);
  return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
int main(int argc, char **argv) {
  if (argc != 5)
    return 2;
  std::string d = argv[1], prefix = argv[4];
  int mode = atoi(argv[3]);
  auto table = load<uint32_t>(argv[2]);
  if (table.size() != 16777216)
    return 3;
  auto h = load<uint16_t>(d + "/input_h.bin"),
       r = load<uint16_t>(d + "/input_r.bin"),
       w = load<uint16_t>(d + "/norm_weight.bin"),
       want = load<uint16_t>(d + "/input.bin"),
       wh = load<uint16_t>(d + "/expected_h.bin");
  auto stats = load<float>(d + "/metal-norm.stats.f32");
  constexpr int K = 5120;
  int rows = h.size() / K;
  std::vector<uint16_t> y(h.size());
  size_t count = 0, hd = 0, td = 0, id = 0;
  double ma = 0;
  for (int row = 0; row < rows; row++) {
    float x[K], total = 0;
    for (int k = 0; k < K; k++) {
      uint16_t v = bf(fp(h[row * K + k]) + fp(r[row * K + k]));
      hd += v != wh[row * K + k];
      x[k] = fp(v);
    }
    for (int warp = 0; warp < 10; warp++) {
      float a[32] = {};
      for (int t = 0; t < 32; t++)
        for (int j = 0; j < 16; j++) {
          float v = x[(warp * 32 + t) * 16 + j];
          a[t] = std::fma(v, v, a[t]);
        }
      for (int step = 1; step < 32; step *= 2)
        for (int t = 0; t < 32; t += 2 * step)
          a[t] = a[t] + a[t + step];
      total = total + a[0];
    }
    float arg = total / float(K) + 1e-6f;
    td += q27_test::bits(total) != q27_test::bits(stats[row * 3]);
    uint32_t u = q27_test::bits(arg);
    int e = int(u >> 23) - 127, scale = e >= 0 ? e / 2 : (e - 1) / 2;
    uint32_t z = (u & 0x7fffff) | ((127 + e - 2 * scale) << 23);
    float inv =
        mode ? q27_test::rne_rsqrt(arg)
             : std::ldexp(q27_test::value(table[z - 0x3f800000u]), -scale);
    id += q27_test::bits(inv) != q27_test::bits(stats[row * 3 + 2]);
    for (int k = 0; k < K; k++) {
      size_t i = row * K + k;
      y[i] = bf(fp(w[k]) * (x[k] * inv));
      count += y[i] != want[i];
      ma = std::max(ma, std::abs(double(fp(y[i])) - fp(want[i])));
    }
  }
  std::ofstream f(prefix + ".json");
  f << "{\"mode\":" << mode << ",\"count\":" << count
    << ",\"total\":" << y.size() << ",\"residual_diff\":" << hd
    << ",\"total_diff\":" << td << ",\"inverse_diff\":" << id
    << ",\"max_abs\":" << ma << "}\n";
  std::ofstream o(prefix + ".bf16", std::ios::binary);
  o.write((char *)y.data(), y.size() * 2);
  return 0;
}
