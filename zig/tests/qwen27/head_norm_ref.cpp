// Attention's 64-thread head RMSNorm: FP32 reduction, precise inverse, two BF16
// nodes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
static float fp(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static uint32_t bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}
static float value(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static uint16_t bf(float f) {
  uint32_t u = bits(f);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
static float rne_rsqrt(float x) {
  uint32_t xb = bits(x);
  int e = int(xb >> 23) - 127, scale = e >= 0 ? e / 2 : (e - 1) / 2;
  uint32_t z = (xb & 0x7fffff) | ((127 + e - 2 * scale) << 23);
  float a = float(1.0 / std::sqrt(double(value(z))));
  uint32_t u = bits(a) - 0x3f000000u + (1u << 23);
  unsigned __int128 m = (z & 0x7fffff) | (1u << 23),
                    one = (unsigned __int128)1 << (200 - (z >> 23));
  auto bound = [&](uint32_t q) {
    unsigned __int128 t = q;
    return m * t * t;
  };
  if (bound(2 * u + 1) < one || (bound(2 * u + 1) == one && (u & 1)))
    ++u;
  else if (bound(2 * u - 1) > one || (bound(2 * u - 1) == one && (u & 1)))
    --u;
  if (bound(2 * u - 1) > one || bound(2 * u + 1) < one ||
      ((bound(2 * u - 1) == one || bound(2 * u + 1) == one) && (u & 1)))
    std::abort();
  return std::ldexp(value(0x3f000000u + u - (1u << 23)), -scale);
}
template <class T> std::vector<T> read(std::string p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f)
    throw p;
  auto n = f.tellg();
  std::vector<T> v(size_t(n) / sizeof(T));
  f.seekg(0);
  f.read((char *)v.data(), n);
  return v;
}
int main(int argc, char **argv) {
  if (argc != 6)
    return 2;
  std::string dir = argv[1];
  int rows = atoi(argv[2]), desc = atoi(argv[3]), intermediate = atoi(argv[4]);
  auto shape = read<int32_t>(dir + "/shape.bin");
  if (shape.size() != 4 || shape[1] != 256 || rows < 1)
    return 3;
  int heads = shape[0], stride = shape[2], hs = shape[3];
  auto x = read<uint16_t>(dir + "/input.bin"),
       w = read<uint16_t>(dir + "/gain.bin"),
       want = read<uint16_t>(dir + "/expected.bin");
  size_t total = size_t(rows) * heads * 256;
  if (x.size() < size_t(rows) * stride || w.size() != 256 ||
      want.size() < total)
    return 4;
  std::vector<uint16_t> y(total);
  size_t count = 0, first = size_t(-1);
  double maxabs = 0;
  for (int row = 0; row < rows; row++)
    for (int h = 0; h < heads; h++) {
      const uint16_t *xx = x.data() + size_t(row) * stride + h * hs;
      float lane[64] = {};
      for (int t = 0; t < 64; t++)
        for (int j = 0; j < 4; j++) {
          float v = fp(xx[t * 4 + j]);
          lane[t] = lane[t] + v * v;
        }
      for (int warp = 0; warp < 2; warp++) {
        if (desc) {
          for (int step = 16; step; step /= 2) {
            float next[32];
            for (int t = 0; t < 32; t++)
              next[t] = lane[warp * 32 + t] + lane[warp * 32 + (t ^ step)];
            memcpy(lane + warp * 32, next, sizeof(next));
          }
        } else
          for (int step = 1; step < 32; step *= 2)
            for (int t = 0; t < 32; t += 2 * step)
              lane[warp * 32 + t] =
                  lane[warp * 32 + t] + lane[warp * 32 + t + step];
      }
      float sum = lane[0] + lane[32], inv = rne_rsqrt(sum / 256.0f + 1e-6f);
      for (int k = 0; k < 256; k++) {
        float n = fp(xx[k]) * inv;
        if (intermediate)
          n = fp(bf(n));
        uint16_t out = bf(fp(w[k]) * n);
        size_t i = (size_t(row) * heads + h) * 256 + k;
        y[i] = out;
        if (out != want[i]) {
          count++;
          if (first == size_t(-1))
            first = i;
        }
        maxabs = std::max(maxabs, std::abs(double(fp(out)) - fp(want[i])));
      }
    }
  std::ofstream data(std::string(argv[5]) + ".bf16", std::ios::binary);
  data.write((char *)y.data(), y.size() * 2);
  FILE *f = fopen(argv[5], "w");
  if (!f)
    return 5;
  fprintf(f,
          "{\"rows\":%d,\"heads\":%d,\"descending_reduction\":%d,"
          "\"intermediate_bf16\":%d,\"total\":%zu,\"count\":%zu,\"first_"
          "index\":%lld,\"max_abs\":%.17g,\"bit_equal\":%s}\n",
          rows, heads, desc, intermediate, total, count,
          first == size_t(-1) ? -1LL : (long long)first, maxabs,
          count ? "false" : "true");
  fclose(f);
  puts(argv[5]);
  return 0;
}
