// Test-only affine reference: independent fp32 FMA chains, SIMD only across
// output columns. No host BLAS, GPU, dequantised-weight approximation, or
// horizontal vector reduction.
#include <algorithm>
#include <arm_neon.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
static float fp(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static uint16_t bf(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
template <class T> std::vector<T> read(std::string p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f)
    throw p;
  auto n = f.tellg();
  if (n % sizeof(T))
    throw p;
  std::vector<T> v(size_t(n) / sizeof(T));
  f.seekg(0);
  f.read((char *)v.data(), n);
  return v;
}
int main(int argc, char **argv) {
  if (argc != 9) {
    fprintf(stderr, "case rows order(1,8,16,32) splits reverse_groups "
                    "reverse_fmas output.json\n");
    return 2;
  }
  const std::string dir = argv[1];
  const int rows = atoi(argv[2]), order = atoi(argv[3]), splits = atoi(argv[4]),
            reverse = atoi(argv[5]), swap = atoi(argv[6]);
  int N = 10240, K = 5120;
  if (std::ifstream(dir + "/shape.bin")) {
    auto shape = read<int32_t>(dir + "/shape.bin");
    if (shape.size() != 2 || shape[0] <= 0 || shape[0] % 4 || shape[1] <= 0 ||
        shape[1] % 64)
      return 3;
    N = shape[0];
    K = shape[1];
  }
  const int G = K / 64;
  // argv[7] is thread count; SIMD lanes represent four separate scalar results.
  const int threads = std::max(1, atoi(argv[7]));
  if (rows < 1 ||
      !(order == 1 || order == 2 || order == 4 || order == 8 || order == 16 ||
        order == 32 || order == 64 || order == 65) ||
      !(splits == 1 || splits == 2 || splits == 4 || splits == 8))
    return 2;
  auto w = read<uint32_t>(dir + "/words.bin");
  auto s = read<uint16_t>(dir + "/scales.bin"),
       b = read<uint16_t>(dir + "/biases.bin"),
       x = read<uint16_t>(dir + "/input.bin"),
       expected = read<uint16_t>(dir + "/expected.bin");
  if (w.size() != size_t(N) * K / 8 || s.size() != size_t(N) * G ||
      b.size() != s.size() || x.size() < size_t(rows) * K ||
      expected.size() < size_t(rows) * N)
    return 3;
  std::vector<float> codes(size_t(G) * 64 * N), scale(size_t(G) * N),
      bias(scale.size()), xf(size_t(rows) * K), xs(size_t(rows) * G);
  std::vector<uint16_t> y(size_t(rows) * N);
  std::vector<float> accum(y.size());
  for (int n = 0; n < N; n++)
    for (int g = 0; g < G; g++) {
      scale[g * N + n] = fp(s[n * G + g]);
      bias[g * N + n] = fp(b[n * G + g]);
      for (int k = 0; k < 64; k++)
        codes[(size_t(g) * 64 + k) * N + n] =
            float((w[size_t(n) * K / 8 + g * 8 + k / 8] >> (4 * (k % 8))) & 15);
    }
  for (int r = 0; r < rows; r++)
    for (int g = 0; g < G; g++) {
      float sum = 0;
      for (int k = 0; k < 64; k++) {
        float v = fp(x[size_t(r) * K + g * 64 + k]);
        xf[size_t(r) * K + g * 64 + k] = v;
        sum = sum + v;
      }
      xs[r * G + g] = sum;
    }
  std::atomic<int> next{0};
  auto run = [&] {
    for (;;) {
      int r = next.fetch_add(1);
      if (r >= rows)
        break;
      for (int n = 0; n < N; n += 4) {
        float32x4_t parts[8];
        for (int part = 0; part < splits; part++) {
          auto c = vdupq_n_f32(0);
          const int first = part * G / splits, last = (part + 1) * G / splits;
          for (int gi = first; gi < last; gi++) {
            int g = reverse ? last - 1 - (gi - first) : gi;
            auto product = vdupq_n_f32(0);
            if (order == 65) {
              // Measured on qk: four-product tree, then one running sum of 16
              // quads.
              for (int block = 0; block < 16; block++) {
                int base = (block % 4) * 2 + (block / 4) * 16;
                auto mul = [&](int k) {
                  return vmulq_n_f32(
                      vld1q_f32(&codes[(size_t(g) * 64 + k) * N + n]),
                      xf[size_t(r) * K + g * 64 + k]);
                };
                auto quad = vaddq_f32(vaddq_f32(mul(base), mul(base + 1)),
                                      vaddq_f32(mul(base + 8), mul(base + 9)));
                product = vaddq_f32(product, quad);
              }
            } else if (order == 64) {
              float64x2_t lo = vdupq_n_f64(0), hi = lo;
              for (int k = 0; k < 64; k++) {
                auto q = vld1q_f32(&codes[(size_t(g) * 64 + k) * N + n]);
                double v = xf[size_t(r) * K + g * 64 + k];
                lo = vfmaq_n_f64(lo, vcvt_f64_f32(vget_low_f32(q)), v);
                hi = vfmaq_n_f64(hi, vcvt_f64_f32(vget_high_f32(q)), v);
              }
              product = vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(hi));
            } else
              for (int step = 0; step < 64; step++) {
                int k = order == 1 ? step
                                   : (step % (64 / order)) * order +
                                         step / (64 / order);
                product = vfmaq_n_f32(
                    product, vld1q_f32(&codes[(size_t(g) * 64 + k) * N + n]),
                    xf[size_t(r) * K + g * 64 + k]);
              }
            auto sc = vld1q_f32(&scale[g * N + n]),
                 bi = vld1q_f32(&bias[g * N + n]);
            auto sums = vdupq_n_f32(xs[r * G + g]);
            c = swap ? vfmaq_f32(vfmaq_f32(c, sc, product), bi, sums)
                     : vfmaq_f32(vfmaq_f32(c, bi, sums), sc, product);
          }
          parts[part] = c;
        }
        auto c = parts[0];
        for (int part = 1; part < splits; part++)
          c = vaddq_f32(c, parts[part]);
        float out[4];
        vst1q_f32(out, c);
        for (int j = 0; j < 4; j++) {
          y[size_t(r) * N + n + j] = bf(out[j]);
          accum[size_t(r) * N + n + j] = out[j];
        }
      }
    }
  };
  std::vector<std::thread> ts;
  for (int i = 1; i < threads; i++)
    ts.emplace_back(run);
  run();
  for (auto &t : ts)
    t.join();
  size_t count = 0, first = size_t(-1);
  double maxabs = 0;
  for (size_t i = 0; i < y.size(); i++) {
    if (y[i] != expected[i]) {
      count++;
      if (first == size_t(-1))
        first = i;
    }
    maxabs = std::max(maxabs, std::abs(double(fp(y[i])) - fp(expected[i])));
  }
  for (size_t i = 0, shown = 0; i < y.size() && shown < 16; i++)
    if (y[i] != expected[i]) {
      uint32_t bits;
      memcpy(&bits, &accum[i], 4);
      fprintf(stderr, "mismatch %zu got=%04x want=%04x acc=%08x\n", i, y[i],
              expected[i], bits);
      shown++;
    }
  FILE *f = fopen(argv[8], "w");
  if (!f)
    return 4;
  fprintf(f,
          "{\"rows\":%d,\"outputs\":%d,\"order_stride\":%d,\"splits\":%d,"
          "\"reverse_groups\":%d,\"reverse_fmas\":%d,\"count\":%zu,\"total\":%"
          "zu,\"first_index\":%lld,\"max_abs\":%.17g,\"bit_equal\":%s}\n",
          rows, N, order, splits, reverse, swap, count, y.size(),
          first == size_t(-1) ? -1LL : (long long)first, maxabs,
          count ? "false" : "true");
  fclose(f);
  puts(argv[8]);
  return 0;
}
