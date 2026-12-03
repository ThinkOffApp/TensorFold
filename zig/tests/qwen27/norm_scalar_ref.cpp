// Test-only models of the two source reduction schedules. No device rsqrt is
// assumed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
  std::vector<T> v(size_t(n) / sizeof(T));
  f.seekg(0);
  f.read((char *)v.data(), n);
  return v;
}
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  const std::string dir = argv[1];
  const int K = 5120;
  auto h = read<uint16_t>(dir + "/input_h.bin"),
       r = read<uint16_t>(dir + "/input_r.bin"),
       w = read<uint16_t>(dir + "/norm_weight.bin"),
       want = read<uint16_t>(dir + "/input.bin");
  const size_t rows = h.size() / K;
  if (r.size() != h.size() || want.size() != h.size() || w.size() != K)
    return 3;
  std::ifstream probe_file(dir + "/metal-norm.stats.f32");
  std::vector<float> probe;
  if (probe_file)
    probe = read<float>(dir + "/metal-norm.stats.f32");
  if (!probe.empty() && probe.size() != rows * 3)
    return 5;
  FILE *out = fopen(argv[2], "w");
  if (!out)
    return 4;
  fprintf(out, "{\"rows\":%zu,\"models\":[", rows);
  bool comma = false;
  for (int E : {16, 20})
    for (int descending : {0, 1})
      for (int shift : {0, 1})
        for (int invmode : {0, 1, 2}) {
          if (invmode == 2 && probe.empty())
            continue;
          size_t totals_differ = 0, invs_differ = 0;
          size_t count = 0, first = size_t(-1), differing_rows = 0;
          double maxabs = 0;
          for (size_t row = 0; row < rows; row++) {
            std::vector<float> x(K);
            for (int k = 0; k < K; k++)
              x[k] = fp(bf(fp(h[row * K + k]) + fp(r[row * K + k])));
            float total = 0;
            for (int warp = 0; warp < K / E / 32; warp++) {
              float a[32] = {};
              for (int t = 0; t < 32; t++)
                for (int j = 0; j < E; j++) {
                  float v = x[(warp * 32 + t) * E + j];
                  a[t] = std::fma(v, v, a[t]);
                }
              if (descending) {
                for (int step = 16; step; step /= 2) {
                  float next[32];
                  for (int t = 0; t < 32; t++)
                    next[t] = a[t] + a[t ^ step];
                  memcpy(a, next, sizeof(a));
                }
              } else
                for (int step = 1; step < 32; step *= 2)
                  for (int t = 0; t < 32; t += 2 * step)
                    a[t] = a[t + step] + a[t];
              total = total + a[0];
            }
            float v = total / float(K) + 1e-6f;
            // invmode0 rounds 1/sqrt in double once; invmode1 rounds sqrt and
            // reciprocal separately.
            float inv = invmode == 2   ? probe[row * 3 + 2]
                        : invmode == 1 ? 1.0f / std::sqrt(v)
                                       : float(1.0 / std::sqrt(double(v)));
            if (!probe.empty()) {
              totals_differ += memcmp(&total, &probe[row * 3], 4) != 0;
              invs_differ += memcmp(&inv, &probe[row * 3 + 2], 4) != 0;
            }
            bool rowdiff = false;
            for (int k = 0; k < K; k++) {
              float gw = shift ? 1.0f + fp(w[k]) : fp(w[k]);
              uint16_t got = bf(gw * (x[k] * inv));
              size_t at = row * K + k;
              if (got != want[at]) {
                count++;
                rowdiff = true;
                if (first == size_t(-1))
                  first = at;
              }
              maxabs =
                  std::max(maxabs, std::abs(double(fp(got)) - fp(want[at])));
            }
            differing_rows += rowdiff;
          }
          if (comma)
            fprintf(out, ",");
          comma = true;
          fprintf(out,
                  "{\"entries_per_thread\":%d,\"descending_warp_butterfly\":%d,"
                  "\"shift_weight\":%d,\"rsqrt_model\":%d,\"count\":%zu,"
                  "\"differing_rows\":%zu,\"first_index\":%lld,\"max_abs\":%."
                  "17g,\"totals_differ_from_metal_probe\":%zu,\"invs_differ_"
                  "from_metal_probe\":%zu}",
                  E, descending, shift, invmode, count, differing_rows,
                  first == size_t(-1) ? -1LL : (long long)first, maxabs,
                  totals_differ, invs_differ);
        }
  fprintf(out, "]}\n");
  fclose(out);
  return 0;
}
