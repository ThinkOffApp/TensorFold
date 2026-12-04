// BF16 plane drift diagnostics; exact bits plus double accumulations.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
std::vector<uint16_t> read(const char *p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f)
    throw std::string(p);
  size_t n = f.tellg();
  if (n % 2)
    throw std::string(p);
  std::vector<uint16_t> v(n / 2);
  f.seekg(0);
  f.read((char *)v.data(), n);
  return v;
}
double fp(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
int main(int argc, char **argv) {
  try {
    if (argc != 5)
      return 2;
    auto a = read(argv[1]), b = read(argv[2]);
    int W = atoi(argv[3]);
    if (W < 1 || a.size() != b.size() || a.size() % W)
      return 3;
    size_t changed = 0;
    double aa = 0, dd = 0, ma = 0, mincos = 1;
    for (size_t row = 0; row < a.size() / W; row++) {
      double ra = 0, rb = 0, dot = 0;
      for (int d = 0; d < W; d++) {
        size_t i = row * W + d;
        double x = fp(a[i]), y = fp(b[i]);
        if (!std::isfinite(x) || !std::isfinite(y))
          return 4;
        changed += a[i] != b[i];
        double e = x - y;
        aa += x * x;
        dd += e * e;
        ma = std::max(ma, std::abs(e));
        ra += x * x;
        rb += y * y;
        dot += x * y;
      }
      double c = ra && rb ? dot / std::sqrt(ra * rb) : ra == rb ? 1 : 0;
      mincos = std::min(mincos, c);
    }
    FILE *f = fopen(argv[4], "w");
    if (!f)
      return 5;
    fprintf(
        f,
        "{\"differing\":%zu,\"total\":%zu,\"width\":%d,\"max_abs\":%.17g,\"RMS_"
        "diff_over_native_RMS\":%.17g,\"minimum_row_cosine\":%.17g}\n",
        changed, a.size(), W, ma,
        aa   ? std::sqrt(dd / aa)
        : dd ? INFINITY
             : 0,
        mincos);
    fclose(f);
    return 0;
  } catch (const std::string &p) {
    fprintf(stderr, "invalid input %s\n", p.c_str());
    return 2;
  }
}
