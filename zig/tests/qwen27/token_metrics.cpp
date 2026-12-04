// Full-vocabulary, BF16-logit diagnostics. Double log-sum-exp; natural-log KL.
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
    int V = atoi(argv[3]);
    if (V < 2 || a.size() != b.size() || a.size() % V)
      return 3;
    size_t R = a.size() / V;
    FILE *out = fopen(argv[4], "w");
    if (!out)
      return 4;
    size_t top1 = 0, rank2 = 0, pairs = 0;
    double globaldiff = 0, maxkl = 0, maxreverse = 0;
    size_t maxklrow = 0, maxdiffrow = 0;
    fprintf(out,
            "{\"rows\":%zu,\"vocab\":%d,\"KL_direction\":\"native||candidate; "
            "natural logs\",\"row_metrics\":[",
            R, V);
    for (size_t row = 0; row < R; row++) {
      int ai[2] = {-1, -1}, bi[2] = {-1, -1};
      double av[2] = {-INFINITY, -INFINITY}, bv[2] = {-INFINITY, -INFINITY},
             md = 0;
      for (int i = 0; i < V; i++) {
        double x = fp(a[row * V + i]), y = fp(b[row * V + i]);
        if (!std::isfinite(x) || !std::isfinite(y))
          return 5;
        if (x > av[0]) {
          av[1] = av[0];
          ai[1] = ai[0];
          av[0] = x;
          ai[0] = i;
        } else if (x > av[1]) {
          av[1] = x;
          ai[1] = i;
        }
        if (y > bv[0]) {
          bv[1] = bv[0];
          bi[1] = bi[0];
          bv[0] = y;
          bi[0] = i;
        } else if (y > bv[1]) {
          bv[1] = y;
          bi[1] = i;
        }
        md = std::max(md, std::abs(x - y));
      }
      double za = 0, zb = 0;
      for (int i = 0; i < V; i++) {
        za += std::exp(fp(a[row * V + i]) - av[0]);
        zb += std::exp(fp(b[row * V + i]) - bv[0]);
      }
      double la = std::log(za), lb = std::log(zb), kl = 0, rev = 0;
      for (int i = 0; i < V; i++) {
        double x = fp(a[row * V + i]) - av[0] - la,
               y = fp(b[row * V + i]) - bv[0] - lb;
        kl += std::exp(x) * (x - y);
        rev += std::exp(y) * (y - x);
      }
      top1 += ai[0] == bi[0];
      rank2 += ai[1] == bi[1];
      pairs += ai[0] == bi[0] && ai[1] == bi[1];
      if (kl > maxkl) {
        maxkl = kl;
        maxklrow = row;
      }
      maxreverse = std::max(maxreverse, rev);
      if (md > globaldiff) {
        globaldiff = md;
        maxdiffrow = row;
      }
      fprintf(out,
              "%s{\"row\":%zu,\"native_top2\":[%d,%d],\"candidate_top2\":[%d,%"
              "d],\"native_top1_probability\":%.17g,\"candidate_top1_"
              "probability\":%.17g,\"max_logit_abs_diff\":%.17g,\"KL_native_"
              "candidate\":%.17g,\"KL_candidate_native\":%.17g}",
              row ? "," : "", row, ai[0], ai[1], bi[0], bi[1], 1. / za, 1. / zb,
              md, kl, rev);
    }
    fprintf(out,
            "],\"top1_agreement\":%zu,\"rank2_agreement\":%zu,\"ordered_top2_"
            "agreement\":%zu,\"largest_logit_abs_diff\":%.17g,\"largest_logit_"
            "diff_row\":%zu,\"KL_max\":%.17g,\"KL_max_row\":%zu,\"KL_reverse_"
            "max\":%.17g}\n",
            top1, rank2, pairs, globaldiff, maxdiffrow, maxkl, maxklrow,
            maxreverse);
    fclose(out);
    return 0;
  } catch (const std::string &p) {
    fprintf(stderr, "invalid input %s\n", p.c_str());
    return 2;
  }
}
