#include "portable_exp2.h"
// Scalar FP32 attention schedule; NEON lanes hold independent scores/output
// columns.
#include <algorithm>
#include <arm_neon.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
static uint32_t bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}
static float val(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static float fp(uint16_t b) { return val(uint32_t(b) << 16); }
static uint16_t bf(float f) {
  uint32_t u = bits(f);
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
template <class T> void write(std::string p, const std::vector<T> &v) {
  std::ofstream f(p, std::ios::binary);
  f.write((char *)v.data(), v.size() * sizeof(T));
}
struct Pair {
  uint32_t x, y;
};
int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  std::string dir = argv[1], out = argv[6];
  int rows = atoi(argv[2]), mode = atoi(argv[3]), contract = atoi(argv[5]);
  if (rows < 128 || rows > 4096 || rows % 128 || mode < 0 || mode > 2)
    return 2;
  auto qb = read<uint16_t>(dir + "/query.bin"),
       kb = read<uint16_t>(dir + "/key.bin"),
       vb = read<uint16_t>(dir + "/value.bin"),
       want = read<uint16_t>(dir + "/expected.bin");
  if (qb.size() < size_t(rows) * 6144 || kb.size() < size_t(rows) * 1024 ||
      vb.size() < size_t(rows) * 1024 || want.size() < size_t(rows) * 6144)
    return 3;
  std::vector<float> q(size_t(rows) * 6144), kt(size_t(4) * 256 * rows),
      v(size_t(rows) * 1024);
  for (size_t i = 0; i < q.size(); i++)
    q[i] = fp(qb[i]);
  for (int t = 0; t < rows; t++)
    for (int h = 0; h < 4; h++)
      for (int d = 0; d < 256; d++) {
        kt[(size_t(h) * 256 + d) * rows + t] =
            fp(kb[size_t(t) * 1024 + h * 256 + d]);
        v[size_t(t) * 1024 + h * 256 + d] =
            fp(vb[size_t(t) * 1024 + h * 256 + d]);
      }
  std::unordered_map<uint32_t, float> lookup;
  if (mode == 1) {
    auto pairs = read<Pair>(argv[4]);
    lookup.reserve(pairs.size() * 2);
    for (auto p : pairs)
      lookup.emplace(p.x, val(p.y));
  }
  const int nt = 12;
  std::vector<std::unordered_set<uint32_t>> inputs(nt);
  std::atomic<int> next{0};
  std::atomic<size_t> missing{0};
  std::vector<uint16_t> y(size_t(rows) * 6144);
  std::vector<float> debugM(size_t(rows) * 24), debugL(debugM.size()),
      debugO(size_t(rows) * 6144);
  auto worker = [&](int tid) {
    auto &seen = inputs[tid];
    auto expfn = [&](float x) {
      uint32_t u = bits(x);
      if (mode == 2)
        return q27_test::portable_exp2(x);
      if (mode == 1) {
        auto it = lookup.find(u);
        if (it != lookup.end())
          return it->second;
        missing.fetch_add(1);
      }
      seen.insert(u);
      return std::exp2(x);
    };
    auto add = [&](float a, float b, float c) {
      return contract ? std::fma(a, b, c) : a * b + c;
    };
    for (;;) {
      int task = next.fetch_add(1);
      if (task >= rows * 24)
        break;
      int token = task / 24, h = task % 24, hk = h / 6, sub = h % 6;
      const float *qq = q.data() + size_t(task) * 256;
      int start = (token / 2048) * 2048, take = std::min(2048, rows - start),
          packed = (token - start) * 6 + sub,
          seenTG =
              start + (std::min(take * 6, (packed / 64 + 1) * 64) - 1) / 6 + 1;
      float mm = -INFINITY, ll = 0;
      float oo[256] = {};
      for (int chunk = 0; chunk <= token / 512; chunk++) {
        float m = -INFINITY, l = 0, o[256] = {};
        int begin = chunk * 512,
            end =
                std::min({begin + 512, start + take, (seenTG + 31) / 32 * 32});
        for (int key = begin; key < end; key += 32) {
          float score[32], prob[32], halfP[32];
          float mx = -INFINITY;
          for (int j = 0; j < 32; j += 4) {
            float32x4_t sum[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
            for (int half = 0; half < 2; half++)
              for (int block = 0; block < 8; block++)
                for (int b = 0; b < 4; b++) {
                  int d = half * 128 + block * 16 + b * 2;
                  auto mul = [&](int dd) {
                    return vmulq_n_f32(
                        vld1q_f32(kt.data() + (size_t(hk) * 256 + dd) * rows +
                                  key + j),
                        qq[dd]);
                  };
                  auto quad = vaddq_f32(vaddq_f32(mul(d), mul(d + 1)),
                                        vaddq_f32(mul(d + 8), mul(d + 9)));
                  sum[half] = vaddq_f32(sum[half], quad);
                }
            auto s = vmulq_n_f32(vaddq_f32(sum[0], sum[1]),
                                 float(.0625 * 1.4426950408889634074));
            vst1q_f32(score + j, s);
            for (int i = 0; i < 4; i++) {
              if (key + j + i > token)
                score[j + i] = -INFINITY;
              mx = std::max(mx, score[j + i]);
            }
          }
          float nm = std::max(m, mx),
                f = mx == -INFINITY ? 1.0f : expfn(m - nm);
          for (int j = 0; j < 32; j++) {
            prob[j] = score[j] == -INFINITY ? 0 : expfn(score[j] - nm);
            halfP[j] = float((_Float16)prob[j]);
          }
          float laneSum[4] = {};
          for (int lane = 0; lane < 4; lane++)
            for (int i = 0; i < 4; i++)
              laneSum[lane] = laneSum[lane] +
                              (prob[lane * 4 + i] + prob[lane * 4 + i + 16]);
          float s = (laneSum[0] + laneSum[1]) + (laneSum[2] + laneSum[3]);
          if (mx != -INFINITY) {
            l = add(l, f, s);
            m = nm;
          }
          for (int d = 0; d < 256; d += 4) {
            auto acc = vmulq_n_f32(vld1q_f32(o + d), f);
            for (int half = 0; half < 2; half++)
              for (int b = 0; b < 4; b++) {
                int k = half * 16 + b * 2;
                auto mul = [&](int j) {
                  return vmulq_n_f32(vld1q_f32(v.data() +
                                               size_t(key + j) * 1024 +
                                               hk * 256 + d),
                                     halfP[j]);
                };
                auto quad = vaddq_f32(vaddq_f32(mul(k), mul(k + 1)),
                                      vaddq_f32(mul(k + 8), mul(k + 9)));
                acc = vaddq_f32(acc, quad);
              }
            vst1q_f32(o + d, acc);
          }
        }
        if (rows == 128) {
          debugM[task] = m;
          debugL[task] = l;
          memcpy(debugO.data() + size_t(task) * 256, o, 1024);
        }
        float nm = std::max(mm, m), f1 = expfn(mm - nm), f2 = expfn(m - nm);
        ll = add(ll, f1, l * f2);
        for (int d = 0; d < 256; d++)
          oo[d] = add(oo[d], f1, o[d] * f2);
        mm = nm;
      }
      for (int d = 0; d < 256; d++)
        y[size_t(task) * 256 + d] = bf(oo[d] / ll);
    }
  };
  std::vector<std::thread> threads;
  for (int t = 1; t < nt; t++)
    threads.emplace_back(worker, t);
  worker(0);
  for (auto &t : threads)
    t.join();
  std::unordered_set<uint32_t> all;
  for (auto &s : inputs)
    all.insert(s.begin(), s.end());
  std::vector<uint32_t> unique(all.begin(), all.end());
  std::sort(unique.begin(), unique.end());
  write(out + ".inputs.u32", unique);
  write(out + ".bf16", y);
  if (rows == 128) {
    write(out + ".partial.m.f32", debugM);
    write(out + ".partial.l.f32", debugL);
    write(out + ".partial.o.f32", debugO);
  }
  size_t count = 0, first = size_t(-1);
  double maxabs = 0;
  for (size_t i = 0; i < y.size(); i++) {
    if (y[i] != want[i]) {
      count++;
      if (first == size_t(-1))
        first = i;
    }
    maxabs = std::max(maxabs, std::abs(double(fp(y[i])) - fp(want[i])));
  }
  FILE *f = fopen(out.c_str(), "w");
  if (!f)
    return 4;
  fprintf(f,
          "{\"rows\":%d,\"mode\":%d,\"contract\":%d,\"count\":%zu,\"total\":%"
          "zu,\"first_index\":%lld,\"max_abs\":%.17g,\"primitive_inputs\":%zu,"
          "\"oracle_missing\":%zu}\n",
          rows, mode, contract, count, y.size(),
          first == size_t(-1) ? -1LL : (long long)first, maxabs, unique.size(),
          missing.load());
  fclose(f);
  puts(out.c_str());
  return 0;
}
