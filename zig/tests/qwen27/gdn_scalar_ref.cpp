// Scalar model of the 8-lane, 16-key-per-lane prompt GDN recurrence.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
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
float fp(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
uint16_t bf(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  std::string d = argv[1];
  int mode = atoi(argv[2]);
  auto q = load<uint16_t>(d + "/gdn.q.bin"),
       k = load<uint16_t>(d + "/gdn.k.bin"),
       v = load<uint16_t>(d + "/gdn.v.bin"),
       b = load<uint16_t>(d + "/gdn.beta.bin"),
       want = load<uint16_t>(d + "/gdn.y.bin");
  auto g = load<float>(d + "/gdn.decay.bin"),
       si = load<float>(d + "/state.in.bin"),
       sw = load<float>(d + "/state.out.bin");
  constexpr int H = 48, HK = 16, D = 128, R = 4096, C = 2048, S = H * D * D;
  if (q.size() != R * HK * D || v.size() != R * H * D || si.size() != 2 * S)
    return 3;
  std::vector<uint16_t> y(want.size());
  std::vector<float> so(sw.size());
  std::atomic<int> next{0};
  std::vector<std::thread> ts;
  for (int t = 0; t < 12; t++)
    ts.emplace_back([&] {
      for (;;) {
        int job = next++;
        if (job >= H * D)
          break;
        int h = job / D, col = job % D, kh = h / 3;
        for (int chunk = 0; chunk < 2; chunk++) {
          float st[128];
          memcpy(st, si.data() + chunk * S + job * D, sizeof(st));
          for (int row = chunk * C; row < (chunk + 1) * C; row++) {
            float rem[8] = {}, out[8] = {};
            size_t qi = (size_t(row) * HK + kh) * D;
            float forget = g[row * H + h];
            for (int lane = 0; lane < 8; lane++)
              for (int j = 0; j < 16; j++) {
                int z = lane * 16 + j;
                st[z] = st[z] * forget;
                float kk = fp(k[qi + z]);
                rem[lane] = mode & 1 ? std::fma(st[z], kk, rem[lane])
                                     : rem[lane] + st[z] * kk;
              }
            for (int step = 1; step < 8; step *= 2)
              for (int lane = 0; lane < 8; lane += 2 * step)
                rem[lane] = rem[lane] + rem[lane + step];
            float delta = (fp(v[(size_t(row) * H + h) * D + col]) - rem[0]) *
                          fp(b[row * H + h]);
            for (int lane = 0; lane < 8; lane++)
              for (int j = 0; j < 16; j++) {
                int z = lane * 16 + j;
                float kk = fp(k[qi + z]), qq = fp(q[qi + z]);
                st[z] =
                    mode & 2 ? std::fma(kk, delta, st[z]) : st[z] + kk * delta;
                out[lane] = mode & 1 ? std::fma(st[z], qq, out[lane])
                                     : out[lane] + st[z] * qq;
              }
            for (int step = 1; step < 8; step *= 2)
              for (int lane = 0; lane < 8; lane += 2 * step)
                out[lane] = out[lane] + out[lane + step];
            y[(size_t(row) * H + h) * D + col] = bf(out[0]);
          }
          memcpy(so.data() + chunk * S + job * D, st, sizeof(st));
        }
      }
    });
  for (auto &t : ts)
    t.join();
  size_t count = 0, sd = 0;
  double ma = 0;
  for (size_t i = 0; i < y.size(); i++) {
    count += y[i] != want[i];
    ma = std::max(ma, std::abs(double(fp(y[i])) - fp(want[i])));
  }
  for (size_t i = 0; i < so.size(); i++)
    sd += memcmp(&so[i], &sw[i], 4) != 0;
  std::ofstream f(argv[3]);
  f << "{\"mode\":" << mode << ",\"count\":" << count
    << ",\"total\":" << y.size() << ",\"state_count\":" << sd
    << ",\"state_total\":" << so.size() << ",\"max_abs\":" << ma << "}\n";
  std::ofstream out(std::string(argv[3]) + ".bf16", std::ios::binary);
  out.write((char *)y.data(), y.size() * 2);
  return 0;
}
