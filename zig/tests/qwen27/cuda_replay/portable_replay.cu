// TEST ONLY. See execution receipts for qualification status. No serving target includes this translation
// unit.
// nvcc -O3 -std=c++17 -arch=sm_121 -DTF_Q27_PORTABLE_REPLAY=1 \
//   --fmad=false --ftz=false --prec-div=true --prec-sqrt=true
//   portable_replay.cu -o portable_replay
#ifndef TF_Q27_PORTABLE_REPLAY
#error "Explicit test flag TF_Q27_PORTABLE_REPLAY=1 required"
#endif
#if TF_Q27_PORTABLE_REPLAY != 1
#error "This is an isolated opt-in replay executable"
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fstream>
#include <math_constants.h>
#include <string>
#include <vector>
using U16 = uint16_t;
#define CK(x)                                                                  \
  do {                                                                         \
    cudaError_t e = (x);                                                       \
    if (e != cudaSuccess) {                                                    \
      fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__,                        \
              cudaGetErrorString(e));                                          \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)
__device__ float add(float a, float b) { return __fadd_rn(a, b); }
__device__ float mul(float a, float b) { return __fmul_rn(a, b); }
__device__ float divrn(float a, float b) { return __fdiv_rn(a, b); }
__device__ float fm(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ float fp(U16 b) { return __uint_as_float(uint32_t(b) << 16); }
__device__ U16 bf(float f) {
  uint32_t u = __float_as_uint(f);
  return U16((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
__device__ float ex2(float x) {
  if (isnan(x))
    return __uint_as_float(0x7fc00000);
  if (x < -126.f)
    return 0.f;
  if (x >= 128.f)
    return CUDART_INF_F;
  const uint32_t c[] = {0x3f800000, 0x3f317218, 0x3e75fdf0, 0x3d635847,
                        0x3c1d955b, 0x3aaec3ff, 0x39218489, 0x377fe5fe,
                        0x35b16011, 0x33da929f, 0x31f267a9};
  float n = floorf(x), r = add(x, -n), p = __uint_as_float(c[10]);
  for (int i = 9; i >= 0; i--)
    p = fm(p, r, __uint_as_float(c[i]));
  return mul(p, __uint_as_float(uint32_t(int(n) + 127) << 23));
}
__device__ float ex(float x) { return ex2(mul(x, 1.4426950408889634074f)); }
__device__ float lg(float x) {
  const uint32_t c[] = {0x3f800000, 0x3eaaaaab, 0x3e4ccccd, 0x3e124925,
                        0x3de38e39, 0x3dba2e8c, 0x3d9d89d9, 0x3d888889,
                        0x3d70f0f1, 0x3d579436, 0x3d430c31, 0x3d321643,
                        0x3d23d70a};
  float t = divrn(add(x, -1.f), add(x, 1.f)), z = mul(t, t),
        p = __uint_as_float(c[12]);
  for (int i = 11; i >= 0; i--)
    p = fm(p, z, __uint_as_float(c[i]));
  return mul(mul(2.f, t), p);
}
__device__ float trig(float x, int cosine) {
  float nf = floorf(fm(x, 0.63661974668502808f, .5f));
  int n = int(nf);
  float r = fm(-nf, 1.5703125f, x);
  r = fm(-nf, 0.00048382679233327508f, r);
  r = fm(-nf, 2.5633440682570896e-12f, r);
  float z = mul(r, r);
  const float sc[] = {1.f,
                      -0.1666666716337204f,
                      0.0083333337679505348f,
                      -0.00019841270113829523f,
                      2.7557318844628753e-06f,
                      -2.5052107943679403e-08f,
                      1.6059044372074283e-10f};
  const float cc[] = {1.f,
                      -.5f,
                      0.041666667908430099f,
                      -0.0013888889225199819f,
                      2.4801587642286904e-05f,
                      -2.755731998149713e-07f,
                      2.0876755879584152e-09f,
                      -1.147074536050896e-11f};
  float s = sc[6], c = cc[7];
  for (int i = 5; i >= 0; i--)
    s = fm(s, z, sc[i]);
  s = mul(s, r);
  for (int i = 6; i >= 0; i--)
    c = fm(c, z, cc[i]);
  int q = (n + cosine) & 3;
  return q == 0 ? s : q == 1 ? c : q == 2 ? -s : -c;
}
// All reductions explicitly materialize the measured pair tree. No CUDA warp
// sum.
__device__ float reduce(float *a, int n) {
  for (int step = 1; step < n; step *= 2)
    for (int i = 0; i < n; i += 2 * step)
      a[i] = add(a[i], a[i + step]);
  return a[0];
}
// P: packed row-major 4-bit affine weights, BF16 scales/bias, 64-key groups.
__global__ void projection(const U16 *x, const uint32_t *w, const U16 *s,
                           const U16 *b, U16 *y, int rows, int N, int K,
                           int SK) {
  size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (at >= size_t(rows) * N)
    return;
  int row = at / N, n = at % N, G = K / 64;
  float parts[8] = {};
  for (int part = 0; part < SK; part++) {
    float c = 0;
    for (int g = part * G / SK; g < (part + 1) * G / SK; g++) {
      float xs = 0, p = 0;
      for (int k = 0; k < 64; k++)
        xs = add(xs, fp(x[size_t(row) * K + g * 64 + k]));
      for (int block = 0; block < 16; block++) {
        int d = 2 * (block % 4) + 16 * (block / 4);
        float prod[4];
        int ds[] = {d, d + 1, d + 8, d + 9};
        for (int j = 0; j < 4; j++) {
          int k = ds[j];
          float code = float(
              (w[size_t(n) * K / 8 + g * 8 + k / 8] >> (4 * (k % 8))) & 15);
          prod[j] = mul(code, fp(x[size_t(row) * K + g * 64 + k]));
        }
        p = add(p, add(add(prod[0], prod[1]), add(prod[2], prod[3])));
      }
      c = fm(fp(s[n * G + g]), p, fm(fp(b[n * G + g]), xs, c));
    }
    parts[part] = c;
  }
  float c = parts[0];
  for (int p = 1; p < SK; p++)
    c = add(c, parts[p]);
  y[at] = bf(c);
}
// B: residual addition BF16, 16 inputs/thread, ten ascending warp totals.
__global__ void block_norm(const U16 *h, const U16 *r, const U16 *w, U16 *y,
                           int rows) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows)
    return;
  float x[5120], total = 0;
  for (int k = 0; k < 5120; k++)
    x[k] = fp(
        bf(add(fp(h[size_t(row) * 5120 + k]), fp(r[size_t(row) * 5120 + k]))));
  for (int warp = 0; warp < 10; warp++) {
    float a[32] = {};
    for (int t = 0; t < 32; t++)
      for (int j = 0; j < 16; j++) {
        float v = x[(warp * 32 + t) * 16 + j];
        a[t] = fm(v, v, a[t]);
      }
    total = add(total, reduce(a, 32));
  }
  float inv = __frsqrt_rn(add(divrn(total, 5120.f), 1e-6f));
  for (int k = 0; k < 5120; k++)
    y[size_t(row) * 5120 + k] = bf(mul(fp(w[k]), mul(x[k], inv)));
}
// H: 64 logical threads, BF16 norm BEFORE gain.
__global__ void head_norm(const U16 *x, const U16 *w, U16 *y, int rows,
                          int heads, int token_stride, int hs) {
  int job = blockIdx.x * blockDim.x + threadIdx.x;
  if (job >= rows * heads)
    return;
  int row = job / heads, h = job % heads;
  const U16 *in = x + size_t(row) * token_stride + h * hs;
  float a[64] = {};
  for (int t = 0; t < 64; t++)
    for (int j = 0; j < 4; j++) {
      float v = fp(in[t * 4 + j]);
      a[t] = fm(v, v, a[t]);
    }
  float total = add(reduce(a, 32), reduce(a + 32, 32)),
        inv = __frsqrt_rn(add(divrn(total, 256.f), 1e-6f));
  for (int d = 0; d < 256; d++)
    y[size_t(job) * 256 + d] = bf(mul(fp(w[d]), fp(bf(mul(fp(in[d]), inv)))));
}
// R: canonical frequency bits supplied, no independent CUDA pow implementation.
__global__ void rope(const U16 *x, const float *freq, U16 *y, int rows,
                     int heads) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(rows) * heads * 256)
    return;
  int d = i % 256, row = i / (heads * 256);
  float v = fp(x[i]);
  if (d < 64) {
    bool second = d >= 32;
    int pair = d % 32;
    float angle = mul(float(row), freq[pair]), cs = trig(angle, 1),
          sn = trig(angle, 0),
          partner = fp(x[i - d + (second ? pair : pair + 32)]),
          p = mul(partner, sn);
    v = fm(v, cs, second ? p : -p);
  }
  y[i] = bf(v);
}
// G: one serial scalar task per value column. Chunk state is genuinely chained.
__global__ void gdn(const U16 *q, const U16 *k, const U16 *v, const float *g,
                    const U16 *b, const float *in, float *out, U16 *y,
                    int first, int rows) {
  int job = blockIdx.x * blockDim.x + threadIdx.x;
  if (job >= 48 * 128)
    return;
  int h = job / 128, col = job % 128, kh = h / 3;
  float st[128];
  for (int d = 0; d < 128; d++)
    st[d] = in[job * 128 + d];
  for (int row = first; row < first + rows; row++) {
    float rem[8] = {};
    size_t qi = (size_t(row) * 16 + kh) * 128;
    for (int lane = 0; lane < 8; lane++)
      for (int j = 0; j < 16; j++) {
        int d = lane * 16 + j;
        st[d] = mul(st[d], g[row * 48 + h]);
        rem[lane] = fm(st[d], fp(k[qi + d]), rem[lane]);
      }
    float delta =
        mul(add(fp(v[(size_t(row) * 48 + h) * 128 + col]), -reduce(rem, 8)),
            fp(b[row * 48 + h]));
    float val[8] = {};
    for (int lane = 0; lane < 8; lane++)
      for (int j = 0; j < 16; j++) {
        int d = lane * 16 + j;
        st[d] = fm(fp(k[qi + d]), delta, st[d]);
        val[lane] = fm(st[d], fp(q[qi + d]), val[lane]);
      }
    y[(size_t(row) * 48 + h) * 128 + col] = bf(reduce(val, 8));
  }
  for (int d = 0; d < 128; d++)
    out[job * 128 + d] = st[d];
}
// M: RNE inverse + portable exp, BF16 normalized value before SiLU.
__global__ void mixer(const U16 *y, const U16 *z, const U16 *w, U16 *out,
                      int rows) {
  int job = blockIdx.x * blockDim.x + threadIdx.x;
  if (job >= rows * 48)
    return;
  float a[32] = {};
  for (int l = 0; l < 32; l++)
    for (int j = 0; j < 4; j++) {
      float v = fp(y[size_t(job) * 128 + l * 4 + j]);
      a[l] = fm(v, v, a[l]);
    }
  float inv = __frsqrt_rn(add(divrn(reduce(a, 32), 128.f), 1e-6f));
  for (int d = 0; d < 128; d++) {
    size_t i = size_t(job) * 128 + d;
    float norm = fp(bf(mul(fp(w[d]), mul(fp(y[i]), inv)))), zz = fp(z[i]);
    out[i] = bf(mul(divrn(zz, add(1.f, ex(-zz))), norm));
  }
}
// A: exact scalar schedule, deliberately unoptimized. No tensor-core
// reassociation.
__global__ void attention(const U16 *q, const U16 *k, const U16 *v, U16 *y,
                          int rows) {
  int task = blockIdx.x * blockDim.x + threadIdx.x;
  if (task >= rows * 24)
    return;
  int token = task / 24, h = task % 24, hk = h / 6, sub = h % 6,
      start = token / 2048 * 2048, take = min(2048, rows - start),
      packed = (token - start) * 6 + sub,
      seen = start + (min(take * 6, (packed / 64 + 1) * 64) - 1) / 6 + 1;
  float mm = -CUDART_INF_F, ll = 0, oo[256] = {};
  for (int chunk = 0; chunk <= token / 512; chunk++) {
    float m = -CUDART_INF_F, l = 0, o[256] = {};
    int begin = chunk * 512,
        end = min(min(begin + 512, start + take), (seen + 31) / 32 * 32);
    for (int key = begin; key < end; key += 32) {
      float score[32], prob[32], hp[32], mx = -CUDART_INF_F;
      for (int j = 0; j < 32; j++) {
        float sums[2] = {};
        for (int half = 0; half < 2; half++)
          for (int block = 0; block < 8; block++)
            for (int b = 0; b < 4; b++) {
              int d = half * 128 + block * 16 + b * 2;
              float p[4];
              int ds[] = {d, d + 1, d + 8, d + 9};
              for (int t = 0; t < 4; t++)
                p[t] = mul(fp(q[size_t(task) * 256 + ds[t]]),
                           fp(k[size_t(key + j) * 1024 + hk * 256 + ds[t]]));
              sums[half] =
                  add(sums[half], add(add(p[0], p[1]), add(p[2], p[3])));
            }
        score[j] = key + j > token ? -CUDART_INF_F
                                   : mul(add(sums[0], sums[1]),
                                         float(.0625 * 1.4426950408889634074));
        mx = fmaxf(mx, score[j]);
      }
      float nm = fmaxf(m, mx), f = mx == -CUDART_INF_F ? 1.f : ex2(add(m, -nm));
      for (int j = 0; j < 32; j++) {
        prob[j] = score[j] == -CUDART_INF_F ? 0.f : ex2(add(score[j], -nm));
        hp[j] = __half2float(__float2half_rn(prob[j]));
      }
      float ls[4] = {};
      for (int lane = 0; lane < 4; lane++)
        for (int i = 0; i < 4; i++)
          ls[lane] =
              add(ls[lane], add(prob[lane * 4 + i], prob[lane * 4 + i + 16]));
      float s = add(add(ls[0], ls[1]), add(ls[2], ls[3]));
      if (mx != -CUDART_INF_F) {
        l = fm(l, f, s);
        m = nm;
      }
      for (int d = 0; d < 256; d++) {
        float acc = mul(o[d], f);
        for (int half = 0; half < 2; half++)
          for (int b = 0; b < 4; b++) {
            int j = half * 16 + b * 2;
            float p[4];
            int js[] = {j, j + 1, j + 8, j + 9};
            for (int t = 0; t < 4; t++)
              p[t] = mul(fp(v[size_t(key + js[t]) * 1024 + hk * 256 + d]),
                         hp[js[t]]);
            acc = add(acc, add(add(p[0], p[1]), add(p[2], p[3])));
          }
        o[d] = acc;
      }
    }
    float nm = fmaxf(mm, m), f1 = ex2(add(mm, -nm)), f2 = ex2(add(m, -nm));
    ll = fm(ll, f1, mul(l, f2));
    for (int d = 0; d < 256; d++)
      oo[d] = fm(oo[d], f1, mul(o[d], f2));
    mm = nm;
  }
  for (int d = 0; d < 256; d++)
    y[size_t(task) * 256 + d] = bf(divrn(oo[d], ll));
}
// D: newly covered GDN preparation, all portable primitive definitions.
__global__ void preparation(const U16 *proj, const U16 *alpha, const U16 *beta,
                            const U16 *history, const U16 *w, const U16 *al,
                            const U16 *dt, U16 *q, U16 *k, U16 *v, float *g,
                            U16 *b, int rows) {
  int job = blockIdx.x * blockDim.x + threadIdx.x;
  if (job >= rows * 80)
    return;
  int row = job / 80, head = job % 80, chunk = row / 2048, local = row % 2048;
  float act[128], a[32] = {};
  for (int d = 0; d < 128; d++) {
    int ch = head * 128 + d;
    float c = 0;
    for (int tap = 0; tap < 4; tap++) {
      int source = local + tap;
      float in =
          source < 3
              ? fp(history[(chunk * 3 + source) * 10240 + ch])
              : fp(proj[(size_t(chunk) * 2048 + source - 3) * 10240 + ch]);
      c = fm(fp(w[ch * 4 + tap]), in, c);
    }
    float rounded = fp(bf(c)), sig = fp(bf(divrn(1.f, add(1.f, ex(-rounded)))));
    act[d] = fp(bf(mul(rounded, sig)));
    a[d / 4] = fm(act[d], act[d], a[d / 4]);
  }
  if (head < 32) {
    float inv = __frsqrt_rn(add(divrn(reduce(a, 32), 128.f), 1e-6f)),
          scale = head < 16 ? fp(bf(1.f / 128.f)) : fp(bf(__frsqrt_rn(128.f)));
    for (int d = 0; d < 128; d++) {
      size_t i = (size_t(row) * 16 + head % 16) * 128 + d;
      U16 y = bf(mul(scale, fp(bf(mul(act[d], inv)))));
      if (head < 16)
        q[i] = y;
      else
        k[i] = y;
    }
  } else {
    int h = head - 32;
    for (int d = 0; d < 128; d++)
      v[(size_t(row) * 48 + h) * 128 + d] = bf(act[d]);
    size_t i = size_t(row) * 48 + h;
    float shifted = fp(bf(add(fp(alpha[i]), fp(dt[h])))),
          sp = fp(
              bf(add(fmaxf(shifted, 0.f), lg(add(1.f, ex(-fabsf(shifted)))))));
    g[i] = ex(mul(-ex(fp(al[h])), sp));
    b[i] = bf(divrn(1.f, add(1.f, ex(-fp(beta[i])))));
  }
}
// Minimal managed-memory test harness. Every input is read-only on disk.
template <class T> std::vector<T> load(std::string p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f)
    throw p;
  size_t n = f.tellg();
  if (n % sizeof(T))
    throw p;
  std::vector<T> v(n / sizeof(T));
  f.seekg(0);
  f.read((char *)v.data(), n);
  return v;
}
std::vector<void *> allocations;
template <class T> T *alloc(size_t n) {
  T *p = nullptr;
  CK(cudaMallocManaged(&p, n * sizeof(T)));
  allocations.push_back(p);
  return p;
}
template <class T> T *input(std::string p, size_t minimum = 0) {
  auto v = load<T>(p);
  if (v.size() < minimum)
    throw p;
  T *d = alloc<T>(v.size());
  memcpy(d, v.data(), v.size() * sizeof(T));
  return d;
}
void save(std::string p, const void *x, size_t n) {
  std::ofstream f(p, std::ios::binary);
  if (!f)
    throw p;
  f.write((const char *)x, n);
}
#ifndef TF_Q27_REPLAY_LIBRARY
int main(int argc, char **argv) {
  try {
    if (argc != 7) {
      fprintf(stderr, "OP CASE ROWS EXPECTED OUTPUT PARAM (P:SK, R:heads; "
                      "otherwise 0)\n");
      return 2;
    }
    std::string op = argv[1], d = argv[2], expected = argv[4], out = argv[5];
    int rows = atoi(argv[3]), param = atoi(argv[6]);
    if (rows < 1 || rows > 4096 || rows % 128)
      return 2;
    U16 *y = nullptr;
    size_t n = 0;
    float *states = nullptr;
    size_t state_n = 0;
    if (op == "P") {
      int N = 10240, K = 5120;
      std::ifstream f(d + "/shape.bin", std::ios::binary);
      if (f) {
        int32_t shape[2];
        f.read((char *)shape, 8);
        N = shape[0];
        K = shape[1];
      }
      if (N < 1 || K % 64 ||
          !(param == 1 || param == 2 || param == 4 || param == 8) ||
          (K / 64) % param)
        return 2;
      n = size_t(rows) * N;
      y = alloc<U16>(n);
      projection<<<(n + 127) / 128, 128>>>(
          input<U16>(d + "/input.bin", size_t(rows) * K),
          input<uint32_t>(d + "/words.bin", size_t(N) * K / 8),
          input<U16>(d + "/scales.bin", size_t(N) * K / 64),
          input<U16>(d + "/biases.bin", size_t(N) * K / 64), y, rows, N, K,
          param);
    } else if (op == "B") {
      n = size_t(rows) * 5120;
      y = alloc<U16>(n);
      block_norm<<<(rows + 31) / 32, 32>>>(
          input<U16>(d + "/input_h.bin", n), input<U16>(d + "/input_r.bin", n),
          input<U16>(d + "/norm_weight.bin", 5120), y, rows);
    } else if (op == "H") {
      auto s = load<int32_t>(d + "/shape.bin");
      if (s.size() != 4 || s[1] != 256)
        return 2;
      int heads = s[0], ts = s[2], hs = s[3];
      n = size_t(rows) * heads * 256;
      y = alloc<U16>(n);
      head_norm<<<(rows * heads + 31) / 32, 32>>>(
          input<U16>(d + "/input.bin", size_t(rows) * ts),
          input<U16>(d + "/gain.bin", 256), y, rows, heads, ts, hs);
    } else if (op == "R-q" || op == "R-k") {
      if (param != 24 && param != 4)
        return 2;
      std::string kind = op == "R-q" ? "q" : "k";
      n = size_t(rows) * param * 256;
      y = alloc<U16>(n);
      rope<<<(n + 127) / 128, 128>>>(
          input<U16>(d + "/" + kind + "-input.bin", n),
          input<float>(d + "/frequencies.f32", 32), y, rows, param);
    } else if (op == "A") {
      n = size_t(rows) * 6144;
      y = alloc<U16>(n);
      attention<<<(rows * 24 + 31) / 32, 32>>>(
          input<U16>(d + "/query.bin", n),
          input<U16>(d + "/key.bin", size_t(rows) * 1024),
          input<U16>(d + "/value.bin", size_t(rows) * 1024), y, rows);
    } else if (op == "M") {
      n = size_t(rows) * 6144;
      y = alloc<U16>(n);
      mixer<<<(rows * 48 + 31) / 32, 32>>>(
          input<U16>(d + "/gdn.y.bin", n), input<U16>(d + "/z.bin", n),
          input<U16>(d + "/norm_weight.bin", 128), y, rows);
    } else if (op == "G") {
      if (rows != 4096)
        return 2;
      n = size_t(rows) * 6144;
      y = alloc<U16>(n);
      constexpr int S = 48 * 128 * 128;
      states = alloc<float>(2 * S);
      state_n = 2 * S;
      auto q = input<U16>(d + "/gdn.q.bin", size_t(rows) * 2048),
           k = input<U16>(d + "/gdn.k.bin", size_t(rows) * 2048),
           v = input<U16>(d + "/gdn.v.bin", n),
           b = input<U16>(d + "/gdn.beta.bin", size_t(rows) * 48);
      auto g = input<float>(d + "/gdn.decay.bin", size_t(rows) * 48),
           si = input<float>(d + "/state.in.bin", S);
      gdn<<<(48 * 128 + 31) / 32, 32>>>(q, k, v, g, b, si, states, y, 0, 2048);
      CK(cudaGetLastError());
      gdn<<<(48 * 128 + 31) / 32, 32>>>(q, k, v, g, b, states, states + S, y,
                                        2048, 2048);
    } else if (op == "D") {
      n = size_t(rows) * 2048;
      y = alloc<U16>(n);
      auto k = alloc<U16>(n), v = alloc<U16>(size_t(rows) * 6144),
           b = alloc<U16>(size_t(rows) * 48);
      auto g = alloc<float>(size_t(rows) * 48);
      preparation<<<(rows * 80 + 31) / 32, 32>>>(
          input<U16>(d + "/qkv.bin", size_t(rows) * 10240),
          input<U16>(d + "/alpha.bin", size_t(rows) * 48),
          input<U16>(d + "/beta.bin", size_t(rows) * 48),
          input<U16>(d + "/conv.in.bin", 2 * 3 * 10240),
          input<U16>(d + "/conv_weight.bin", 10240 * 4),
          input<U16>(d + "/a_log.bin", 48), input<U16>(d + "/dt_bias.bin", 48),
          y, k, v, g, b, rows);
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
      save(out + ".k.bf16", k, n * 2);
      save(out + ".v.bf16", v, size_t(rows) * 6144 * 2);
      save(out + ".decay.f32", g, size_t(rows) * 48 * 4);
      save(out + ".beta.bf16", b, size_t(rows) * 48 * 2);
    } else
      return 2;
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    auto want = load<U16>(expected);
    if (want.size() < n)
      throw expected;
    size_t differences = 0;
    for (size_t i = 0; i < n; i++)
      differences += y[i] != want[i];
    save(out + ".bf16", y, n * 2);
    size_t sd = 0;
    if (states) {
      auto wantstate = load<float>(d + "/state.out.bin");
      if (wantstate.size() != state_n)
        throw d;
      for (size_t i = 0; i < state_n; i++)
        sd += memcmp(states + i, wantstate.data() + i, 4) != 0;
      save(out + ".state.f32", states, state_n * 4);
    }
    std::ofstream report(out + ".json");
    report << "{\"op\":\"" << op << "\",\"rows\":" << rows
           << ",\"differing\":" << differences << ",\"total\":" << n
           << ",\"state_differing\":" << sd << ",\"state_total\":" << state_n
           << "}\n";
    for (void *p : allocations)
      CK(cudaFree(p));
    return differences || sd ? 1 : 0;
  } catch (const std::string &p) {
    fprintf(stderr, "Input/output validation failed: %s\n", p.c_str());
    return 2;
  }
}

#endif // TF_Q27_REPLAY_LIBRARY
