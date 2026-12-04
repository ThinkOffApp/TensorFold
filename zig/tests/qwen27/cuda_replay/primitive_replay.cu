// Explicitly opt-in, standalone primitive qualification. No serving path.
#define TF_Q27_PORTABLE_REPLAY 1
#define TF_Q27_REPLAY_LIBRARY 1
#include "portable_replay.cu"
struct Pair {
  uint32_t x, y;
};
__global__ void inverse_primitives(uint32_t *a, uint32_t *b) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 16777216)
    return;
  float x = __uint_as_float(0x3f800000u + i);
  a[i] = __float_as_uint(__frsqrt_rn(x));
  b[i] = __float_as_uint(__fdiv_rn(1.f, __fsqrt_rn(x)));
}
__global__ void exp2_primitive(const Pair *p, uint32_t *y, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = __float_as_uint(ex2(__uint_as_float(p[i].x)));
}
__global__ void trig_primitive(const float *x, uint32_t *y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    y[2 * i] = __float_as_uint(trig(x[4 * i + 1], 1));
    y[2 * i + 1] = __float_as_uint(trig(x[4 * i + 1], 0));
  }
}
__global__ void unary_primitive(const float *x, uint32_t *y, int n, int kind) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = __float_as_uint(kind ? lg(x[i]) : ex(x[i]));
}
int main(int argc, char **argv) {
  try {
    if (argc != 3)
      return 2;
    std::string d = argv[1], out = argv[2];
    std::ofstream report(out + ".json");
    report << "{\"results\":[";
    bool comma = false;
    size_t all = 0;
    auto compare = [&](const char *name, const uint32_t *y,
                       const std::vector<uint32_t> &want) {
      size_t count = 0;
      for (size_t i = 0; i < want.size(); i++)
        count += y[i] != want[i];
      if (comma)
        report << ",";
      comma = true;
      report << "{\"name\":\"" << name << "\",\"count\":" << count
             << ",\"total\":" << want.size() << "}";
      report.flush();
      printf("%s %zu/%zu\n", name, count, want.size());
      fflush(stdout);
      all += count;
      save(out + "." + name + ".u32", y, want.size() * 4);
    };
    auto a = alloc<uint32_t>(16777216), b = alloc<uint32_t>(16777216);
    inverse_primitives<<<65536, 256>>>(a, b);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    auto rn = load<uint32_t>(d + "/rsqrt-rne.u32"),
         sd = load<uint32_t>(d + "/sqrt-div.u32");
    if (rn.size() != 16777216 || sd.size() != 16777216)
      return 2;
    compare("rsqrt_rne", a, rn);
    compare("sqrt_div", b, sd);
    auto pairs = load<Pair>(d + "/exp2.lookup.bin");
    auto pp = alloc<Pair>(pairs.size());
    memcpy(pp, pairs.data(), pairs.size() * sizeof(Pair));
    auto y = alloc<uint32_t>(pairs.size());
    exp2_primitive<<<(pairs.size() + 255) / 256, 256>>>(pp, y, pairs.size());
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> want(pairs.size());
    for (size_t i = 0; i < pairs.size(); i++)
      want[i] = pairs[i].y;
    compare("exp2_poly", y, want);
    auto native = load<float>(d + "/trig-input.f32");
    auto xx = alloc<float>(native.size());
    memcpy(xx, native.data(), native.size() * 4);
    auto ty = alloc<uint32_t>(native.size() / 2);
    trig_primitive<<<(native.size() / 4 + 255) / 256, 256>>>(xx, ty,
                                                             native.size() / 4);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    auto tw = load<uint32_t>(d + "/trig-expected.f32");
    if (tw.size() != native.size() / 2)
      return 2;
    compare("trig_poly", ty, tw);
    for (int kind = 0; kind < 2; kind++) {
      std::string name = kind ? "log_poly" : "decay_exp_poly";
      auto input_values = load<float>(d + "/" + name + ".input.f32");
      auto ix = alloc<float>(input_values.size());
      memcpy(ix, input_values.data(), input_values.size() * 4);
      auto oy = alloc<uint32_t>(input_values.size());
      unary_primitive<<<(input_values.size() + 255) / 256, 256>>>(
          ix, oy, input_values.size(), kind);
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
      auto w = load<uint32_t>(d + "/" + name + ".expected.f32");
      if (w.size() != input_values.size())
        return 2;
      compare(name.c_str(), oy, w);
    }
    report << "],\"total_differing\":" << all << "}\n";
    for (void *p : allocations)
      CK(cudaFree(p));
    return all ? 1 : 0;
  } catch (const std::string &p) {
    fprintf(stderr, "invalid input %s\n", p.c_str());
    return 2;
  }
}
