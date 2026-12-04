#include "portable_exp2.h"
#include "portable_log.h"
#include "rne_rsqrt.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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
void save(std::string p, const void *x, size_t n) {
  std::ofstream f(p, std::ios::binary);
  f.write((const char *)x, n);
}
float fp(uint16_t b) { return q27_test::value(uint32_t(b) << 16); }
uint16_t bf(float f) {
  uint32_t u = q27_test::bits(f);
  return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
struct Params {
  uint32_t rows, nk, nv, dk, dv, taps, slots, flags;
  float eps;
  uint32_t stride, advance;
};
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 6 && argc != 7)
      return 2;
    std::string dir = argv[1], prefix = argv[4];
    int mode = atoi(argv[5]);
    bool observe = argc == 6;
    NSError *err = nil;
    NSString *core = [NSString stringWithContentsOfFile:@(argv[2])
                                               encoding:NSUTF8StringEncoding
                                                  error:&err];
    NSString *slots = [NSString stringWithContentsOfFile:@(argv[3])
                                                encoding:NSUTF8StringEncoding
                                                   error:&err];
    if (!core || !slots)
      return 3;
    core = [core
        substringToIndex:[core rangeOfString:@"// Every position"].location];
    slots =
        [slots substringFromIndex:
                   [slots rangeOfString:@"kernel void tf_delta_gdn_pre_vectors"]
                       .location];
    NSMutableString *s = [[core stringByAppendingString:slots] mutableCopy];
    if (mode == 2) {
      [s insertString:
              [@"#include <metal_stdlib>\nusing namespace metal;\n"
                  stringByAppendingString:
                      @((q27_test::metal_exp2_source() +
                         q27_test::metal_log_source() +
                         "inline float tf_exp(float x){return "
                         "tf_portable_exp2(x*1.4426950408889634074f);}\n")
                            .c_str())]
              atIndex:0];
      [s replaceOccurrencesOfString:@"metal::rsqrt("
                         withString:@"precise::rsqrt("
                            options:0
                              range:NSMakeRange(0, s.length)];
      [s replaceOccurrencesOfString:@"metal::exp("
                         withString:@"tf_exp("
                            options:0
                              range:NSMakeRange(0, s.length)];
      [s replaceOccurrencesOfString:@"metal::log("
                         withString:@"tf_portable_log("
                            options:0
                              range:NSMakeRange(0, s.length)];
    }
    if (mode == 1)
      [s replaceOccurrencesOfString:@"metal::rsqrt("
                         withString:@"precise::rsqrt("
                            options:0
                              range:NSMakeRange(0, s.length)];
    auto dev = MTLCreateSystemDefaultDevice();
    auto opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe;
    opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
    opt.languageVersion = (MTLLanguageVersion)(4 << 16 | 1);
    auto lib = [dev newLibraryWithSource:s options:opt error:&err];
    if (!lib) {
      NSLog(@"%@", err);
      return 4;
    }
    auto pipe = [dev newComputePipelineStateWithFunction:
                         [lib newFunctionWithName:@"tf_delta_gdn_pre_vectors"]
                                                   error:&err];
    auto queue = [dev newCommandQueue];
    auto proj = load<uint16_t>(dir + "/qkv.bin"),
         alpha = load<uint16_t>(dir + "/alpha.bin"),
         beta = load<uint16_t>(dir + "/beta.bin"),
         history = load<uint16_t>(dir + "/conv.in.bin"),
         weight = load<uint16_t>(dir + "/conv_weight.bin"),
         al = load<uint16_t>(dir + "/a_log.bin"),
         dt = load<uint16_t>(dir + "/dt_bias.bin");
    constexpr int R = 4096, C = 10240, H = 48, NK = 16, D = 128, CH = 2048;
    std::vector<uint32_t> windows(CH * 4), slot(CH, 0);
    for (int row = 0; row < CH; row++)
      for (int tap = 0; tap < 4; tap++)
        windows[row * 4 + tap] = row + tap;
    NSMutableArray *buf = [NSMutableArray array];
    auto append = [&](const void *x, size_t n) {
      [buf addObject:[dev newBufferWithBytes:x
                                      length:n
                                     options:MTLResourceStorageModeShared]];
    };
    append(proj.data(), proj.size() * 2);
    append(alpha.data(), alpha.size() * 2);
    append(beta.data(), beta.size() * 2);
    append(history.data(), history.size() * 2);
    append(weight.data(), weight.size() * 2);
    append(al.data(), al.size() * 2);
    append(dt.data(), dt.size() * 2);
    append(windows.data(), windows.size() * 4);
    append(slot.data(), slot.size() * 4);
    Params p = {CH, NK, H, D, D, 4, 1, 0, 1e-6f, 0, 0};
    append(&p, sizeof(p));
    for (size_t n :
         {size_t(R) * NK * D * 2, size_t(R) * NK * D * 2, size_t(R) * H * D * 2,
          size_t(R) * H * 4, size_t(R) * H * 2})
      [buf addObject:[dev newBufferWithLength:n
                                      options:MTLResourceStorageModeShared]];
    NSMutableArray *times = [NSMutableArray array];
    for (int run = 0; run < 4; run++) {
      double ms = 0;
      for (int chunk = 0; chunk < 2; chunk++) {
        auto cb = [queue commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:pipe];
        for (NSUInteger i = 0; i < buf.count; i++) {
          size_t off = 0;
          if (i == 0)
            off = size_t(chunk) * CH * C * 2;
          if (i == 1 || i == 2 || i == 14)
            off = size_t(chunk) * CH * H * 2;
          if (i == 3)
            off = chunk * 3 * C * 2;
          if (i == 10 || i == 11)
            off = size_t(chunk) * CH * NK * D * 2;
          if (i == 12)
            off = size_t(chunk) * CH * H * D * 2;
          if (i == 13)
            off = size_t(chunk) * CH * H * 4;
          [e setBuffer:buf[i] offset:off atIndex:i];
        }
        [e dispatchThreadgroups:MTLSizeMake(1, 80, CH)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
          return 5;
        ms += 1000 * (cb.GPUEndTime - cb.GPUStartTime);
      }
      if (run)
        [times addObject:@(ms)];
    }
    NSMutableDictionary *result = [NSMutableDictionary dictionary];
    for (auto item : {std::pair<const char *, int>("gdn.q", 10),
                      {"gdn.k", 11},
                      {"gdn.v", 12},
                      {"gdn.decay", 13},
                      {"gdn.beta", 14}}) {
      id<MTLBuffer> ob = buf[item.second];
      auto expected = load<uint8_t>(dir + "/" + item.first + ".bin");
      size_t count = 0;
      if (item.second == 13) {
        auto a = (uint32_t *)ob.contents;
        for (size_t i = 0; i < ob.length / 4; i++)
          count += a[i] != ((uint32_t *)expected.data())[i];
      } else {
        auto a = (uint16_t *)ob.contents;
        for (size_t i = 0; i < ob.length / 2; i++)
          count += a[i] != ((uint16_t *)expected.data())[i];
      }
      result[@(item.first)] = @(count);
      save(prefix + "." + item.first + ".bin", ob.contents, ob.length);
    }
    if (observe) {
      // Native primitive samples compiled separately under the identical math
      // options.
      NSString *unary =
          @"#include <metal_stdlib>\nusing namespace metal;\nkernel void "
          @"unary(device const float*x[[buffer(0)]],device "
          @"float*y[[buffer(1)]],constant uint&kind[[buffer(2)]],uint "
          @"i[[thread_position_in_grid]]){y[i]=kind==0?exp(x[i]):log(x[i]);}";
      if (mode == 2) {
        NSMutableString *u =
            [[@"#include <metal_stdlib>\nusing namespace metal;\n"
                stringByAppendingString:
                    @((q27_test::metal_exp2_source() +
                       q27_test::metal_log_source() +
                       "inline float tf_exp(float x){return "
                       "tf_portable_exp2(x*1.4426950408889634074f);}\n")
                          .c_str())] mutableCopy];
        [u appendString:unary];
        [u replaceOccurrencesOfString:@"?exp(x[i]):log(x[i])"
                           withString:@"?tf_exp(x[i]):tf_portable_log(x[i])"
                              options:0
                                range:NSMakeRange(0, u.length)];
        unary = u;
      }
      auto ul = [dev newLibraryWithSource:unary options:opt error:&err];
      auto up = [dev
          newComputePipelineStateWithFunction:[ul newFunctionWithName:@"unary"]
                                        error:&err];
      auto sample = [&](const std::vector<float> &x, uint32_t kind) {
        auto xb = [dev newBufferWithBytes:x.data()
                                   length:x.size() * 4
                                  options:MTLResourceStorageModeShared],
             yb = [dev newBufferWithLength:x.size() * 4
                                   options:MTLResourceStorageModeShared];
        auto cb = [queue commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:up];
        [e setBuffer:xb offset:0 atIndex:0];
        [e setBuffer:yb offset:0 atIndex:1];
        [e setBytes:&kind length:4 atIndex:2];
        [e dispatchThreads:MTLSizeMake(x.size(), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::vector<float> y(x.size());
        memcpy(y.data(), yb.contents, x.size() * 4);
        return y;
      };
      std::vector<float> x(65536);
      for (int i = 0; i < 65536; i++)
        x[i] = fp(i);
      auto expbf = sample(x, 0);
      save(prefix + ".expbf.f32", expbf.data(), expbf.size() * 4);
      size_t exp_primitive_diff = 0, log_primitive_diff = 0,
             decay_exp_primitive_diff = 0;
      auto expfn = [&](float x) {
        if (mode == 2)
          exp_primitive_diff +=
              q27_test::bits(q27_test::portable_exp2(
                  x * 1.4426950408889634074f)) != q27_test::bits(expbf[bf(x)]);
        return mode == 2 ? q27_test::portable_exp2(x * 1.4426950408889634074f)
                         : expbf[bf(x)];
      };
      std::vector<float> shift(R * H), logarg(R * H), darg(R * H);
      for (int row = 0; row < R; row++)
        for (int h = 0; h < H; h++) {
          int i = row * H + h;
          shift[i] = fp(bf(fp(alpha[i]) + fp(dt[h])));
          logarg[i] = 1.f + expfn(-std::abs(shift[i]));
        }
      auto logs = sample(logarg, 1);
      if (mode == 2)
        for (size_t i = 0; i < logs.size(); i++) {
          float v = q27_test::tf_portable_log(logarg[i]);
          log_primitive_diff += q27_test::bits(v) != q27_test::bits(logs[i]);
          logs[i] = v;
        }
      for (int row = 0; row < R; row++)
        for (int h = 0; h < H; h++) {
          int i = row * H + h;
          float sp = fp(bf(std::max(shift[i], 0.f) + logs[i]));
          darg[i] = -expfn(fp(al[h])) * sp;
        }
      auto decay = sample(darg, 0);
      if (mode == 2)
        for (size_t i = 0; i < decay.size(); i++) {
          float v = q27_test::portable_exp2(darg[i] * 1.4426950408889634074f);
          decay_exp_primitive_diff +=
              q27_test::bits(v) != q27_test::bits(decay[i]);
          decay[i] = v;
        }
      save(prefix + ".logarg.f32", logarg.data(), logarg.size() * 4);
      save(prefix + ".log.f32", logs.data(), logs.size() * 4);
      save(prefix + ".decayarg.f32", darg.data(), darg.size() * 4);
      save(prefix + ".decay.f32", decay.data(), decay.size() * 4);
      auto table = load<uint32_t>(dir + "/rsqrt-binades.u32");
      size_t hq = 0, hk = 0, hd = 0;
      auto dq = (uint16_t *)((id<MTLBuffer>)buf[10]).contents,
           dk = (uint16_t *)((id<MTLBuffer>)buf[11]).contents;
      auto dd = (float *)((id<MTLBuffer>)buf[13]).contents;
      for (size_t i = 0; i < decay.size(); i++)
        hd += q27_test::bits(decay[i]) != q27_test::bits(dd[i]);
      for (int row = 0; row < R; row++)
        for (int head = 0; head < 32; head++) {
          float act[128], lane[32] = {};
          int chunk = row / CH, local = row % CH;
          for (int d = 0; d < 128; d++) {
            int ch = head * 128 + d;
            float conv = 0;
            for (int tap = 0; tap < 4; tap++) {
              int source = local + tap;
              float in =
                  source < 3
                      ? fp(history[(chunk * 3 + source) * C + ch])
                      : fp(proj[(size_t(chunk) * CH + source - 3) * C + ch]);
              conv = std::fma(fp(weight[ch * 4 + tap]), in, conv);
            }
            float rounded = fp(bf(conv));
            float sig = fp(bf(1.f / (1.f + expfn(-rounded))));
            act[d] = fp(bf(rounded * sig));
            lane[d / 4] = std::fma(act[d], act[d], lane[d / 4]);
          }
          for (int step = 1; step < 32; step *= 2)
            for (int l = 0; l < 32; l += 2 * step)
              lane[l] = lane[l] + lane[l + step];
          float arg = lane[0] / 128.f + 1e-6f, inv;
          if (mode)
            inv = q27_test::rne_rsqrt(arg);
          else {
            uint32_t u = q27_test::bits(arg);
            int e = int(u >> 23) - 127, scale = e >= 0 ? e / 2 : (e - 1) / 2;
            uint32_t z = (u & 0x7fffff) | ((127 + e - 2 * scale) << 23);
            inv = std::ldexp(q27_test::value(table[z - 0x3f800000]), -scale);
          }
          float scale =
              head < 16
                  ? fp(bf(1.f / 128.f))
                  : fp(bf(mode
                              ? q27_test::rne_rsqrt(128.f)
                              : q27_test::value(table[0x40000000 - 0x3f800000] -
                                                (3 << 23))));
          for (int d = 0; d < 128; d++) {
            size_t i = (size_t(row) * 16 + head % 16) * 128 + d;
            uint16_t y = bf(scale * fp(bf(act[d] * inv)));
            if (head < 16)
              hq += y != dq[i];
            else
              hk += y != dk[i];
          }
        }
      result[@"exp_primitive_diff"] = @(exp_primitive_diff);
      result[@"log_primitive_diff"] = @(log_primitive_diff);
      result[@"decay_exp_primitive_diff"] = @(decay_exp_primitive_diff);
      result[@"host_q_diff"] = @(hq);
      result[@"host_k_diff"] = @(hk);
      result[@"host_decay_diff"] = @(hd);
    }
    result[@"mode"] = @(mode);
    result[@"observed"] = @(observe);
    result[@"gpu_ms"] = times;
    [s writeToFile:@((prefix + ".metal").c_str())
        atomically:YES
          encoding:NSUTF8StringEncoding
             error:&err];
    [[NSJSONSerialization dataWithJSONObject:result
                                     options:NSJSONWritingPrettyPrinted
                                       error:&err]
        writeToFile:@((prefix + ".json").c_str())
         atomically:YES];
    NSLog(@"%@", result);
    return 0;
  }
}
