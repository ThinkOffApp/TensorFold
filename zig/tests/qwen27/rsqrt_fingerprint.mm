// Test-only exhaustive two-binade Metal rsqrt dump and host formula comparison.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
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
// For x in [1,4), y is in (0.5,1]. Check rounding boundaries exactly:
// x=M*2^(E-150), midpoint=Z*2^-25, hence x*midpoint^2=M*Z^2*2^(E-200).
// The integer product has at most 75 bits and fits unsigned __int128.
static float rounded_rsqrt(uint32_t x, float candidate) {
  uint32_t u = bits(candidate) - 0x3f000000u + (1u << 23);
  unsigned __int128 m = (x & 0x7fffffu) | (1u << 23);
  unsigned __int128 one = (unsigned __int128)1 << (200 - (x >> 23));
  unsigned __int128 upper = 2u * u + 1, lower = 2u * u - 1;
  if (m * upper * upper < one || (m * upper * upper == one && (u & 1)))
    ++u;
  else if (m * lower * lower > one || (m * lower * lower == one && (u & 1)))
    --u;
  upper = 2u * u + 1;
  lower = 2u * u - 1;
  if (m * lower * lower > one || m * upper * upper < one ||
      ((m * lower * lower == one || m * upper * upper == one) && (u & 1)))
    std::abort();
  return value(0x3f000000u + u - (1u << 23));
}
struct Result {
  const char *name;
  uint64_t misses = 0;
  uint32_t first = 0, maxulp = 0;
};
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2 && argc != 3)
      return 2;
    int mode = argc == 3 ? atoi(argv[2]) : 0;
    if (mode < 0 || mode > 4)
      return 2;
    NSString *prefix = @(argv[1]);
    NSError *error = nil;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    NSString *source = @"#include <metal_stdlib>\nusing namespace metal;kernel "
                       @"void dump(device uint* out[[buffer(0)]],uint "
                       @"i[[thread_position_in_grid]]){float "
                       @"x=as_type<float>(0x3f800000u+i);out[i]=as_type<uint>("
                       @"metal::rsqrt(x));}";
    if (mode == 1 || mode == 3)
      source = [source
          stringByReplacingOccurrencesOfString:@"metal::rsqrt(x)"
                                    withString:@"1.0f / metal::sqrt(x)"];
    if (mode == 4)
      source =
          [source stringByReplacingOccurrencesOfString:@"metal::rsqrt(x)"
                                            withString:@"precise::rsqrt(x)"];
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    opts.mathFloatingPointFunctions = (mode == 2 || mode == 3)
                                          ? MTLMathFloatingPointFunctionsPrecise
                                          : MTLMathFloatingPointFunctionsFast;
    NSInteger major =
        NSProcessInfo.processInfo.operatingSystemVersion.majorVersion;
    opts.languageVersion =
        (MTLLanguageVersion)((major >= 26 ? 4 : 3) << 16 | (major >= 27   ? 1
                                                            : major >= 26 ? 0
                                                                          : 2));
    id<MTLLibrary> lib = [d newLibraryWithSource:source
                                         options:opts
                                           error:&error];
    if (!lib) {
      NSLog(@"%@", error);
      return 3;
    }
    id<MTLComputePipelineState> pipe =
        [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"dump"]
                                         error:&error];
    if (!pipe)
      return 4;
    const uint32_t n = 1u << 24;
    id<MTLBuffer> out = [d newBufferWithLength:size_t(n) * 4
                                       options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [d newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipe];
    [e setBuffer:out offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
      NSLog(@"%@", cb.error);
      return 5;
    }
    if (![[NSData dataWithBytes:out.contents length:out.length]
            writeToFile:[prefix stringByAppendingString:@".u32"]
             atomically:YES])
      return 6;
    [source writeToFile:[prefix stringByAppendingString:@".metal"]
             atomically:YES
               encoding:NSUTF8StringEncoding
                  error:&error];
    std::vector<Result> r = {{"Correctly rounded (integer midpoint verified)"},
                             {"FP32 reciprocal of sqrt"},
                             {"FP32 sqrt of reciprocal"},
                             {"ARM estimate"},
                             {"ARM estimate plus one rsqrts step"},
                             {"ARM estimate plus two rsqrts steps"},
                             {"ARM estimate plus one FMA Newton step"},
                             {"ARM estimate plus two FMA Newton steps"},
                             {"FP32 reciprocal-sqrt plus one FMA correction"},
                             {"FP64-derived plus one FMA correction"},
                             {"ARM estimate plus one split Newton step"},
                             {"ARM estimate plus two split Newton steps"}};
    const uint32_t *want = (uint32_t *)out.contents;
    uint64_t fp64_rounding_corrections = 0;
    for (uint32_t i = 0; i < n; i++) {
      float x = value(0x3f800000 + i), a = float(1.0 / std::sqrt(double(x))),
            b = 1.0f / std::sqrt(x), c = std::sqrt(1.0f / x);
      float rounded = rounded_rsqrt(0x3f800000 + i, a);
      fp64_rounding_corrections += bits(rounded) != bits(a);
      a = rounded;
      float32x2_t vx = vdup_n_f32(x), est = vrsqrte_f32(vx);
      float y = vget_lane_f32(est, 0);
      float32x2_t arm1 = vmul_f32(est, vrsqrts_f32(vmul_f32(vx, est), est));
      float32x2_t arm2 = vmul_f32(arm1, vrsqrts_f32(vmul_f32(vx, arm1), arm1));
      auto newton = [&](float t) {
        return t * std::fma(-0.5f * x, t * t, 1.5f);
      };
      auto correct = [&](float t) {
        return std::fma(0.5f * t, std::fma(-x, t * t, 1.0f), t);
      };
      auto split = [&](float t) { return t * (1.5f - (0.5f * x) * (t * t)); };
      float f = newton(y), g = newton(f), s = split(y), t = split(s);
      float got[] = {a,
                     b,
                     c,
                     y,
                     vget_lane_f32(arm1, 0),
                     vget_lane_f32(arm2, 0),
                     f,
                     g,
                     correct(b),
                     correct(a),
                     s,
                     t};
      for (size_t j = 0; j < r.size(); j++) {
        uint32_t u = bits(got[j]);
        if (u != want[i]) {
          if (!r[j].misses)
            r[j].first = 0x3f800000 + i;
          r[j].misses++;
          r[j].maxulp =
              std::max(r[j].maxulp, u > want[i] ? u - want[i] : want[i] - u);
        }
      }
    }
    FILE *f = fopen(
        [[prefix stringByAppendingString:@".json"] fileSystemRepresentation],
        "w");
    if (!f)
      return 7;
    fprintf(f,
            "{\"device\":\"%s\",\"first_input_bits\":\"3f800000\",\"end_input_"
            "bits_exclusive\":\"40800000\",\"inputs\":%u,\"math_mode\":"
            "\"safe\",\"math_functions\":\"%s\",\"mode\":%d,\"models\":[",
            d.name.UTF8String, n, (mode == 2 || mode == 3) ? "precise" : "fast",
            mode);
    for (size_t j = 0; j < r.size(); j++)
      fprintf(f,
              "%s{\"name\":\"%s\",\"misses\":%llu,\"first_input_bits\":\"%"
              "08x\",\"max_ulp\":%u}",
              j ? "," : "", r[j].name, (unsigned long long)r[j].misses,
              r[j].first, r[j].maxulp);
    fprintf(f,
            "],\"fp64_rounding_corrections\":%llu,\"rounding_verification\":"
            "\"exact integer midpoint inequalities on [1,4)\"}\n",
            (unsigned long long)fp64_rounding_corrections);
    fclose(f);
    puts([[prefix stringByAppendingString:@".json"] UTF8String]);
    return 0;
  }
}
