#include "portable_exp2.h"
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
uint32_t bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}
struct Params {
  uint32_t rows, nk, nv, dk, dv, taps, slots, flags;
  float eps;
  uint32_t stride, advance;
};
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 5 && argc != 6)
      return 2;
    bool observe = argc == 5;
    std::string dir = argv[1], prefix = argv[3];
    int mode = atoi(argv[4]);
    NSError *err = nil;
    NSString *all = [NSString stringWithContentsOfFile:@(argv[2])
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
    NSString *head = [all
        substringToIndex:[all rangeOfString:@"// Every position"].location];
    NSString *post = [all
        substringFromIndex:[all rangeOfString:@"template <uint C>\ninline void "
                                              @"tf_delta_gdn_post_body"]
                               .location];
    post = [post
        substringToIndex:[post rangeOfString:@"// Projected rows"].location];
    NSMutableString *s = [[head stringByAppendingString:post] mutableCopy];
    [s replaceOccurrencesOfString:@"device bfloat* output,"
                       withString:@"device bfloat* output, device float* "
                                  @"stats, device float* exps,"
                          options:0
                            range:NSMakeRange(0, s.length)];
    [s replaceOccurrencesOfString:@"device bfloat* output [[buffer(4)]],"
                       withString:@"device bfloat* output [[buffer(4)]], "
                                  @"device float* stats [[buffer(5)]], device "
                                  @"float* exps [[buffer(6)]],"
                          options:0
                            range:NSMakeRange(0, s.length)];
    [s replaceOccurrencesOfString:@"p, output, group, lane"
                       withString:@"p, output, stats, exps, group, lane"
                          options:0
                            range:NSMakeRange(0, s.length)];
    [s replaceOccurrencesOfString:
            @"const float inverse = metal::rsqrt(square / float(p.dv) + p.eps);"
                       withString:
                           @"const float inverse = metal::rsqrt(square / "
                           @"float(p.dv) + p.eps); "
                           @"if(lane==0){stats[(row*p.nv+head)*3]=square;stats["
                           @"(row*p.nv+head)*3+1]=square / float(p.dv) + "
                           @"p.eps;stats[(row*p.nv+head)*3+2]=inverse;}"
                          options:0
                            range:NSMakeRange(0, s.length)];
    [s replaceOccurrencesOfString:@"output[at + part] = bfloat(z / (1.0f + "
                                  @"metal::exp(-z)) * normalized);"
                       withString:
                           @"float "
                           @"ev=metal::exp(-z);exps[at+part]=ev;output[at + "
                           @"part] = bfloat(z / (1.0f + ev) * normalized);"
                          options:0
                            range:NSMakeRange(0, s.length)];
    if (mode == 1 || mode == 2)
      [s replaceOccurrencesOfString:@"metal::rsqrt("
                         withString:@"precise::rsqrt("
                            options:0
                              range:NSMakeRange(0, s.length)];
    if (mode == 2) {
      [s insertString:[@"#include <metal_stdlib>\nusing namespace metal;\n"
                          stringByAppendingString:
                              @(q27_test::metal_exp2_source().c_str())]
              atIndex:0];
      [s replaceOccurrencesOfString:@"metal::exp(-z)"
                         withString:
                             @"tf_portable_exp2((-z)*1.4426950408889634074f)"
                            options:0
                              range:NSMakeRange(0, s.length)];
    }
    if (!observe) {
      NSRegularExpression *re = [NSRegularExpression
          regularExpressionWithPattern:@"if\\(lane==0\\)\\{stats[^}]+\\}"
                               options:0
                                 error:&err];
      s = [[re stringByReplacingMatchesInString:s
                                        options:0
                                          range:NSMakeRange(0, s.length)
                                   withTemplate:@""] mutableCopy];
      [s replaceOccurrencesOfString:@"exps[at+part]=ev;"
                         withString:@""
                            options:0
                              range:NSMakeRange(0, s.length)];
    }
    auto dev = MTLCreateSystemDefaultDevice();
    auto opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe;
    opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
    opt.languageVersion = (MTLLanguageVersion)(4 << 16 | 1);
    auto lib = [dev newLibraryWithSource:s options:opt error:&err];
    if (!lib) {
      NSLog(@"%@", err);
      return 3;
    }
    auto pipe = [dev newComputePipelineStateWithFunction:
                         [lib newFunctionWithName:@"tf_delta_gdn_post"]
                                                   error:&err];
    auto y = load<uint16_t>(dir + "/gdn.y.bin"),
         z = load<uint16_t>(dir + "/z.bin"),
         w = load<uint16_t>(dir + "/norm_weight.bin"),
         want = load<uint16_t>(dir + "/mixer.bin");
    Params a = {4096, 16, 48, 128, 128, 4, 1, 0, 1e-6f, 0, 0};
    size_t n = y.size();
    if (n != size_t(a.rows) * 48 * 128 || z.size() != n || w.size() != 128)
      return 4;
    auto yb = [dev newBufferWithBytes:y.data()
                               length:n * 2
                              options:MTLResourceStorageModeShared],
         zb = [dev newBufferWithBytes:z.data()
                               length:n * 2
                              options:MTLResourceStorageModeShared],
         wb = [dev newBufferWithBytes:w.data()
                               length:256
                              options:MTLResourceStorageModeShared],
         ob = [dev newBufferWithLength:n * 2
                               options:MTLResourceStorageModeShared],
         sb = [dev newBufferWithLength:a.rows * 48 * 3 * 4
                               options:MTLResourceStorageModeShared],
         eb = [dev newBufferWithLength:n * 4
                               options:MTLResourceStorageModeShared];
    auto queue = [dev newCommandQueue];
    NSMutableArray *times = [NSMutableArray array];
    for (int run = 0; run < 4; run++) {
      auto cb = [queue commandBuffer];
      auto e = [cb computeCommandEncoder];
      [e setComputePipelineState:pipe];
      [e setBuffer:yb offset:0 atIndex:0];
      [e setBuffer:zb offset:0 atIndex:1];
      [e setBuffer:wb offset:0 atIndex:2];
      [e setBytes:&a length:sizeof(a) atIndex:3];
      [e setBuffer:ob offset:0 atIndex:4];
      [e setBuffer:sb offset:0 atIndex:5];
      [e setBuffer:eb offset:0 atIndex:6];
      [e dispatchThreadgroups:MTLSizeMake(1, 48, a.rows)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted)
        return 5;
      if (run)
        [times addObject:@(1000 * (cb.GPUEndTime - cb.GPUStartTime))];
    }
    auto out = (uint16_t *)ob.contents;
    auto st = (float *)sb.contents, ex = (float *)eb.contents;
    size_t changed = 0, hostdiff = 0, totdiff = 0, poly_diff = 0,
           inverse_diff = 0;
    double maxabs = 0;
    for (size_t row = 0; row < a.rows * 48; row++) {
      if (!observe) {
        for (int d = 0; d < 128; d++) {
          size_t i = row * 128 + d;
          changed += out[i] != want[i];
        }
        continue;
      }
      float lane[32] = {};
      for (int l = 0; l < 32; l++)
        for (int j = 0; j < 4; j++) {
          float v = fp(y[row * 128 + l * 4 + j]);
          lane[l] = std::fma(v, v, lane[l]);
        }
      for (int step = 1; step < 32; step *= 2)
        for (int l = 0; l < 32; l += 2 * step)
          lane[l] = lane[l] + lane[l + step];
      totdiff += bits(lane[0]) != bits(st[row * 3]);
      float inv = mode ? q27_test::rne_rsqrt(st[row * 3 + 1]) : st[row * 3 + 2];
      inverse_diff += bits(inv) != bits(st[row * 3 + 2]);
      for (int d = 0; d < 128; d++) {
        size_t i = row * 128 + d;
        float zz = fp(z[i]);
        float norm = fp(bf(fp(w[d]) * (fp(y[i]) * inv)));
        float ev = ex[i];
        if (mode == 2) {
          float pv = q27_test::portable_exp2((-zz) * 1.4426950408889634074f);
          poly_diff += bits(pv) != bits(ev);
          ev = pv;
        }
        uint16_t hy = bf((zz / (1.f + ev)) * norm);
        hostdiff += hy != out[i];
        changed += out[i] != want[i];
        maxabs = std::max(maxabs, std::abs(double(fp(out[i])) - fp(want[i])));
      }
    }
    save(prefix + ".bf16", out, n * 2);
    save(prefix + ".stats.f32", st, sb.length);
    save(prefix + ".exp.f32", ex, eb.length);
    [s writeToFile:@((prefix + ".metal").c_str())
        atomically:YES
          encoding:NSUTF8StringEncoding
             error:&err];
    NSDictionary *r = @{
      @"mode" : @(mode),
      @"observer" : @(observe),
      @"inverse_diff" : @(inverse_diff),
      @"count" : @(changed),
      @"total" : @(n),
      @"host_diff" : @(hostdiff),
      @"total_diff" : @(totdiff),
      @"poly_exp_diff" : @(poly_diff),
      @"max_abs" : @(maxabs),
      @"gpu_ms" : times
    };
    [[NSJSONSerialization dataWithJSONObject:r
                                     options:NSJSONWritingPrettyPrinted
                                       error:&err]
        writeToFile:@((prefix + ".json").c_str())
         atomically:YES];
    NSLog(@"%@", r);
    return 0;
  }
}
