#include "portable_trig.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
template <class T> std::vector<T> load(std::string p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f)
    exit(3);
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
float fl(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}
uint32_t bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}
uint16_t bf(float f) {
  uint32_t u = bits(f);
  return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
struct Rope {
  uint32_t width, heads, rows, rotary, activation;
  float theta;
  uint32_t h_end, w_end, plane;
  float yarn_scale, yarn_freq[32];
};
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 6)
      return 2;
    std::string dir = argv[1], prefix = argv[3];
    int mode = atoi(argv[4]), rows = atoi(argv[5]);
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:@(argv[2])
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
    if (!src) {
      NSLog(@"%@", err);
      return 3;
    }
    src = [src
        substringToIndex:[src rangeOfString:@"struct QkNormRope"].location];
    NSMutableString *s = [src mutableCopy];
    [s appendString:@"\nkernel void dump(constant Rope&a[[buffer(0)]],device "
                    @"float*out[[buffer(1)]],uint "
                    @"i[[thread_position_in_grid]]){if(i>=a.rows*32)return;"
                    @"uint d=i%32;float "
                    @"f=pow(a.theta,-float(d)/32.0f),x=float(i/"
                    @"32)*f;out[4*i]=f;out[4*i+1]=x;out[4*i+2]=cos(x);out[4*i+"
                    @"3]=sin(x);}\n"];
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
    auto queue = [dev newCommandQueue];
    auto dp = [dev
        newComputePipelineStateWithFunction:[lib newFunctionWithName:@"dump"]
                                      error:&err];
    auto dump = [dev newBufferWithLength:rows * 32 * 4 * 4
                                 options:MTLResourceStorageModeShared];
    Rope a = {256, 24, (uint32_t)rows, 64, 0, 10000000.f,
              24,  24, (uint32_t)rows, 0,  {}};
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:dp];
    [e setBytes:&a length:sizeof(a) atIndex:0];
    [e setBuffer:dump offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake(rows * 32, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    save(prefix + ".native.f32", dump.contents, dump.length);
    float *table = (float *)dump.contents;
    float freq[32];
    for (int i = 0; i < 32; i++)
      freq[i] = table[4 * i];
    save(prefix + ".frequencies.f32", freq, sizeof(freq));
    if (mode == 2) {
      [s insertString:[@"#include <metal_stdlib>\nusing namespace metal;\n"
                          stringByAppendingString:
                              @(q27_test::metal_trig_source().c_str())]
              atIndex:0];
      [s replaceOccurrencesOfString:@"pow(a.theta, -float(d) / float(pairs))"
                         withString:@"a.yarn_freq[d]"
                            options:0
                              range:NSMakeRange(0, s.length)];
      [s replaceOccurrencesOfString:@"cos(angle)"
                         withString:@"tf_trig(angle,1)"
                            options:0
                              range:NSMakeRange(0, s.length)];
      [s replaceOccurrencesOfString:@"sin(angle)"
                         withString:@"tf_trig(angle,0)"
                            options:0
                              range:NSMakeRange(0, s.length)];
      lib = [dev newLibraryWithSource:s options:opt error:&err];
      if (!lib) {
        NSLog(@"%@", err);
        return 5;
      }
      memcpy(a.yarn_freq, freq, sizeof(freq));
    }
    size_t primitive_diff = 0;
    if (mode == 2) {
      NSString *ds = [@"#include <metal_stdlib>\nusing namespace metal;\n"
          stringByAppendingString:@(q27_test::metal_trig_source().c_str())];
      ds = [ds
          stringByAppendingString:
              @"kernel void tr(device const float*in[[buffer(0)]],device "
              @"float*out[[buffer(1)]],uint "
              @"i[[thread_position_in_grid]]){float "
              @"x=in[4*i+1];out[2*i]=tf_trig(x,1);out[2*i+1]=tf_trig(x,0);}"];
      auto tl = [dev newLibraryWithSource:ds options:opt error:&err];
      auto tp = [dev
          newComputePipelineStateWithFunction:[tl newFunctionWithName:@"tr"]
                                        error:&err];
      auto tb = [dev newBufferWithLength:rows * 32 * 2 * 4
                                 options:MTLResourceStorageModeShared];
      cb = [queue commandBuffer];
      e = [cb computeCommandEncoder];
      [e setComputePipelineState:tp];
      [e setBuffer:dump offset:0 atIndex:0];
      [e setBuffer:tb offset:0 atIndex:1];
      [e dispatchThreads:MTLSizeMake(rows * 32, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      float *tv = (float *)tb.contents;
      for (int i = 0; i < rows * 32; i++)
        for (int j = 0; j < 2; j++)
          primitive_diff += bits(tv[2 * i + j]) !=
                            bits(q27_test::tf_trig(table[4 * i + 1], 1 - j));
      save(prefix + ".portable-trig.f32", tb.contents, tb.length);
    }
    auto pipe = [dev
        newComputePipelineStateWithFunction:[lib
                                                newFunctionWithName:@"q27_rope"]
                                      error:&err];
    std::vector<int> pos(rows * 3);
    for (int i = 0; i < rows * 3; i++)
      pos[i] = i % rows;
    auto pb = [dev newBufferWithBytes:pos.data()
                               length:pos.size() * 4
                              options:MTLResourceStorageModeShared];
    NSMutableDictionary *results = [NSMutableDictionary dictionary];
    results[@"portable_primitive_diff"] = @(primitive_diff);
    for (auto kind : {std::string("q"), std::string("k")}) {
      a.heads = kind == "q" ? 24 : 4;
      auto x = load<uint16_t>(dir + "/" + kind + "-input.bin"),
           want = load<uint16_t>(dir + "/" + kind + "-expected.bin");
      size_t n = size_t(rows) * a.heads * 256;
      auto xb = [dev newBufferWithBytes:x.data()
                                 length:n * 2
                                options:MTLResourceStorageModeShared],
           yb = [dev newBufferWithLength:n * 2
                                 options:MTLResourceStorageModeShared];
      NSMutableArray *times = [NSMutableArray array];
      for (int run = 0; run < 4; run++) {
        cb = [queue commandBuffer];
        e = [cb computeCommandEncoder];
        [e setComputePipelineState:pipe];
        [e setBuffer:xb offset:0 atIndex:0];
        [e setBuffer:pb offset:0 atIndex:1];
        [e setBytes:&a length:sizeof(a) atIndex:2];
        [e setBuffer:yb offset:0 atIndex:3];
        [e dispatchThreads:MTLSizeMake(256, a.heads, rows)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
          return 6;
        if (run)
          [times addObject:@(1000 * (cb.GPUEndTime - cb.GPUStartTime))];
      }
      auto y = (uint16_t *)yb.contents;
      size_t changed = 0, hostdiff[3] = {};
      float maxabs = 0;
      for (size_t i = 0; i < n; i++) {
        changed += y[i] != want[i];
        maxabs = std::max(maxabs, std::abs(fl(uint32_t(y[i]) << 16) -
                                           fl(uint32_t(want[i]) << 16)));
        unsigned d = i % 256, row = i / (a.heads * 256);
        float v = fl(uint32_t(x[i]) << 16);
        float out[3] = {v, v, v};
        if (d < 64) {
          bool second = d >= 32;
          unsigned pair = d % 32;
          float partner =
              fl(uint32_t(x[i - d + (second ? pair : pair + 32)]) << 16);
          float cs = table[4 * (row * 32 + pair) + 2],
                sn = table[4 * (row * 32 + pair) + 3];
          if (mode == 2) {
            float angle = float(row) * freq[pair];
            cs = q27_test::tf_trig(angle, 1);
            sn = q27_test::tf_trig(angle, 0);
          }
          float pp = partner * sn;
          out[0] = second ? v * cs + pp : v * cs - pp;
          out[1] = std::fma(v, cs, second ? pp : -pp);
          out[2] = std::fma(second ? partner : -partner, sn, v * cs);
        }
        for (int j = 0; j < 3; j++)
          hostdiff[j] += bf(out[j]) != y[i];
      }
      save(prefix + "." + kind + ".bf16", y, n * 2);
      results[@(kind.c_str())] = @{
        @"changed" : @(changed),
        @"total" : @(n),
        @"max_abs" : @(maxabs),
        @"host_separate" : @(hostdiff[0]),
        @"host_value_fma" : @(hostdiff[1]),
        @"host_partner_fma" : @(hostdiff[2]),
        @"gpu_ms" : times
      };
    }
    [s writeToFile:@((prefix + ".metal").c_str())
        atomically:YES
          encoding:NSUTF8StringEncoding
             error:&err];
    [[NSJSONSerialization dataWithJSONObject:results
                                     options:NSJSONWritingPrettyPrinted
                                       error:&err]
        writeToFile:@((prefix + ".json").c_str())
         atomically:YES];
    NSLog(@"%@", results);
    return 0;
  }
}
