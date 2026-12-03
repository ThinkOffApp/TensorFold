#include "portable_exp2.h"
// Test-only replay of the captured M5 prompt kernel, without projections or
// RoPE.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
static float fp(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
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
struct Args {
  int start, rows, chunks, rp, key_stride, value_stride;
  float scale2;
  int kv_heads;
};
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 6)
      return 2;
    std::string dir = argv[1];
    NSString *root = @(argv[2]);
    int rows = atoi(argv[3]), mode = atoi(argv[5]);
    NSString *prefix = @(argv[4]);
    if (rows < 1 || rows > 4096 || rows % 128 || mode < 0 || mode > 2)
      return 2;
    auto q = read<uint16_t>(dir + "/query.bin"),
         k = read<uint16_t>(dir + "/key.bin"),
         v = read<uint16_t>(dir + "/value.bin"),
         want = read<uint16_t>(dir + "/expected.bin");
    if (q.size() < size_t(rows) * 6144 || k.size() < size_t(rows) * 1024 ||
        v.size() < size_t(rows) * 1024 || want.size() < size_t(rows) * 6144)
      return 3;
    for (auto b : v)
      if ((b & 0x7f80) == 0x7f80)
        return 4;
    NSError *error = nil;
    NSMutableString *source = [NSMutableString
        stringWithString:
            @"#define Q27_G 6\n#define Q27_KVH 4\n#define Q27_JOIN 0\n"];
    for (NSString *path in @[
           @"qwen27/glue.metal", @"qwen27/attention_mpp.metal",
           @"qwen27/attention_io.metal", @"core/prompt_pick.metal",
           @"qwen27/attention_prompt.metal"
         ]) {
      NSString *s = [NSString
          stringWithContentsOfFile:[root stringByAppendingPathComponent:path]
                          encoding:NSUTF8StringEncoding
                             error:&error];
      if (!s) {
        NSLog(@"%@", error);
        return 5;
      }
      [source appendString:s];
      [source appendString:@"\n"];
    }
    if (mode == 2) {
      [source insertString:[@"#include <metal_stdlib>\nusing namespace metal;\n"
                               stringByAppendingString:
                                   @(q27_test::metal_exp2_source().c_str())]
                   atIndex:0];
      [source replaceOccurrencesOfString:@"fast::exp2("
                              withString:@"tf_portable_exp2("
                                 options:0
                                   range:NSMakeRange(0, source.length)];
    }
    if (mode == 1)
      [source replaceOccurrencesOfString:@"fast::exp2("
                              withString:@"precise::exp2("
                                 options:0
                                   range:NSMakeRange(0, source.length)];
    [source writeToFile:[prefix stringByAppendingString:@".metal"]
             atomically:YES
               encoding:NSUTF8StringEncoding
                  error:&error];
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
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
      return 6;
    }
    id<MTLComputePipelineState> partial =
        [d newComputePipelineStateWithFunction:
                [lib newFunctionWithName:@"q27_attn_prompt_8"]
                                         error:&error];
    if (!partial) {
      NSLog(@"%@", error);
      return 7;
    }
    id<MTLComputePipelineState> merge =
        [d newComputePipelineStateWithFunction:
                [lib newFunctionWithName:@"q27_attn_prompt_merge_single"]
                                         error:&error];
    if (!merge) {
      NSLog(@"%@", error);
      return 8;
    }
    std::vector<uint16_t> kh(size_t(rows) * 1024), vh(kh.size());
    for (int hk = 0; hk < 4; hk++)
      for (int row = 0; row < rows; row++) {
        memcpy(kh.data() + (size_t(hk) * rows + row) * 256,
               k.data() + size_t(row) * 1024 + hk * 256, 512);
        memcpy(vh.data() + (size_t(hk) * rows + row) * 256,
               v.data() + size_t(row) * 1024 + hk * 256, 512);
      }
    id<MTLBuffer> kb = [d newBufferWithBytes:kh.data()
                                      length:kh.size() * 2
                                     options:MTLResourceStorageModeShared],
                  vb = [d newBufferWithBytes:vh.data()
                                      length:vh.size() * 2
                                     options:MTLResourceStorageModeShared];
    uint64_t ptrs[] = {kb.gpuAddress, vb.gpuAddress};
    id<MTLBuffer> cache = [d newBufferWithBytes:ptrs
                                         length:sizeof(ptrs)
                                        options:MTLResourceStorageModeShared],
                  out = [d newBufferWithLength:size_t(rows) * 6144 * 2
                                       options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [d newCommandQueue];
    NSMutableArray *timings = [NSMutableArray array];
    for (int start = 0; start < rows; start += 2048) {
      int take = std::min(2048, rows - start), rp = take * 6,
          chunks = (start + take + 511) / 512;
      std::vector<uint16_t> qa(size_t(4) * rp * 256);
      for (int hk = 0; hk < 4; hk++)
        for (int row = 0; row < take; row++)
          for (int h = 0; h < 6; h++)
            memcpy(qa.data() + (size_t(hk) * rp + row * 6 + h) * 256,
                   q.data() + size_t(start + row) * 6144 + (hk * 6 + h) * 256,
                   512);
      id<MTLBuffer> qb = [d newBufferWithBytes:qa.data()
                                        length:qa.size() * 2
                                       options:MTLResourceStorageModeShared];
      size_t cells = size_t(4) * chunks * rp;
      id<MTLBuffer> po = [d newBufferWithLength:cells * 256 * 4
                                        options:MTLResourceStorageModeShared],
                    pm = [d newBufferWithLength:cells * 4
                                        options:MTLResourceStorageModeShared],
                    pl = [d newBufferWithLength:cells * 4
                                        options:MTLResourceStorageModeShared];
      Args a = {start,
                take,
                chunks,
                rp,
                rows * 256,
                rows * 256,
                float(0.0625 * 1.4426950408889634074),
                4};
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:partial];
      [e setBuffer:qb offset:0 atIndex:0];
      [e setBuffer:cache offset:0 atIndex:1];
      [e setBytes:&a length:sizeof(a) atIndex:2];
      [e setBuffer:po offset:0 atIndex:3];
      [e setBuffer:pm offset:0 atIndex:4];
      [e setBuffer:pl offset:0 atIndex:5];
      [e useResource:kb usage:MTLResourceUsageRead];
      [e useResource:vb usage:MTLResourceUsageRead];
      [e dispatchThreadgroups:MTLSizeMake(4, chunks, ((rp + 15) / 16 + 3) / 4)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
      [e setComputePipelineState:merge];
      [e setBuffer:po offset:0 atIndex:0];
      [e setBuffer:pm offset:0 atIndex:1];
      [e setBuffer:pl offset:0 atIndex:2];
      [e setBytes:&a length:sizeof(a) atIndex:3];
      [e setBuffer:out offset:size_t(start) * 6144 * 2 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(4, rp, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) {
        NSLog(@"%@", cb.error);
        return 9;
      }
      [timings addObject:@(1000 * (cb.GPUEndTime - cb.GPUStartTime))];
      if (rows == 128) {
        std::vector<float> mm(size_t(rows) * 24), ll(mm.size()),
            oo(size_t(rows) * 6144);
        auto m = (float *)pm.contents, l = (float *)pl.contents,
             o = (float *)po.contents;
        for (int t = 0; t < rows; t++)
          for (int h = 0; h < 24; h++) {
            size_t task = size_t(t) * 24 + h,
                   idx = (size_t(h / 6) * chunks) * rp + t * 6 + h % 6;
            mm[task] = m[idx];
            ll[task] = l[idx];
            memcpy(oo.data() + task * 256, o + idx * 256, 1024);
          }
        auto save = [&](const char *suffix, const std::vector<float> &v) {
          std::ofstream f(std::string(argv[4]) + suffix, std::ios::binary);
          f.write((char *)v.data(), v.size() * 4);
        };
        save(".partial.m.f32", mm);
        save(".partial.l.f32", ll);
        save(".partial.o.f32", oo);
      }
    }
    auto got = (uint16_t *)out.contents;
    size_t count = 0, first = size_t(-1);
    double maxabs = 0;
    for (size_t i = 0; i < size_t(rows) * 6144; i++) {
      if (got[i] != want[i]) {
        count++;
        if (first == size_t(-1))
          first = i;
      }
      maxabs = std::max(maxabs, std::abs(double(fp(got[i])) - fp(want[i])));
    }
    [[NSData dataWithBytes:out.contents length:out.length]
        writeToFile:[prefix stringByAppendingString:@".bf16"]
         atomically:YES];
    NSDictionary *result = @{
      @"rows" : @(rows),
      @"mode" : @(mode),
      @"count" : @(count),
      @"total" : @(size_t(rows) * 6144),
      @"first_index" : @(first == size_t(-1) ? -1LL : (long long)first),
      @"max_abs" : @(maxabs),
      @"gpu_command_buffer_ms" : timings
    };
    [[NSJSONSerialization dataWithJSONObject:result
                                     options:NSJSONWritingPrettyPrinted
                                       error:&error]
        writeToFile:[prefix stringByAppendingString:@".json"]
         atomically:YES];
    printf("rows=%d mode=%d differences=%zu maxabs=%g\n", rows, mode, count,
           maxabs);
    return 0;
  }
}
