// Real qk source plus a separate pre-BF16 observer; synthetic
// codes/scales/biases.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
static float fp(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static uint16_t bf(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 6)
      return 2;
    NSString *prefix = @(argv[1]);
    NSString *path = @(argv[2]);
    int k = atoi(argv[3]);
    bool pairs = strcmp(argv[4], "pairs") == 0;
    float tiny = strtof(argv[5], nullptr);
    if (k < 64 || k % 64 || pairs && k != 64 || fp(bf(tiny)) != tiny)
      return 3;
    int rows = pairs ? k * k : k, n = 32, groups = k / 64;
    NSError *error = nil;
    NSMutableString *src =
        [[NSString stringWithContentsOfFile:path
                                   encoding:NSUTF8StringEncoding
                                      error:&error] mutableCopy];
    if (!src)
      return 4;
    NSString *signature = @"constant tf_qk_args& p [[buffer(5)]],";
    if ([src rangeOfString:signature].location == NSNotFound)
      return 5;
    [src replaceOccurrencesOfString:signature
                         withString:@"constant tf_qk_args& p [[buffer(5)]], "
                                    @"device float* OBS [[buffer(6)]],"
                            options:0
                              range:NSMakeRange(0, src.length)];
    NSString *store = @"*(device vec<bfloat, 4>*)(out + n0 + 16 * s) = four;";
    if ([src rangeOfString:store].location == NSNotFound)
      return 6;
    [src replaceOccurrencesOfString:store
                         withString:
                             @"*(device float4*)(OBS + "
                             @"(size_t)m*p.n+n0+16*s)=float4(C[tf_qk_kept(k,s,"
                             @"0)],C[tf_qk_kept(k,s,1)],C[tf_qk_kept(k,s,2)],C["
                             @"tf_qk_kept(k,s,3)]); *(device "
                             @"vec<bfloat,4>*)(out+n0+16*s)=four;"
                            options:0
                              range:NSMakeRange(0, src.length)];
    [src insertString:@"#define TF_SK 1\n#define TF_ROWS 32\n" atIndex:0];
    [src writeToFile:[prefix stringByAppendingString:@".metal"]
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
    id<MTLLibrary> lib = [d newLibraryWithSource:src options:opts error:&error];
    if (!lib) {
      NSLog(@"%@", error);
      return 7;
    }
    id<MTLComputePipelineState> pipe = [d
        newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tf_qk"]
                                      error:&error];
    if (!pipe) {
      NSLog(@"%@", error);
      return 8;
    }
    std::vector<uint16_t> x(size_t(rows) * k, bf(tiny));
    for (int r = 0; r < rows; r++) {
      if (pairs) {
        int p = r / k, q = r % k;
        x[size_t(r) * k + p] = bf(1);
        x[size_t(r) * k + q] = bf(-1);
      } else
        x[size_t(r) * k + r] = bf(1);
    }
    std::vector<uint32_t> w(size_t(n) * k / 8, 0x11111111),
        sb(size_t(n) * groups, 0x3f80);
    std::vector<float> sums(size_t(groups) * rows);
    for (int g = 0; g < groups; g++)
      for (int r = 0; r < rows; r++) {
        float sum = 0;
        for (int j = 0; j < 64; j++)
          sum += fp(x[size_t(r) * k + g * 64 + j]);
        sums[size_t(g) * rows + r] = sum;
      }
    int args[] = {rows, k, n, groups, rows};
    NSMutableArray *buffers = [NSMutableArray array];
    [buffers addObject:[d newBufferWithBytes:x.data()
                                      length:x.size() * 2
                                     options:MTLResourceStorageModeShared]];
    [buffers addObject:[d newBufferWithBytes:w.data()
                                      length:w.size() * 4
                                     options:MTLResourceStorageModeShared]];
    [buffers addObject:[d newBufferWithBytes:sb.data()
                                      length:sb.size() * 4
                                     options:MTLResourceStorageModeShared]];
    [buffers addObject:[d newBufferWithBytes:sums.data()
                                      length:sums.size() * 4
                                     options:MTLResourceStorageModeShared]];
    [buffers addObject:[d newBufferWithLength:size_t(rows) * n * 2
                                      options:MTLResourceStorageModeShared]];
    [buffers addObject:[d newBufferWithBytes:args
                                      length:sizeof(args)
                                     options:MTLResourceStorageModeShared]];
    [buffers addObject:[d newBufferWithLength:size_t(rows) * n * 4
                                      options:MTLResourceStorageModeShared]];
    id<MTLCommandQueue> queue = [d newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    for (NSUInteger i = 0; i < buffers.count; i++)
      [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc dispatchThreadgroups:MTLSizeMake(1, (rows + 31) / 32, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
      NSLog(@"%@", cb.error);
      return 9;
    }
    id<MTLBuffer> y = buffers[4], obs = buffers[6];
    uint16_t *yy = (uint16_t *)y.contents;
    float *v = (float *)obs.contents;
    size_t column_diff = 0, observer_bf16_diff = 0;
    NSMutableArray *values = [NSMutableArray array];
    for (int r = 0; r < rows; r++) {
      [values addObject:@(v[r * n])];
      for (int c = 0; c < n; c++) {
        column_diff += memcmp(v + r * n, v + r * n + c, 4) != 0;
        observer_bf16_diff += bf(v[r * n + c]) != yy[r * n + c];
      }
    }
    for (NSArray *pair in @[ @[ @4, @".bf16" ], @[ @6, @".f32" ] ]) {
      id<MTLBuffer> b = buffers [[pair[0] unsignedIntegerValue]];
      if (![[NSData dataWithBytes:b.contents length:b.length]
              writeToFile:[prefix stringByAppendingString:pair[1]]
               atomically:YES])
        return 10;
    }
    NSDictionary *result = @{
      @"device" : d.name,
      @"k" : @(k),
      @"rows" : @(rows),
      @"tiny" : @(tiny),
      @"pairs" : @(pairs),
      @"column_differences" : @(column_diff),
      @"observer_bf16_differences" : @(observer_bf16_diff),
      @"values" : values
    };
    NSData *json =
        [NSJSONSerialization dataWithJSONObject:result
                                        options:NSJSONWritingPrettyPrinted
                                          error:&error];
    [json writeToFile:[prefix stringByAppendingString:@".json"] atomically:YES];
    puts([[prefix stringByAppendingString:@".json"] UTF8String]);
    return column_diff || observer_bf16_diff ? 11 : 0;
  }
}
