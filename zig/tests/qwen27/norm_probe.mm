// Test-only copy of the production norm source, with an extra statistics
// output.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 4 || argc > 6)
      return 2;
    int mode = argc >= 5 ? atoi(argv[4]) : 0;
    bool observe = argc != 6;
    if (mode < 0 || mode > 3)
      return 2;
    NSString *dir = @(argv[1]), *kernel = @(argv[2]), *out = @(argv[3]);
    NSError *error = nil;
    NSMutableString *source =
        [[NSString stringWithContentsOfFile:kernel
                                   encoding:NSUTF8StringEncoding
                                      error:&error] mutableCopy];
    if (!source) {
      NSLog(@"%@", error);
      return 3;
    }
    [source replaceOccurrencesOfString:@"Q27_SPECIALIZE"
                            withString:@"constexpr int K=5120;"
                               options:0
                                 range:NSMakeRange(0, source.length)];
    if (observe) {
      [source replaceOccurrencesOfString:@"device float* XS [[buffer(7)]],"
                              withString:@"device float* XS [[buffer(7)]], "
                                         @"device float* stats [[buffer(8)]],"
                                 options:0
                                   range:NSMakeRange(0, source.length)];
      [source
          replaceOccurrencesOfString:
              @"const float inv = metal::rsqrt(total / float(K) + eps[0]);"
                          withString:@"const float inv = metal::rsqrt(total / "
                                     @"float(K) "
                                     @"+ eps[0]); if(t==0){stats[3*m]=total; "
                                     @"stats[3*m+1]=total/float(K)+eps[0]; "
                                     @"stats[3*m+2]=inv;}"
                             options:0
                               range:NSMakeRange(0, source.length)];
    }
    [source insertString:@"#define Q27_XS 64\n" atIndex:0];
    if (mode == 1 || mode == 3)
      [source replaceOccurrencesOfString:@"metal::rsqrt("
                              withString:@"1.0f / metal::sqrt("
                                 options:0
                                   range:NSMakeRange(0, source.length)];
    [source writeToFile:[out stringByAppendingString:@".metal"]
             atomically:YES
               encoding:NSUTF8StringEncoding
                  error:&error];
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    opts.mathFloatingPointFunctions = mode >= 2
                                          ? MTLMathFloatingPointFunctionsPrecise
                                          : MTLMathFloatingPointFunctionsFast;
    NSInteger major =
        NSProcessInfo.processInfo.operatingSystemVersion.majorVersion;
    opts.languageVersion = (MTLLanguageVersion)((major >= 27   ? 4
                                                 : major >= 26 ? 4
                                                               : 3)
                                                    << 16 |
                                                (major >= 27   ? 1
                                                 : major >= 26 ? 0
                                                               : 2));
    id<MTLLibrary> lib = [device newLibraryWithSource:source
                                              options:opts
                                                error:&error];
    if (!lib) {
      NSLog(@"%@", error);
      return 4;
    }
    id<MTLFunction> fn =
        [lib newFunctionWithName:
                 @"custom_kernel_q27_norm_xs_bfloat16_t_bfloat16_t_bfloat16_t_"
                 @"floatc_int32_t_bfloat16_t_bfloat16_t_float"];
    if (!fn)
      return 9;
    id<MTLComputePipelineState> pipe =
        [device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipe) {
      NSLog(@"%@", error);
      return 5;
    }
    NSMutableArray *buffers = [NSMutableArray array];
    for (NSString *name in
         @[ @"input_h.bin", @"input_r.bin", @"norm_weight.bin" ]) {
      NSData *data = [NSData
          dataWithContentsOfFile:[dir stringByAppendingPathComponent:name]];
      if (!data)
        return 6;
      [buffers
          addObject:[device newBufferWithBytes:data.bytes
                                        length:data.length
                                       options:MTLResourceStorageModeShared]];
    }
    id<MTLBuffer> h = buffers[0];
    int rows = (int)(h.length / (5120 * 2));
    float eps = 1e-6f;
    int dims[] = {rows, rows};
    [buffers
        addObject:[device newBufferWithBytes:&eps
                                      length:4
                                     options:MTLResourceStorageModeShared]];
    [buffers
        addObject:[device newBufferWithBytes:dims
                                      length:8
                                     options:MTLResourceStorageModeShared]];
    for (int i = 0; i < 2; i++)
      [buffers
          addObject:[device newBufferWithLength:h.length
                                        options:MTLResourceStorageModeShared]];
    [buffers
        addObject:[device newBufferWithLength:rows * 80 * 4
                                      options:MTLResourceStorageModeShared]];
    [buffers
        addObject:[device newBufferWithLength:rows * 3 * 4
                                      options:MTLResourceStorageModeShared]];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    NSMutableArray *times = [NSMutableArray array];
    for (int run = 0; run < 4; run++) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pipe];
      for (NSUInteger i = 0; i < buffers.count; i++)
        [enc setBuffer:buffers[i] offset:0 atIndex:i];
      [enc dispatchThreadgroups:MTLSizeMake(1, rows, 1)
          threadsPerThreadgroup:MTLSizeMake(320, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) {
        NSLog(@"%@", cb.error);
        return 7;
      }
      if (run)
        [times addObject:@(1000.0 * (cb.GPUEndTime - cb.GPUStartTime))];
    }
    NSDictionary *timing = @{
      @"mode" : @(mode),
      @"rows" : @(rows),
      @"observer_enabled" : @(observe),
      @"gpu_command_buffer_ms" : times,
      @"warmup_discarded" : @YES
    };
    [[NSJSONSerialization dataWithJSONObject:timing
                                     options:NSJSONWritingPrettyPrinted
                                       error:&error]
        writeToFile:[out stringByAppendingString:@".timing.json"]
         atomically:YES];
    for (NSArray *pair in @[ @[ @6, @".bf16" ], @[ @8, @".stats.f32" ] ]) {
      if (!observe && [pair[0] unsignedIntegerValue] == 8)
        continue;
      id<MTLBuffer> b = buffers [[pair[0] unsignedIntegerValue]];
      NSData *d = [NSData dataWithBytes:b.contents length:b.length];
      if (![d writeToFile:[out stringByAppendingString:pair[1]] atomically:YES])
        return 8;
    }
    printf("device=%s rows=%d width=%lu\n", device.name.UTF8String, rows,
           (unsigned long)pipe.threadExecutionWidth);
    return 0;
  }
}
