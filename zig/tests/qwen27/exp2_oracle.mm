// Native/portable exp2 evaluated at the host schedule's actual primitive
// arguments.
#include "portable_exp2.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <vector>
struct Pair {
  uint32_t x, y;
};
static uint32_t bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 4)
      return 2;
    int mode = atoi(argv[3]);
    if (mode < 0 || mode > 2)
      return 2;
    std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
    if (!f)
      return 3;
    size_t bytes = size_t(f.tellg());
    if (bytes % 4 || !bytes)
      return 3;
    std::vector<uint32_t> x(bytes / 4);
    f.seekg(0);
    f.read((char *)x.data(), bytes);
    NSString *prefix = @(argv[2]);
    std::string text = "#include <metal_stdlib>\nusing namespace metal;\n";
    if (mode == 2)
      text += q27_test::metal_exp2_source();
    text += "kernel void sample(device const uint* in[[buffer(0)]],device "
            "uint* out[[buffer(1)]],constant uint& n[[buffer(2)]],uint "
            "i[[thread_position_in_grid]]){if(i>=n)return;float "
            "x=as_type<float>(in[i]);out[i]=as_type<uint>(";
    text += (mode == 0   ? "fast::exp2(x)"
             : mode == 1 ? "precise::exp2(x)"
                         : "tf_portable_exp2(x)");
    text += ");}";
    NSError *error = nil;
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
    NSString *src = @(text.c_str());
    [src writeToFile:[prefix stringByAppendingString:@".metal"]
          atomically:YES
            encoding:NSUTF8StringEncoding
               error:&error];
    id<MTLLibrary> lib = [d newLibraryWithSource:src options:opts error:&error];
    if (!lib) {
      NSLog(@"%@", error);
      return 4;
    }
    id<MTLComputePipelineState> pipe = [d
        newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sample"]
                                      error:&error];
    if (!pipe)
      return 5;
    id<MTLBuffer> in = [d newBufferWithBytes:x.data()
                                      length:bytes
                                     options:MTLResourceStorageModeShared],
                  out = [d newBufferWithLength:bytes
                                       options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [d newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    uint32_t n = uint32_t(x.size());
    [e setComputePipelineState:pipe];
    [e setBuffer:in offset:0 atIndex:0];
    [e setBuffer:out offset:0 atIndex:1];
    [e setBytes:&n length:4 atIndex:2];
    [e dispatchThreads:MTLSizeMake(n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
      NSLog(@"%@", cb.error);
      return 6;
    }
    auto y = (uint32_t *)out.contents;
    std::vector<Pair> lookup;
    lookup.reserve(x.size());
    size_t vsFloat = 0, vsDouble = 0, vsPoly = 0;
    uint32_t maxulp = 0;
    float low = INFINITY, high = -INFINITY;
    for (size_t i = 0; i < x.size(); i++) {
      float a = q27_test::from_bits(x[i]);
      low = std::min(low, a);
      high = std::max(high, a);
      uint32_t f = bits(std::exp2(a)), d = bits(float(std::exp2(double(a)))),
               p = bits(q27_test::portable_exp2(a));
      vsFloat += f != y[i];
      vsDouble += d != y[i];
      vsPoly += p != y[i];
      maxulp = std::max(maxulp, d > y[i] ? d - y[i] : y[i] - d);
      lookup.push_back({x[i], y[i]});
    }
    std::ofstream table(std::string(argv[2]) + ".lookup.bin", std::ios::binary);
    table.write((char *)lookup.data(), lookup.size() * sizeof(Pair));
    FILE *j = fopen((std::string(argv[2]) + ".json").c_str(), "w");
    if (!j)
      return 7;
    fprintf(j,
            "{\"mode\":%d,\"inputs\":%zu,\"vs_host_exp2f\":%zu,\"vs_fp64_"
            "derived\":%zu,\"vs_portable_poly\":%zu,\"max_ulp_from_fp64\":%u,"
            "\"gpu_ms\":%.9g,\"finite_max_input\":%.9g}\n",
            mode, x.size(), vsFloat, vsDouble, vsPoly, maxulp,
            1000 * (cb.GPUEndTime - cb.GPUStartTime), high);
    fclose(j);
    puts((std::string(argv[2]) + ".json").c_str());
    return 0;
  }
}
