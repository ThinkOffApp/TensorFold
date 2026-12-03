// Fixed test-only portable exp2 candidate: no native transcendental in its
// defined normal range.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
namespace q27_test {
inline constexpr uint32_t exp2_coeff[] = {0x3f800000u, 0x3f317218u, 0x3e75fdf0u,
                                          0x3d635847u, 0x3c1d955bu, 0x3aaec3ffu,
                                          0x39218489u, 0x377fe5feu, 0x35b16011u,
                                          0x33da929fu, 0x31f267a9u};
inline float from_bits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline float portable_exp2(float x) {
  if (std::isnan(x))
    return from_bits(0x7fc00000u);
  if (x < -126.0f)
    return 0.0f;
  if (x >= 128.0f)
    return from_bits(0x7f800000u);
  float n = std::floor(x), r = x - n, p = from_bits(exp2_coeff[10]);
  for (int i = 9; i >= 0; i--)
    p = std::fma(p, r, from_bits(exp2_coeff[i]));
  return p * from_bits(uint32_t(int(n) + 127) << 23);
}
inline std::string metal_exp2_source() {
  std::string s = "inline float tf_portable_exp2(float x){if(isnan(x))return "
                  "as_type<float>(0x7fc00000u);if(x < -126.0f)return 0.0f;if(x "
                  ">= 128.0f)return as_type<float>(0x7f800000u);float "
                  "n=floor(x),r=x-n,p=as_type<float>(" +
                  std::to_string(exp2_coeff[10]) + "u);";
  for (int i = 9; i >= 0; i--)
    s += "p=fma(p,r,as_type<float>(" + std::to_string(exp2_coeff[i]) + "u));";
  return s + "return p*as_type<float>(uint(int(n)+127)<<23); }\n";
}
} // namespace q27_test
