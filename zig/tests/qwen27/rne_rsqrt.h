#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
namespace q27_test {
inline uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
inline float value(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline float rne_rsqrt(float x) {
  uint32_t xb = bits(x);
  int e = int(xb >> 23) - 127, scale = e >= 0 ? e / 2 : (e - 1) / 2;
  uint32_t z = (xb & 0x7fffff) | ((127 + e - 2 * scale) << 23);
  float a = float(1.0 / std::sqrt(double(value(z))));
  uint32_t u = bits(a) - 0x3f000000u + (1u << 23);
  unsigned __int128 m = (z & 0x7fffff) | (1u << 23),
                    one = (unsigned __int128)1 << (200 - (z >> 23));
  auto bound = [&](uint32_t q) {
    unsigned __int128 t = q;
    return m * t * t;
  };
  if (bound(2 * u + 1) < one || (bound(2 * u + 1) == one && (u & 1)))
    ++u;
  else if (bound(2 * u - 1) > one || (bound(2 * u - 1) == one && (u & 1)))
    --u;
  if (bound(2 * u - 1) > one || bound(2 * u + 1) < one ||
      ((bound(2 * u - 1) == one || bound(2 * u + 1) == one) && (u & 1)))
    std::abort();
  return std::ldexp(value(0x3f000000u + u - (1u << 23)), -scale);
}
} // namespace q27_test
