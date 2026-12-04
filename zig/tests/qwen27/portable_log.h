#pragma once
#include <cmath>
#include <string>
namespace q27_test {
using std::fma;
inline float tf_portable_log(float x) {
  float t = (x - 1.0f) / (x + 1.0f), z = t * t, p = 0.039999999105930328f;
  p = fma(p, z, 0.043478261679410934f);
  p = fma(p, z, 0.0476190485060215f);
  p = fma(p, z, 0.052631579339504242f);
  p = fma(p, z, 0.058823529630899429f);
  p = fma(p, z, 0.066666670143604279f);
  p = fma(p, z, 0.076923079788684845f);
  p = fma(p, z, 0.090909093618392944f);
  p = fma(p, z, 0.1111111119389534f);
  p = fma(p, z, 0.1428571492433548f);
  p = fma(p, z, 0.20000000298023224f);
  p = fma(p, z, 0.3333333432674408f);
  p = fma(p, z, 1.0f);
  return (2.0f * t) * p;
}
inline std::string metal_log_source() {
  return R"METAL(inline float tf_portable_log(float x){float t=(x-1.0f)/(x+1.0f),z=t*t,p=0.039999999105930328f;p=fma(p,z,0.043478261679410934f);p=fma(p,z,0.0476190485060215f);p=fma(p,z,0.052631579339504242f);p=fma(p,z,0.058823529630899429f);p=fma(p,z,0.066666670143604279f);p=fma(p,z,0.076923079788684845f);p=fma(p,z,0.090909093618392944f);p=fma(p,z,0.1111111119389534f);p=fma(p,z,0.1428571492433548f);p=fma(p,z,0.20000000298023224f);p=fma(p,z,0.3333333432674408f);p=fma(p,z,1.0f);return (2.0f*t)*p;}
)METAL";
}
} // namespace q27_test
