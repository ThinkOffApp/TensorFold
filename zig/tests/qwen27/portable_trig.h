#pragma once
#include <cmath>
#include <string>
namespace q27_test {
using std::floor;
using std::fma;
inline float tf_trig(float x, int cosine) {
  float nf = floor(fma(x, 0.63661974668502808f, 0.5f));
  int n = int(nf);
  float r = fma(-nf, 1.5703125f, x);
  r = fma(-nf, 0.00048382679233327508f, r);
  r = fma(-nf, 2.5633440682570896e-12f, r);
  float z = r * r;
  float s = 1.6059044372074283e-10f;
  s = fma(s, z, -2.5052107943679403e-08f);
  s = fma(s, z, 2.7557318844628753e-06f);
  s = fma(s, z, -0.00019841270113829523f);
  s = fma(s, z, 0.0083333337679505348f);
  s = fma(s, z, -0.1666666716337204f);
  s = fma(s, z, 1.0f);
  s = s * r;
  float c = -1.147074536050896e-11f;
  c = fma(c, z, 2.0876755879584152e-09f);
  c = fma(c, z, -2.755731998149713e-07f);
  c = fma(c, z, 2.4801587642286904e-05f);
  c = fma(c, z, -0.0013888889225199819f);
  c = fma(c, z, 0.041666667908430099f);
  c = fma(c, z, -0.5f);
  c = fma(c, z, 1.0f);
  int q = (n + cosine) & 3;
  return q == 0 ? s : q == 1 ? c : q == 2 ? -s : -c;
}
inline std::string metal_trig_source() {
  return R"METAL(inline float tf_trig(float x, int cosine) {
 float nf=floor(fma(x,0.63661974668502808f,0.5f)); int n=int(nf);
 float r=fma(-nf,1.5703125f,x);
 r=fma(-nf,0.00048382679233327508f,r);
 r=fma(-nf,2.5633440682570896e-12f,r);
 float z=r*r;
 float s=1.6059044372074283e-10f;
 s=fma(s,z,-2.5052107943679403e-08f);
 s=fma(s,z,2.7557318844628753e-06f);
 s=fma(s,z,-0.00019841270113829523f);
 s=fma(s,z,0.0083333337679505348f);
 s=fma(s,z,-0.1666666716337204f);
 s=fma(s,z,1.0f);
 s=s*r;
 float c=-1.147074536050896e-11f;
 c=fma(c,z,2.0876755879584152e-09f);
 c=fma(c,z,-2.755731998149713e-07f);
 c=fma(c,z,2.4801587642286904e-05f);
 c=fma(c,z,-0.0013888889225199819f);
 c=fma(c,z,0.041666667908430099f);
 c=fma(c,z,-0.5f);
 c=fma(c,z,1.0f);
 int q=(n+cosine)&3; return q==0?s:q==1?c:q==2?-s:-c;
}
)METAL";
}
} // namespace q27_test
