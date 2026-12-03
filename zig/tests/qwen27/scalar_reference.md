# Local layer 32 arithmetic probes

Test-only Stage B tools; no serving-source changes. The projection reference uses
explicit FP32 FMA chains, with four independent output columns in NEON lanes.
There is no horizontal SIMD dot reduction or BLAS call. Each group consumes the
original integer nibble codes and BF16 scale/bias; it does not round dequantised
weights before multiplication. Group sums consume the captured BF16 input in
index order. The production outer update is `fma(scale, product, fma(bias, sum, C))`.
Split-K parts consume contiguous groups and are added in split order.

Build on the Mac:

```
clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -pthread zig/tests/qwen27/projection_scalar_ref.cpp -o /tmp/projection_scalar_ref
clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math zig/tests/qwen27/norm_scalar_ref.cpp -o /tmp/norm_scalar_ref
clang++ -O2 -std=c++17 -fobjc-arc zig/tests/qwen27/norm_probe.mm -framework Foundation -framework Metal -o /tmp/norm_probe
python3 zig/tests/qwen27/projection_scalar_case.py MODEL CAPTURE CASE
/tmp/projection_scalar_ref CASE 128 8 1 0 0 12 RESULT.json
/tmp/norm_probe CASE zig/kernels/metal/qwen27/norm_xs.metal CASE/metal-norm
/tmp/norm_scalar_ref CASE NORM_RESULT.json
```

Projection arguments after CASE: rows, inner stride, splits, reverse groups,
reverse the nested FMAs, thread count, output JSON. For stride `s`, the inner
order is `(step % (64/s))*s + step/(64/s)`. Stride 1 is natural K order; stride 8
is step-outer/word-inner. Stride 64 is a diagnostic FP64 group sum rounded once
to FP32, not a purported FP32 execution order. Splits 1/2/4/8 and reversed group
order are deliberately different hypotheses. Scalar bit equality is measured,
not asserted by the process exit code. The tool prints up to 16 differing indices
and pre-BF16 accumulator bits on stderr.

The norm probe copies the production norm source, adds only a separate statistics
output (total, rsqrt argument, inverse), and compiles with the same safe math,
fast FP32 functions and OS-selected Metal language version. Its output must be
compared byte-for-byte against the captured input.norm plane before its
statistics are used. It neither edits nor invokes a serving executable.

Norm models use 16 or 20 inputs per thread, ascending pairwise or descending XOR
warp reduction, stored or shifted weights, and two host rsqrt formulas. When
`CASE/metal-norm.stats.f32` exists, a third diagnostic uses the measured Metal
inverse. This is a dependency isolation experiment, not a scalar implementation
of Metal's fast rsqrt. Counts comparing totals/inverses use raw FP32 bits.

Results and source/binary/input hashes belong in the external experiment receipt.
Do not infer NVIDIA rsqrt bits or classify individual CUDA differences from a
host model alone: Stage A saved counts and first indices, not CUDA norm tensors
or reduction statistics. Device telemetry must wait for the owner to release
asus1. No Spark builds or runs are performed by these tools.
