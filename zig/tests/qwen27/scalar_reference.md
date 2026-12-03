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

## Measured projection association and rsqrt fingerprint

`projection_fingerprint.mm` executes the real `core/qk.metal` source with all
codes 1, scale 1, bias 0 and synthetic BF16 rows. A separate observer stores the
existing FP32 accumulator before its original BF16 store. That observer is
necessary: the BF16 output discards the tiny-term signal. One-large sweeps alone
are not a unique tree fingerprint; this tool also supports all positive/negative
large-value pairs, with tiny terms elsewhere. The diagonal pairs replace the
positive marker and are not interpreted as cancellation probes.

The observed group model is a running FP32 sum of 16 four-product trees. For
block 0..15, `base = 2*(block%4) + 16*(block/4)`, and its tree is
`(p[base]+p[base+1]) + (p[base+8]+p[base+9])`. Both pair sums, their sum and the
running accumulation round to FP32. Mode 65 selects this measured model. Original
BF16 inputs times integer codes have exact FP32 products in the measured case;
these probes do not independently distinguish an exact multiply followed by an
add from an equivalent FMA. Scale/bias FMAs follow the explicit production source.

```
clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -fobjc-arc zig/tests/qwen27/projection_fingerprint.mm -framework Foundation -framework Metal -o /tmp/projection_fingerprint
/tmp/projection_fingerprint PREFIX zig/kernels/metal/core/qk.metal 64 sweep 0x1p-25
/tmp/projection_fingerprint PREFIX_PAIRS zig/kernels/metal/core/qk.metal 64 pairs 0x1p-29
/tmp/projection_scalar_ref CASE 4096 65 1 0 0 12 RESULT.json
clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -fobjc-arc zig/tests/qwen27/rsqrt_fingerprint.mm -framework Foundation -framework Metal -o /tmp/rsqrt_fingerprint
/tmp/rsqrt_fingerprint PREFIX_RSQRT
```

The rsqrt tool dumps every FP32 input in [1,4), 16,777,216 values, under the norm's
safe-math/fast-functions compilation settings. It compares 12 host formulas,
including ARM estimates with one/two Newton steps. The correctly rounded oracle
uses exact unsigned 128-bit integer inequalities at the adjacent FP32 midpoints,
with ties to even. FP64 supplies only its initial candidate; each final result
is checked against the exact boundaries. The dump is an observation of this
GPU/compiler combination, not a portable closed form or a serving dependency.
