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

## Projection coverage and portable inverse candidates

`projection_coverage.py MODEL CAPTURE OUTPUT REFERENCE` extracts all 15 recorded
projection planes of layers 32/35, including each member of fused z/b/a, k/v and
gate/up matrices. It records the fused width and the actual prompt split rather
than deriving a split from the member width. It runs mode 65 at 128 and 4096
rows. A case's optional `shape.bin` contains little-endian int32 output/input
widths; old layer-32 qkv cases retain their original default shape.

`rsqrt_fingerprint PREFIX MODE` selects 0=fast rsqrt (original), 1=fast explicit
`1.0f / sqrt(x)`, 2=precise rsqrt, or 3=precise explicit `1.0f / sqrt(x)`.
All use safe math; the precise modes change the Metal math-functions option.
The host comparisons retain explicit FP32 rounding boundaries and the verified
correctly rounded reciprocal-square-root oracle.

`norm_probe CASE SOURCE PREFIX MODE timing` disables the observer for timing.
It runs the original norm body with only the candidate inverse expression/math
option changed, discards one warmup, and saves three Metal command-buffer GPU
durations in milliseconds. These are local candidate measurements, not a
throughput benchmark. The normal invocation without `timing` retains statistics.
No candidate is adopted in serving code.

CUDA documents `__frsqrt_rn` for nearest-even reciprocal square root, and
`__fsqrt_rn` / `__fdiv_rn` for separately rounded square root and division:
https://docs.nvidia.com/cuda/archive/13.1.1/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html
Those are candidate CUDA definitions for later device validation, not a claim
that the current `rsqrtf` kernel has been changed or tested against these dumps.

## Attention head norms

`head_norm_cases.py MODEL CAPTURE OUTPUT` extracts layer35 qraw/kraw, the stored
head gains, and attn.qnorm/attn.knorm. Q has 24 heads, 256 query values followed
by 256 gate values per head; K has four contiguous 256-value heads.

`head_norm_ref CASE ROWS DESCENDING INTERMEDIATE OUTPUT.json` models four
consecutive squares per thread, ascending pairwise reduction in each 32-lane
warp, then the two warp totals. The inverse is correctly rounded, checked with
integer midpoint inequalities after exponent normalization. Mode INTERMEDIATE=1
rounds x*inverse to BF16 before gain multiplication, then rounds the output again.
DESCENDING=1 and INTERMEDIATE=0 are separate diagnostic deviations, not proposed
Metal models. CUDA's current head_rows uses descending XOR and one final BF16
round; no serving code is changed by these tests.

The actual Metal q27_qk_norm_rope/head_norm source already calls
`precise::rsqrt`, unlike the block norm's fast default. rsqrt_fingerprint mode4
checks that per-call precise namespace under otherwise fast-functions compile
settings against the correctly rounded oracle. This primitive therefore needs
no Mac arithmetic change to share the documented __frsqrt_rn definition.

## Prompt attention arithmetic

`attention_cases.py CAPTURE OUTPUT` extracts layer35 query/key/value and attn.y
bits. Build the two .mm probes with clang++ -O2 -std=c++17 -framework Metal
-framework Foundation; build attention_scalar_ref.cpp with clang++ -O3
-std=c++17 -ffp-contract=off -pthread. Replay CLI is CASE METAL_SOURCE_ROOT ROWS
PREFIX MODE (0 native, 1 precise namespace, 2 portable polynomial). Scalar CLI
is CASE ROWS MODE LOOKUP CONTRACT OUTPUT.json (mode0 libm/collect inputs,
mode1 measured native lookup, mode2 portable; CONTRACT=1 explicit scalar FMAs).
exp2_oracle takes INPUTS.u32 PREFIX MODE and writes interleaved argument/result
uint32 lookup pairs. Native lookup is empirical, not a closed-form primitive.

The prompt path uses 512-key chunks and 32-key steps. Score halves accumulate
128 dimensions each using the measured four-product MMA grouping; low half is
added first. Probabilities remain FP32 for the normalizer but round to FP16 for
PV. Four lane groups each sum four pairs before a balanced reduction. Online
normalizer and chunk merge use explicit FMAs; replacing those with separately
rounded operations breaks equality even with measured native exp2 values.

On the selected 4096-row capture, native GPU replay and scalar replay with
28,535,467 measured exp2 arguments both match all 25,165,824 BF16 outputs.
This leaves native fast::exp2 an open primitive. precise::exp2 produces the same
lookup bits on these arguments. The polynomial in portable_exp2.h instead
specifies floor range reduction, ten explicit Horner FMAs and a power-of-two
multiplier. It is not claimed correctly rounded. GPU and scalar candidate
outputs match each other and differ from the original in 1,076 BF16 elements.
The oracle checks CPU/GPU polynomial equality on all collected arguments.
The x < -126 flush policy is part of this candidate, not an exp2 ABI promise.

Command-buffer timings are local diagnostic samples, not production throughput.
They include both prompt chunks and their merges. No serving code is modified.

## Partial RoPE

`rope_cases.py CAPTURE OUTPUT` extracts layer35 q/k normalized inputs and RoPE
outputs. Layer32 is GDN: RoPE is not applicable. Build rope_probe.mm with the
same frameworks/options as attention, including -ffp-contract=off. CLI:
CASE GLUE_METAL PREFIX MODE ROWS; mode0 native, mode2 portable trig candidate.
The tested text positions use all three equal M-RoPE position planes, theta
10,000,000, 32 pairs and 64 rotating dimensions within each 256-value head.
The production expression computes runtime FP32 pow(theta,-d/32), multiplies
position in FP32, then native cos/sin. It contracts value*cos plus/minus the
separately rounded partner*sin into an FMA. Native scalar replay using dumped
frequencies/trig matches all captured q/k output bits; pow/cos/sin remain open
native primitives. There is no original frequency table.

The candidate shares the 32 native FP32 frequencies as a canonical 128-byte
table, rather than independently evaluating pow on each backend. portable_trig.h
specifies nearest quadrant reduction with three split pi/2 constants and
explicit FMA Taylor polynomials (sine degree13, cosine14). Qualification is
limited to the captured positions 0..4095; this is not a general unbounded
context trigonometric implementation. GPU/CPU polynomial results agree bitwise
on all 131,072 captured angles. The candidate full outputs agree with scalar
FMA replay and change 136 q / 28 k BF16 elements. No serving changes are adopted.
Timings measure standalone q27_rope, not the fused norm/RoPE production kernel.

## Recurrent output, post norm and GDN mixer

`remaining_cases.py MODEL CAPTURE OUTPUT` extracts both residual norms and the
layer32 recurrent case, preserving the two state snapshots. gdn_scalar_ref.cpp
CLI is CASE MODE OUTPUT.json. Mode3 uses explicit FMAs for ordered dot products
and state correction. It models eight lanes per value column, 16 consecutive
key dimensions per lane, ascending XOR 1/2/4 reduction, FP32 decay/state and a
final BF16 output. Each 2048-row chunk starts from its captured input state.
It matches all 25,165,824 gdn.y BF16 values and 1,572,864 state-out FP32 values.
The recurrence itself has no transcendental primitive; decay is an input plane.
This does not claim that preparation of gdn.q/k/decay is modelled here.

post_norm_ref.cpp CLI: CASE RSQRT_BINADES MODE PREFIX. Mode0 normalizes each
positive argument to [1,4), uses the measured native rsqrt table and rescales
by an exact power of two; mode1 uses the integer-checked RNE inverse. Residual
addition rounds to BF16 before the block norm. Both post norms reproduce all
20,971,520 outputs with native inverse bits; RNE changes 26 elements at layer32
and 18 at layer35. The scalar candidate files equal the respective precise
Metal candidate outputs byte for byte. Original rsqrt remains an open native
primitive; a 64-MiB measured table is not an analytical implementation.

mixer_probe.mm CLI: CASE DELTANET_METAL PREFIX MODE [timing]. Mode0 native,
mode1 precise inverse, mode2 precise inverse plus explicit portable exp.
The exp candidate computes portable_exp2((-z)*FP32(log2(e))) using the same
polynomial definition as attention. Native scalar replay uses measured inverse
and exp values, ordered four-value lane FMA sums, ascending warp reduction,
BF16 normalization before the SiLU gate, FP32 division and final BF16. It matches
all 25,165,824 elements. Mode1 changes 11 original outputs; mode2 changes 13.
Mode2's inverse is independently checked by integer midpoint inequalities and
its exp is computed on the host without an oracle; scalar/GPU output matches
and primitive differences are zero. Optional timing removes extra statistics
and exp writes, discards one warmup, and saves three GPU durations. Observed and
unobserved outputs agree for each mode. Timings are local operator diagnostics.
No CUDA kernels or serving math have been changed by these investigations.

`interleaved_cost.py ARTIFACTS REPO` takes 20 samples per current/candidate
variant, alternating visit order each cycle. One invocation of every variant
is discarded first. For probes that internally save three timed runs after a
warmup, the driver always selects the first timed run, retaining all raw JSON;
attention saves the sum of its two chunk command buffers. It reports median and
minimum, and archives the exact commands via this source definition. These are
operator diagnostic timings, not end-to-end throughput or statistical claims.

## Remaining preparation planes

preparation_cases.py extracts the actual layer35 input.h/input.r and layer32
qkv, alpha, beta, convolution history and BF16 convolution/A_log/dt_bias weights.
The same B definition gives input.norm35 native 0 and RNE 14 changes. The
preparation probe uses the actual vectorized prompt kernel with its two real
2048-row history windows. Scalar convolution is four ordered FMAs, BF16 before
sigmoid, BF16 sigmoid and activation, then four consecutive square FMAs per lane
and ascending warp sum. Q/K normalize to BF16 before BF16 query/key scaling.
Native host q/k/decay and all five original GPU preparation outputs match the
capture exactly. Native exp, log and rsqrt remain open primitive definitions;
full BF16-input exp samples, actual log arguments and actual final decay-exp
arguments are persisted separately.

preparation_probe CLI: CASE DELTANET_METAL SLOTS_METAL PREFIX MODE [timing].
Mode0 native, mode1 RNE inverse only, mode2 RNE plus explicit exp/log candidates.
Log is a fixed atanh-series polynomial on [1,2], with separately rounded
(t=(x-1)/(x+1)), thirteen coefficients and explicit Horner FMAs. The shared exp
candidate is the same exp2 polynomial and FP32 argument conversion as mixer.
CPU/GPU exp/log primitive comparisons and full q/k/decay candidate outputs agree.
Mode1 and mode2 each change q14/k6 BF16 values; mode2 changes 105,113 decay FP32
values (maximum absolute 1.1920929e-7). v and beta stay byte-identical in both.
Costs refer to the whole fused preparation kernel, not independent per-plane
costs. Its full polynomial bundle is materially slower and needs an explicit
adoption decision; the measurements are retained in interleaved-cost-results.
`interleaved_cost.py --samples 40 --only postnorm32` refreshes the noisy norm
comparison without changing its numerical case. CUDA writing is isolated in
cuda_replay and remains explicitly UNCOMPILED / UNRUN.

## Device qualification and free-running Mac sensitivity

After explicit release of asus1, the standalone CUDA primitive suite matched
both inverse oracles over 16,777,216 inputs each, the exp2 candidate over
28,535,467 arguments, and all sampled trig/log/decay-exp candidates. P/H/G
matched the original Mac captures; B/A/R/M and the new preparation matched
candidate Mac outputs. These are isolated operators fed captured Mac operands;
they do not establish free-running whole-model equality. Exact compiled device
sources and binary hashes are retained in the execution receipts.

`portable_overlay.py REPO NEW_ARTIFACT_DIR FREQUENCIES.f32` generates a separate
snapshot with eight reviewable Metal-only transformations. It does not edit the
tracked serving source. Build only tf-qwen27-run into a separate prefix. It turns
on the RNE inverse choice and the exp2/exp/log/trig candidates for their operator
families throughout the full model. The same 4096-row text case (2048 chunks,
no warmup) can then measure propagation without Mac plane feeding. Compare its
canonical l32.block.bf16 and l35.block.bf16 with the original capture. A fresh
native control reproduced both original block files byte for byte. The full
candidate run changed 20,265,377/20,971,520 layer32 elements and
20,450,366/20,971,520 layer35 elements; maximum absolute changes 8.5 and 15.25,
with no nonfinite pairs. These are numerical drift measurements, not generation
quality or accuracy results. The alternative separately rounded sqrt/div inverse
cannot be enabled simultaneously with RNE; this combined run selects RNE.

## Token-level candidate diagnostics

`token_metrics.cpp NATIVE_LOGITS CANDIDATE_LOGITS VOCAB OUTPUT.json` compares
all full-vocabulary BF16 rows. It uses double log-sum-exp and natural-log KL,
reports both directions, stable first-ID ties, ordered top-two IDs, largest raw
logit difference and every row's metrics. Its top-two results were independently
checked against the test runner's receipts; identical-file control gives zero
KL/difference and complete ID agreement.

For teacher forcing, run both binaries with --teacher --reference pointing to
the same fresh native continuation, --max-tokens 128 and --stages. Keep the
full logits.bf16 and index.json logit_positions; unrelated generated hidden
intermediates may be pruned. The Step1 full prompt has 4608 IDs and SHA256
007008fe83529bf74d331d89f1b68c9f272cc77dd0cc96b87209ee490220d385;
its first 4096 IDs equal the separate free-greedy prompt. These are one-prompt
numerical/token comparisons, not a task accuracy benchmark.

`portable_overlay.py --family rne|exp-log|trig|exp2` isolates one family;
default `all` retains the combined recipe. RNE changes block/GDN inverses;
exp-log changes natural exp/log in GDN preparation/post only; exp2 changes
attention's base-2 exponentials only. Trig includes the canonical frequency table
whose bits equal native pow for this configuration. Unselected Metal files are
byte-identical to the source snapshot. Run each fresh 4096-row model case with
2048 chunks and no Mac plane feeding, comparing canonical l32.block, l35.block
and final outputs. plane_metrics.cpp reports exact BF16 changes, maximum absolute
difference, global RMS(diff)/RMS(native), and minimum row cosine, using double
accumulations. These independent family effects are not additive or accuracy
measurements. Retain the requested raw planes, input identity, manifests and
binary hashes; unrelated generated hidden planes may be pruned.

`token_ties.py NATIVE_LOGITS CANDIDATE_LOGITS METRICS.json OUTPUT.json` annotates
raw BF16 top-score ties and KL distribution summaries. Preserve the decoder's
actual agreement count alongside unique-winner and tied cases. In this case,
both changed top-1 selections occur at candidate exact ties including the native
winner; this does not erase the deterministic changes or free-greedy divergence.
