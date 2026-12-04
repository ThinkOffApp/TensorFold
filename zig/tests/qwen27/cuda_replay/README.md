# Isolated CUDA arithmetic replay

This standalone test executable requires `TF_Q27_PORTABLE_REPLAY=1` and is not
included in a serving target. The measured case is Qwen3.8-27B-MLX-4bit at
revision `70ae7fac63274ff2eac54152031433374cb80f2f`, 4096 text rows in two
chunks of 2048, on an M5 Max and one NVIDIA GB10.

## Build and run

CUDA qualification used nvcc 13.0.88 and sm_121:

```sh
nvcc -O3 -std=c++17 -arch=sm_121 -DTF_Q27_PORTABLE_REPLAY=1 \
  --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
  portable_replay.cu -o portable_replay
nvcc -O3 -std=c++17 -arch=sm_121 -DTF_Q27_PORTABLE_REPLAY=1 \
  --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
  primitive_replay.cu -o primitive_replay
./primitive_replay PRIMITIVE_CASES RESULT_PREFIX
python3 replay_plan.py ARTIFACT_ROOT
python3 replay_plan.py ARTIFACT_ROOT --execute --binary /abs/path/portable_replay --phase native
python3 replay_plan.py ARTIFACT_ROOT --execute --binary /abs/path/portable_replay --phase portable
python3 replay_plan.py ARTIFACT_ROOT --execute --binary /abs/path/portable_replay --phase preparation
```

Without `--execute`, the Python tool prepares a plan only. The 27 jobs cover
15 projections, four block norms, two head norms, attention, two RoPE outputs,
GDN recurrence and state snapshots, mixer, and GDN preparation. It writes
`run-results-PHASE.json` and per-job files. Preserve compiler flags, errors,
source/binary/input hashes, outputs and the original comparison counts.

P/B/H/A/R/G/M name the definitions in [scalar_reference.md](../scalar_reference.md);
D is GDN preparation. Additions, multiplications and divisions use RN
intrinsics; intended FMAs are explicit. Candidate transcendentals use the
specified polynomials, RNE inverse, and a canonical 32-value RoPE frequency
table. Natural exp converts through exp2 with a separately rounded FP32
multiplication. These are correctness reference kernels; CUDA producer
throughput and fused-layer performance were not measured.

## Device results

All 30 operations that had nonzero differences when fed captured Mac operands
replayed with zero differences against their specified targets:

- 19 operations match the original Mac captures: 0/549,847,040 BF16 elements
  and 0/1,572,864 FP32 state elements.
- 11 operations match the candidate Mac outputs. Across all 30, the totals are
  0/730,202,112 BF16 and 0/1,769,472 FP32 elements.
- Preparation value/beta outputs were also checked and remain equal to the
  original. GDN uses computed chunk-0 state as chunk-1 input and checks both
  state snapshots.
- Both inverse definitions match their checked oracles over 16,777,216 inputs
  in [1,4) each; exp2 matches 28,535,467 arguments; trig matches 262,144 values
  from 131,072 angles; log and decay-exp each match 196,608 sampled arguments.

Original targets are used for P/H/G. B/A/R/M/D use the selected candidate Mac
files; the changes to the original are recorded separately. This isolates
operations on captured operands and does not establish whole-network equality.
The executed device-source snapshot is `fe31657e5`, and the exact phase driver
is `d30b8d46a`. Execution receipts retain exact source and binary hashes.

## Token and family sensitivity

Teacher forcing uses the full 4608-ID prompt and a fresh native continuation,
128 full-vocabulary rows at positions 4607–4734. KL(native||candidate), with
natural logs, has maximum 0.4313618786, median 4.864077e-7 and mean 0.005630207;
four rows exceed 0.01 and two exceed 0.1. Reverse KL max is 1.1925301589.
Largest raw logit difference is 10.71875. At row 0 the top token is unchanged,
but its probability changes from 0.9917945 to 0.6229483.

The deterministic decoder chooses the lowest ID at equal scores. Its top-1
agreement is **126/128**: 124 rows have a unique common winner, and four rows
have an exact BF16 top-score tie in one or both runs (rows 12, 26, 31 and 65).
Both changed selections, rows 12 and 65, are candidate ties that include the
native winner. There are zero disagreements when both winners are unique.
This preserves the two actual decoder changes; it does not erase the free-run
divergence. Ordered top-two ID pairs agree at 120/128 rows.

A separate 128-token free greedy run from the 4096-ID prefix first differs at
index 67 (the 68th token), native ID494 versus candidate ID12076. Both runs use
force-length. These are one-prompt comparisons, not task-accuracy measurements.

The full-model family runs use that 4096-ID prefix, 2048-row chunks and no Mac
plane feeding. Each cell below is differing BF16 elements out of 20,971,520.
The fresh native control matches all three original planes byte for byte.

| Enabled family | l32.block | l35.block | final |
|---|---:|---:|---:|
| All | 20,265,377 | 20,450,366 | 20,704,491 |
| rne | 20,261,775 | 20,444,105 | 20,697,280 |
| exp-log | 20,254,548 | 20,444,140 | 20,722,494 |
| trig | 20,043,136 | 20,252,572 | 20,615,029 |
| exp2 | 20,187,477 | 20,392,814 | 20,690,696 |

RNE changes inverses only; exp-log changes natural exp/log in GDN preparation
and post-processing; exp2 changes attention only. Trig uses the canonical
frequency bits and trig polynomials. Each row is an independent full-model run;
the effects are not additive. Family-specific token quality was not measured.
Detailed definitions, timing samples and limitations are in scalar_reference.md.
