# Isolated CUDA arithmetic replay

This standalone test executable is not included in any serving build. Both the
source and build command require `TF_Q27_PORTABLE_REPLAY=1`. The initial staging was uncompiled. After explicit owner release on 2026-12-04,
CUDA 13.0.88 / sm_121 built and ran the primitive suite and all 30 nonzero
Mac-fed Stage A operations with zero differences against their specified
original/candidate Mac targets. See the artifact execution receipts for hashes,
counts and limitations. asus1 was handed back immediately after GPU work; a new
release is required for further runs. No serving container or asus2 was touched.

After release, on the released CUDA host, a candidate command is:

```
nvcc -O3 -std=c++17 -arch=sm_121 -DTF_Q27_PORTABLE_REPLAY=1 \
  --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
  portable_replay.cu -o portable_replay
```

This is the qualified build command; the source itself is not a build receipt. Use the
held device's actual architecture/toolchain. These serial reference kernels
are intended to prove arithmetic, not benchmark serving performance. P/B/H/A/
R/G/M correspond to the operator table; D covers the newly modelled GDN
preparation. Additions/multiplications/divisions use RN intrinsics; intended
FMAs are explicit. Transcendentals use the specified polynomial candidates,
RNE inverse, and a canonical 32-value RoPE frequency table. Natural exp converts
to the shared exp2 polynomial with a separately rounded FP32 multiplication.

Prepare the plan on the artifact copy (no GPU or build):

```
python3 replay_plan.py ARTIFACT_ROOT
```

This writes `portable-cuda-replay/plan.json`, marked as a plan only. It
contains 27 jobs covering all projection members, four block norms, two head
norms, attention, both RoPE outputs, chained GDN plus state snapshots, mixer and
preparation. Candidate outputs are compared to the candidate Mac files, not
silently to the original Mac captures. Projection/head-norm/GDN outputs use the
original captures because their arithmetic definitions do not change Mac bits.
The preparation job also checks key/value/decay/beta auxiliary outputs, including
exact FP32 decay bits. GDN starts from the first captured state and chains chunk
0's computed state into chunk 1, comparing both state snapshots.

Only after explicit release and a successful build:

```
python3 replay_plan.py ARTIFACT_ROOT --execute --binary /abs/path/portable_replay
```

Preserve `run-results.json`, per-job outputs and logs, compiler/version/flags,
CUDA errors, source/binary/input hashes, and the original Stage A counts. A
source-level review is not a claim that these CUDA kernels compile or match.
The host tool reads case files and writes only the selected replay result
prefix. It does not import, replace or launch a serving model.

The execution used device-source commit fe31657e5; exact compiled source copies
and binary hashes are retained with the receipts. Later changes update status
comments, phase selection and test-only end-to-end overlay preparation. The
GPU arithmetic bodies are unchanged. `--phase native`, `--phase portable`, and
`--phase preparation` preserve the required qualification order. The primitive
executable checks both inverse definitions over 16,777,216 inputs, exp2 over
28,535,467 arguments, and trig/log/decay-exp against their Mac candidate bits.
