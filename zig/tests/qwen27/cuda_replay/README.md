# Isolated CUDA definitions — UNCOMPILED / UNRUN

This standalone test executable is not included in any serving build. Both the
source and build command require `TF_Q27_PORTABLE_REPLAY=1`. No CUDA compilation
or execution was performed while preparing this branch. No Spark work is
permitted until the owner explicitly releases asus1 from Inkling Small.

After release, on the released CUDA host, a candidate command is:

```
nvcc -O3 -std=c++17 -arch=sm_121 -DTF_Q27_PORTABLE_REPLAY=1 \
  --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
  portable_replay.cu -o portable_replay
```

This command is a future instruction, not a successful build receipt. Use the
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

This writes `portable-cuda-replay/plan.json`, marked UNCOMPILED / UNRUN. It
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
