#!/bin/sh
# Usage: sh vulkan_m1/verify_teacher.sh <cpu_logits.bin> <steps> [start_tok=9419] [cache_mb=1536] [pf_max=0]
# Feeds the argmax ids of a CPU reference run (BF16 logits, steps x vocab) to fold8-vk-model40 on the phone and
# compares the logits of every step. Needs fold8-vk-model40 (build_model40.sh) pushed to /data/local/tmp.
set -eu
CPU_BIN="$1"
STEPS="$2"
START_TOK="${3:-9419}"
CACHE_MB="${4:-1536}"
PF_MAX="${5:-0}"
SERIAL="${ADB_SERIAL:?Set ADB_SERIAL to the adb serial of the phone}"
MODEL_DIR="${MODEL_DIR:-/sdcard/Android/data/${ANDROID_PACKAGE:?Set ANDROID_PACKAGE to the app id whose files/model folder holds the checkpoint, or set MODEL_DIR}/files/model}"
: "${VK_OUT_DIR:?Set VK_OUT_DIR to the directory that receives the logits pulled from the phone}"
OUT_LOCAL="$VK_OUT_DIR/vk${STEPS}_teacher.bin"

TEACHER_IDS=$(python3 - "$CPU_BIN" "$STEPS" "$START_TOK" <<'PY'
import sys, numpy as np
path, steps, start = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
raw = np.fromfile(path, dtype=np.uint16).reshape(steps, 248320)
f32 = (raw.astype(np.uint32) << 16).view(np.float32)
ids = [start] + f32.argmax(axis=1)[:-1].tolist()
print(",".join(map(str, ids)))
PY
)

adb -s "$SERIAL" shell "
echo \"START_THERMAL: \$(dumpsys thermalservice | grep 'Thermal Status:' | head -n1)\"
TF_VK_PF_MAX=$PF_MAX TF_VK_TEACHER_IDS=$TEACHER_IDS /data/local/tmp/fold8-vk-model40 $MODEL_DIR $STEPS $CACHE_MB $START_TOK /data/local/tmp/vk${STEPS}_teacher.bin
echo \"END_THERMAL: \$(dumpsys thermalservice | grep 'Thermal Status:' | head -n1)\"
"

adb -s "$SERIAL" pull "/data/local/tmp/vk${STEPS}_teacher.bin" "$OUT_LOCAL"

python3 - "$CPU_BIN" "$OUT_LOCAL" "$STEPS" <<'PY'
import sys, numpy as np
cpu_p, vk_p, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
cpu = (np.fromfile(cpu_p, dtype=np.uint16).reshape(steps, 248320).astype(np.uint32) << 16).view(np.float32)
vk  = (np.fromfile(vk_p, dtype=np.uint16).reshape(steps, 248320).astype(np.uint32) << 16).view(np.float32)
diff = np.abs(cpu - vk)
ma = diff.mean(axis=1)
mx = diff.max(axis=1)
cpu_top = cpu.argmax(axis=1)
vk_top = vk.argmax(axis=1)
matches = int((cpu_top == vk_top).sum())
blk = 24 if steps >= 96 else 12
bmeans = [f"{ma[i:i+blk].mean():.4f}" for i in range(0, steps, blk)]
print(f"TEACHER_VERIFY steps={steps} argmax_match={matches}/{steps}")
print(f"block_means(blk={blk}): " + " / ".join(bmeans))
print(f"mean_abs: min={ma.min():.4f} max={ma.max():.4f} first={ma[0]:.4f} last={ma[-1]:.4f}")
print(f"max_abs:  min={mx.min():.4f} max={mx.max():.4f} first={mx[0]:.4f} last={mx[-1]:.4f}")
if matches < steps:
    bad = np.where(cpu_top != vk_top)[0]
    for i in bad[:10]:
        row = cpu[i]
        top2 = np.partition(row, -2)[-2:]
        margin = float(top2[-1] - top2[-2])
        print(f"  mismatch step {i}: cpu={int(cpu_top[i])} vk={int(vk_top[i])} cpu_margin={margin:.4f} max_abs={mx[i]:.4f}")
PY
