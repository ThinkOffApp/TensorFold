#!/bin/sh
# Battery power of a Galaxy Z Fold8 while decoding, split into GPU work and flash reads (unplugged, adb over Wi-Fi).
# Needs fold8-vk-model40 (build_model40.sh) in VK_OUT_DIR.
# Usage:
#   ADB_SERIAL=<phone-ip>:5555 ANDROID_PACKAGE=<app id> VK_OUT_DIR=<build dir> sh vulkan_m1/power_ablation.sh
# Optional overrides:
#   COOL_SEC=600 CADENCE_MS=250 FULL_STEPS=192 ABL_STEPS=120 ALLOW_CHARGING=0
set -eu

SERIAL="${ADB_SERIAL:?Set ADB_SERIAL=<phone-ip>:5555 (unplugged, adb over Wi-Fi)}"
COOL_SEC="${COOL_SEC:-600}"
CADENCE_MS="${CADENCE_MS:-250}"
FULL_STEPS="${FULL_STEPS:-192}"
ABL_STEPS="${ABL_STEPS:-120}"
ALLOW_CHARGING="${ALLOW_CHARGING:-0}"
MODEL_DIR="${MODEL_DIR:-/sdcard/Android/data/${ANDROID_PACKAGE:?Set ANDROID_PACKAGE to the app id whose files/model folder holds the checkpoint, or set MODEL_DIR}/files/model}"
: "${VK_OUT_DIR:?Set VK_OUT_DIR to the directory build_model40.sh wrote to}"
BIN_LOCAL="$VK_OUT_DIR/fold8-vk-model40"
BIN_DEV="/data/local/tmp/fold8-vk-model40"
OUT_DIR="${OUT_DIR:-$VK_OUT_DIR/power_ablation_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"

adb_s() { adb -s "$SERIAL" "$@"; }

check_unplugged() {
  ST=$(adb_s shell 'cat /sys/class/power_supply/battery/status 2>/dev/null' | tr -d '\r\n')
  echo "Battery status: $ST"
  if [ "$ALLOW_CHARGING" != "1" ] && [ "$ST" != "Discharging" ]; then
    echo "ERROR: Phone is not Discharging (status=$ST). Unplug USB and connect via Wi-Fi ADB."
    exit 1
  fi
}

get_skin() {
  adb_s shell 'dumpsys thermalservice | grep "Temperature{.*mName=SKIN" | tail -n 1' | tr -d '\r'
}

sample_power_bg() {
  # Args: <out_csv> <pid_file_on_dev_or_seconds>
  # Runs a 1 Hz power sampler on-device writing ts_ms,uA,uV,status to /data/local/tmp/pwr.csv
  adb_s shell '
rm -f /data/local/tmp/pwr.csv /data/local/tmp/pwr.stop
(
  while [ ! -f /data/local/tmp/pwr.stop ]; do
    ts=$(date +%s%3N)
    ua=$(cat /sys/class/power_supply/battery/current_now 2>/dev/null || echo 0)
    uv=$(cat /sys/class/power_supply/battery/voltage_now 2>/dev/null || echo 0)
    st=$(cat /sys/class/power_supply/battery/status 2>/dev/null || echo ?)
    echo "$ts,$ua,$uv,$st" >> /data/local/tmp/pwr.csv
    sleep 1
  done
) >/dev/null 2>&1 &
'
}

stop_power_and_pull() {
  OUT_CSV="$1"
  adb_s shell 'touch /data/local/tmp/pwr.stop; sleep 1.2'
  adb_s pull /data/local/tmp/pwr.csv "$OUT_CSV" >/dev/null
}

cool_wait() {
  LABEL="$1"
  echo "=== Cooling pause ($COOL_SEC s) before $LABEL ==="
  sleep "$COOL_SEC"
  echo "SKIN after cool: $(get_skin)"
}

echo "=== Fold8 Power Ablation (output: $OUT_DIR) ==="
check_unplugged
adb_s push "$BIN_LOCAL" "$BIN_DEV" >/dev/null
adb_s shell "chmod +x $BIN_DEV"

echo "Initial SKIN: $(get_skin)"

# Phase 0: 15s idle baseline
echo "=== Phase 0: Idle baseline (15s) ==="
sample_power_bg
sleep 15
stop_power_and_pull "$OUT_DIR/pwr_idle.csv"

# Phase 1: Full decode (192 steps, O_DIRECT 8th/1ch, thermal-gated staging)
echo "=== Phase 1: Full decode ($FULL_STEPS steps) ==="
echo "START_SKIN: $(get_skin)" | tee "$OUT_DIR/run_full.log"
sample_power_bg
adb_s shell "TF_VK_IO_MODE=odirect TF_VK_SPEC_TOPK=8 TF_VK_SPEC_MAX=2 TF_VK_SPEC_MARGIN=0.10 TF_VK_PROFILE=1 \
  $BIN_DEV $MODEL_DIR $FULL_STEPS 2560 760" 2>&1 | tee -a "$OUT_DIR/run_full.log"
stop_power_and_pull "$OUT_DIR/pwr_full.csv"
echo "END_SKIN: $(get_skin)" | tee -a "$OUT_DIR/run_full.log"

cool_wait "Phase 2 (GPU-only)"

# Phase 2: GPU-only (100% cache hit after step 0, paced to hot cadence)
echo "=== Phase 2: GPU-only ($ABL_STEPS steps @ ${CADENCE_MS}ms cadence) ==="
echo "START_SKIN: $(get_skin)" | tee "$OUT_DIR/run_gpu_only.log"
sample_power_bg
adb_s shell "TF_VK_IO_MODE=odirect TF_VK_GPU_ONLY=1 TF_VK_CADENCE_MS=$CADENCE_MS TF_VK_PROFILE=1 \
  $BIN_DEV $MODEL_DIR $ABL_STEPS 2560 760" 2>&1 | tee -a "$OUT_DIR/run_gpu_only.log"
stop_power_and_pull "$OUT_DIR/pwr_gpu_only.csv"
echo "END_SKIN: $(get_skin)" | tee -a "$OUT_DIR/run_gpu_only.log"

cool_wait "Phase 3 (I/O-only 8t)"

# Phase 3a: I/O-only 8 threads (68 misses = 115 MiB every 250 ms = 460 MB/s, 0 Vulkan submits)
echo "=== Phase 3a: I/O-only 8 threads ($ABL_STEPS steps @ ${CADENCE_MS}ms cadence) ==="
echo "START_SKIN: $(get_skin)" | tee "$OUT_DIR/run_io_8t.log"
sample_power_bg
adb_s shell "TF_VK_IO_MODE=odirect TF_VK_IO_THREADS=8 TF_VK_IO_ONLY=1 TF_VK_IO_ONLY_MISSES=68 TF_VK_CADENCE_MS=$CADENCE_MS \
  $BIN_DEV $MODEL_DIR $ABL_STEPS 2560 760" 2>&1 | tee -a "$OUT_DIR/run_io_8t.log"
stop_power_and_pull "$OUT_DIR/pwr_io_8t.csv"
echo "END_SKIN: $(get_skin)" | tee -a "$OUT_DIR/run_io_8t.log"

cool_wait "Phase 3b (I/O-only 4t)"

# Phase 3b: I/O-only 4 threads
echo "=== Phase 3b: I/O-only 4 threads ($ABL_STEPS steps @ ${CADENCE_MS}ms cadence) ==="
echo "START_SKIN: $(get_skin)" | tee "$OUT_DIR/run_io_4t.log"
sample_power_bg
adb_s shell "TF_VK_IO_MODE=odirect TF_VK_IO_THREADS=4 TF_VK_IO_ONLY=1 TF_VK_IO_ONLY_MISSES=68 TF_VK_CADENCE_MS=$CADENCE_MS \
  $BIN_DEV $MODEL_DIR $ABL_STEPS 2560 760" 2>&1 | tee -a "$OUT_DIR/run_io_4t.log"
stop_power_and_pull "$OUT_DIR/pwr_io_4t.csv"
echo "END_SKIN: $(get_skin)" | tee -a "$OUT_DIR/run_io_4t.log"

# Summarize results
python3 - "$OUT_DIR" "$CADENCE_MS" <<'PY'
import sys, csv, os

out_dir = sys.argv[1]
cadence_ms = float(sys.argv[2])

def read_watts(name, skip_head=0, skip_tail=1):
    p = os.path.join(out_dir, name)
    rows = []
    with open(p) as f:
        for r in csv.reader(f):
            if len(r) < 3:
                continue
            try:
                ua = abs(float(r[1]))
                uv = float(r[2])
                rows.append((ua * uv) / 1e12)
            except ValueError:
                pass
    if len(rows) > skip_head + skip_tail:
        rows = rows[skip_head:len(rows) - skip_tail]
    return (sum(rows) / len(rows) if rows else 0.0), len(rows)

p_idle, n_idle = read_watts("pwr_idle.csv", 1, 1)
# Skip ~8s model load at start of each phase
p_full_all, n_full = read_watts("pwr_full.csv", 10, 1)
p_gpu, n_gpu = read_watts("pwr_gpu_only.csv", 10, 1)
p_io8, n_io8 = read_watts("pwr_io_8t.csv", 10, 1)
p_io4, n_io4 = read_watts("pwr_io_4t.csv", 10, 1)

print("\n=== FOLD8 UNPLUGGED BATTERY POWER SUMMARY ===")
print(f"P_idle      : {p_idle:6.2f} W (n={n_idle})")
print(f"P_full      : {p_full_all:6.2f} W (delta={p_full_all - p_idle:+.2f} W, n={n_full})")
print(f"P_gpu_only  : {p_gpu:6.2f} W (delta={p_gpu - p_idle:+.2f} W, {1000.0*(p_gpu - p_idle)*(cadence_ms/1000.0):.0f} mJ/tok @ {1000.0/cadence_ms:.1f} tok/s, n={n_gpu})")
print(f"P_io_8t     : {p_io8:6.2f} W (delta={p_io8 - p_idle:+.2f} W, {1000.0*(p_io8 - p_idle)*(cadence_ms/1000.0):.0f} mJ/tok, n={n_io8})")
print(f"P_io_4t     : {p_io4:6.2f} W (delta={p_io4 - p_idle:+.2f} W, {1000.0*(p_io4 - p_idle)*(cadence_ms/1000.0):.0f} mJ/tok, n={n_io4})")
sum_delta = (p_gpu - p_idle) + (p_io8 - p_idle)
print(f"Additivity  : dP_gpu + dP_io8 = {sum_delta:.2f} W vs dP_full = {p_full_all - p_idle:.2f} W")
PY
