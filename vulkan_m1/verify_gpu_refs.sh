#!/bin/sh
# Regression gate: a 3-turn chat with prefix reuse must give the logits_sha values in gpu_reference_chats.json.
# Needs fold8-vk-chat and libtensorfold_vulkan.so (build_android_lib.sh) pushed to /data/local/tmp on the phone.
set -eu
SERIAL="${ADB_SERIAL:?Set ADB_SERIAL to the adb serial of the phone}"
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
MODEL_DIR="${MODEL_DIR:-/sdcard/Android/data/${ANDROID_PACKAGE:?Set ANDROID_PACKAGE to the app id whose files/model folder holds the checkpoint, or set MODEL_DIR}/files/model}"
M=$MODEL_DIR
T1='[{"role":"user","content":"What is the capital of Finland? Answer in one short sentence."}]'
T2='[{"role":"user","content":"What is the capital of Finland? Answer in one short sentence."},{"role":"assistant","content":"The capital of Finland is Helsinki."},{"role":"user","content":"What country is it in?"}]'
T3='[{"role":"user","content":"What is the capital of Finland? Answer in one short sentence."},{"role":"assistant","content":"The capital of Finland is Helsinki."},{"role":"user","content":"What country is it in?"},{"role":"assistant","content":"Helsinki is in Finland."},{"role":"user","content":"Name one neighboring country in one word."}]'

OUT=$(adb -s "$SERIAL" shell "
echo \"START_THERMAL: \$(dumpsys thermalservice | grep 'Thermal Status:' | head -n1)\"
LD_LIBRARY_PATH=/data/local/tmp TF_VK_Q4=0 TF_VK_MTP=0 TF_VK_LOGITS_SHA=1 TF_VK_CHAT_MAX_TOKENS=16 /data/local/tmp/fold8-vk-chat \"$M\" '$T1' '$T2' '$T3'
echo \"END_THERMAL: \$(dumpsys thermalservice | grep 'Thermal Status:' | head -n1)\"
" 2>&1)
printf "%s\n" "$OUT"

printf "%s\n" "$OUT" | python3 -c '
import sys, json, re
ref = json.load(open(sys.argv[1]))["chat_3turn_finland"]["turns"]
txt = sys.stdin.read()
got = re.findall(r"logits_sha=([0-9a-f]+)", txt)
exp = [t["logits_sha"] for t in ref]
if got != exp:
    print(f"GPU_REF_FAIL got={got} expected={exp}")
    sys.exit(1)
print(f"GPU_REF_PASS 3/3 turns bit-identical: {got}")
' "$HERE/gpu_reference_chats.json"
