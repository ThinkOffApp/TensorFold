#!/bin/zsh
# A failed expert read must never yield tokens. TF_QWEN4_EXPERT_FAIL_LAYER makes every demand of one layer fail as a
# short read; the pipelined demand releases the GPU's gate anyway, so on the final routed layer (no later demand to
# surface it) the forward itself must wait for the pipe and fail. Runs the macOS twin (zig build qwen4-app-check).
# usage: tools/ios/expert_fail_test.sh [BIN] [MODEL_DIR]
set -u
repo=${0:A:h:h:h}
bin=${1:-$repo/zig-out/bin/qwen4-app-check}
model=${2:-$HOME/models/hf/Qwen4-35B-A3B-NVFP4}
layers=$(/usr/bin/python3 -I -c "import json,sys; print(len(json.load(open(sys.argv[1]))['text_config']['layer_types']))" "$model/config.json")
ok=1
for mb in 64 1024; do
  for layer in $((layers - 1)) 0; do
    out=$(TF_QWEN4_EXPERT_FAIL_LAYER=$layer TF_QWEN4_ROUTED=1 TF_QWEN4_RESIDENT_Q8=1 TF_QWEN4_EXPERT_CACHE_MB=$mb nice -n 10 "$bin" "$model" 2 2>&1)
    rc=$(print -r -- "$out" | grep -oE '^rc=[0-9]+ error=[A-Za-z0-9]*')
    ids=$(print -r -- "$out" | grep -E '^ids=')
    if [[ $rc == "rc=1 error=ShortRead" && $ids == "ids=[]" ]]; then echo "PASS cache=${mb}MB fail_layer=$layer: $rc, no tokens"
    else echo "FAIL cache=${mb}MB fail_layer=$layer: ${rc:-no rc} $ids"; ok=0; fi
  done
done
[[ $ok = 1 ]] && echo "expert_fail_test OK" || { echo "expert_fail_test FAILED"; exit 1; }
