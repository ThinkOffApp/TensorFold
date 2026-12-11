#!/bin/zsh
# iPhone A/B of the 2-bit expert cache (TF_QWEN4_EXPERT_Q2). It launches the test app that is already installed
# (it installs nothing and changes no setting); run it only with the phone owner's OK that the phone is free.
# Order: the teacher-forced 400-token decode (prompt [9419], ids from the app bundle's forced400.bin) with Q2=0, Q2=1,
# Q2=0, then one short chat turn with Q2=0 and with Q2=1. Every launch uses the measured iPhone env
# (docs/ios-phone.md) and a 1536 MB expert cache (-expertCacheMB 1536).
# Heat: the app prints its thermal state before it loads anything and refuses to run at 3 (critical); this script
# then stops the whole sequence. A launch that reaches 3 while running is stopped, and so is the sequence.
# Locked phone: the launch fails; with WAIT_UNLOCK_S > 0 the script retries every 3 s for that long. It never unlocks.
# usage: TFQWEN4_BUNDLE_ID=your.bundle.id tools/ios/q2_phone_ab.sh DEVICE OUT_DIR
#   GAP_S (default 20) pause between launches; RUN_MAX_S (default 1200) stops a launch that runs longer;
#   CHAT_PROMPT (default "Explain in three sentences why the sky is blue.");
#   Q2_FILE: a pre-converted 2-bit expert file in the app's Documents (TF_QWEN4_EXPERT_Q2_FILE, a bare name); when
#   set, a forced run and a chat turn with it follow the Q2=1 ones;
#   FLASH (default 1): first a flash read test, no GPU work (TF_QWEN4_AUTOFLASH=1: every routed expert read through
#   the cache's reader pool cold, then again, then shuffled; QWEN4_FLASH lines with GB/s);
#   LAT (default 1): TF_QWEN4_LAT=1, the per-token time split (QWEN4_LAT_SUMMARY). Every run also sets
#   TF_QWEN4_EXPERT_READ_TIME=1: the readers' pread and 4-to-2-bit conversion times (QWEN4_EXPERT_READ_TIME).
#   SEQ=mtp: instead, the MTP A/B with the 2-bit file in every run (Q2_FILE, default
#   Qwen4-35B-A3B-NVFP4.experts_q2, in the model folder; the MTP head's 4-bit experts are
#   mtp_experts_nvfp4.safetensors in the model folder): a forced 400-token decode, then the same greedy chat turn
#   (MTP_PROMPT) with MTP off, on (TF_QWEN4_MTP=1, one token drafted a forward), off, on. MTP needs the model's own
#   tokens, so its runs are chat turns, not forced ids. Each turn prints QWEN4_DECODE (TF_QWEN4_DECODE_LOG=1):
#   tokens a forward, decode tok/s, GPU ms a forward (and a token, computed); the replies must be the same.
#   SEQ=stages: instead, one forced 400-token decode with the 2-bit file (Q2_FILE, default as for mtp) and the
#   per-stage GPU timing on (TF_QWEN4_GPU_STAGES=STAGES_LEVEL, default 3: every dispatch its own compute pass with
#   a GPU timestamp at its start and end, so the routed experts split into gate/up/SwiGLU/down and the lm_head is a
#   line of its own; 1: by stage only, fewer passes). The QWEN4_GPU_STAGES lines go into the summary; with
#   MODEL_HOST_DIR (the checkpoint on this Mac) tools/ios/decode_bytes.py sets each stage's bytes beside its time.
#   SEQ=q4wide: instead, forced 400-token decodes with the 2-bit file (Q2_FILE as for mtp): resident 8-bit with the
#   current 2-bit expert kernels, the same with TF_QWEN4_Q2_WIDE=3 (the wide kernel, gate and up in one dispatch:
#   the same values, so the ids must match), resident 4-bit (TF_QWEN4_RESIDENT_Q4=1, not exact) with each; then with
#   STAGES (default 1) the two wide runs again with TF_QWEN4_GPU_STAGES=STAGES_LEVEL; then with EXACT (default 1)
#   the exact profile (TF_QWEN4_EXPERT_Q2=0: 4-bit experts, resident 8-bit) for top-1 agreement.
#   SEQ=q4fused: instead, forced 400-token decodes with the 2-bit file, resident 4-bit and the wide expert kernel
#   (TF_QWEN4_Q2_WIDE=3), with the mixer's and shared expert's projections unfused (TF_QWEN4_FUSED_Q4=0) and fused
#   (=1, the 4-bit builds of the fused kernels: the same values, so the ids must match); then both again with
#   TF_QWEN4_GPU_STAGES=STAGES_LEVEL; with R8=1 also resident 8-bit (fused) + wide, stage-timed.
#   SEQ=gemv4: instead, first the 4-bit GEMV test with no model load (TF_QWEN4_AUTOGEMV=1: the lane-per-group
#   kernels checked bit for bit, then a GEMV4 line per decode shape: tg32 = the current kernel, constw / constall =
#   it with constant codes / codes, scales and biases, readonly = only its reads, tg32_8bit, lanes4/8/32 = the
#   new kernels); then forced 400-token decodes with the 2-bit file, resident 4-bit, the wide expert kernel and
#   the fused 4-bit kernels: l0 (TF_QWEN4_GEMV4_LANES=0, today's path), l1 (=1: the lane-per-group form in the
#   projections and the fused kernels), l1_unfused (=1 with TF_QWEN4_FUSED_Q4=0), l0 again (the drift over the
#   sequence); then l0 and l1 with TF_QWEN4_GPU_STAGES=STAGES_LEVEL. The forms return the same bits: all ids match.
# Output: OUT_DIR/<run>.log (the app's console) and OUT_DIR/summary.txt.
set -u
dev=${1:?DEVICE}; out=${2:?OUT_DIR}
bundle=${TFQWEN4_BUNDLE_ID:?set TFQWEN4_BUNDLE_ID to the installed test app bundle id}
wait_unlock=${WAIT_UNLOCK_S:-0}; gap=${GAP_S:-20}; run_max=${RUN_MAX_S:-1200}
chat_prompt=${CHAT_PROMPT:-Explain in three sentences why the sky is blue.}
cache_mb=1536
G=/usr/bin/grep
mkdir -p "$out"
summary=$out/summary.txt
: > "$summary"
say() { print -r -- "$*" | tee -a "$summary"; }

base='"TF_QWEN4_ROUTED":"1","TF_QWEN4_RESIDENT_Q8":"1","TF_QWEN4_GPU_WARM":"1","TF_QWEN4_GPU_WARM_GAP_US":"1000",'
base+='"TF_QWEN4_EXPERT_SPLIT":"1","TF_QWEN4_EXPERT_FORECAST_SRC":"1","TF_QWEN4_EXPERT_FORECAST":"2",'
base+='"TF_QWEN4_TG32":"3","TF_QWEN4_MOE_SERIAL":"3","TF_QWEN4_MOE_SERIAL_T":"1",'
base+="\"TF_QWEN4_EXPERT_CACHE_MB\":\"$cache_mb\",\"TF_QWEN4_STOP_THERMAL\":\"3\",\"TF_QWEN4_EXPERT_READ_TIME\":\"1\""
[[ ${LAT:-1} == 1 ]] && base+=',"TF_QWEN4_LAT":"1"'
q2_file=${Q2_FILE:-}

json_str() { /usr/bin/python3 -I -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$1"; }

# launch NAME Q2 EXTRA_JSON -> 0 ran, 3 thermal stop, 2 still locked, 1 failed. Console in OUT_DIR/NAME.log.
launch() {
  local name=$1 q=$2 extra=$3 log=$out/$1.log waited=0
  local envj="{$base,\"TF_QWEN4_EXPERT_Q2\":\"$q\",$extra}"
  while true; do
    say "== $name (TF_QWEN4_EXPERT_Q2=$q) start $(date '+%H:%M:%S')"
    xcrun devicectl device process launch --device "$dev" --terminate-existing --console -e "$envj" \
      -- "$bundle" -expertCacheMB $cache_mb > "$log" 2>&1 &
    local pid=$! t=0 stop=""
    while kill -0 $pid 2>/dev/null; do
      sleep 2; t=$((t + 2))
      if $G -qE 'TFQ4 event .* thermal [3-9] ' "$log"; then stop="thermal reached 3 during the run"; kill -INT $pid; break; fi
      if (( t >= run_max )); then stop="ran longer than ${run_max} s"; kill -INT $pid; break; fi
    done
    wait $pid 2>/dev/null
    local th=$($G -oE 'TFQ4 thermal_start [0-9]+' "$log" | awk '{print $3}')
    [[ -n $th ]] && say "   thermal before the run: $th"
    if $G -q 'TFQ4 thermal_stop' "$log"; then say "   STOP: thermal $th is critical, the app did not run"; return 3; fi
    if [[ -n $stop ]]; then say "   STOP: $stop"; return 3; fi
    if [[ -z $th ]] && $G -qiE 'not unlocked|locked' "$log"; then
      if (( waited < wait_unlock )); then sleep 3; waited=$((waited + 3)); continue; fi
      say "   STOP: the phone is locked (launch refused)"; return 2
    fi
    [[ -z $th ]] && { say "   STOP: the launch failed, see $log"; tail -5 "$log" | tee -a "$summary"; return 1; }
    return 0
  done
}

# The battery at the run's start and end (the app's TFQ4 battery_start / battery_end lines: level 0-1 in iOS's 5%
# steps, charging 1 when plugged in): "battery_start 0.85 battery_end 0.80 charging 1/1" (start/end), ? when missing.
battery() {
  local s=$($G -E '^TFQ4 battery_start ' "$1" | tail -1) e=$($G -E '^TFQ4 battery_end ' "$1" | tail -1)
  local sl=$(print -r -- "$s" | awk '{print $3}') el=$(print -r -- "$e" | awk '{print $3}')
  local sc=$(print -r -- "$s" | sed -nE 's/.* charging ([01]).*/\1/p') ec=$(print -r -- "$e" | sed -nE 's/.* charging ([01]).*/\1/p')
  print -r -- "battery_start ${sl:-?} battery_end ${el:-?} charging ${sc:-?}/${ec:-?}"
}

# The numbers of one run's log.
cache_close() { $G -E '^QWEN4_EXPERT_CACHE close ' "$1" | tail -1; }
kv() { print -r -- "$1" | $G -oE "(^| )$2=[^ ]+" | head -1 | sed 's/.*=//'; }
slots() { $G -oE '^QWEN4_EXPERT_CACHE slots=[0-9]+' "$1" | head -1 | sed 's/.*=//'; }

report_forced() {
  local log=$out/$1.log c line tok misses
  line=$($G -E '^TFQ4 autogreedy rc ' "$log" | tail -1)
  c=$(cache_close "$log")
  tok=$(print -r -- "$line" | sed -nE 's/.*\(([0-9]+) tokens.*/\1/p')
  misses=$(kv "$c" misses)
  say "   $(print -r -- "$line" | sed -E 's/^TFQ4 autogreedy //') $(battery "$log")"
  say "   slots $(slots "$log")  hit_rate $(kv "$c" hit_rate)  misses $misses ($(awk -v m="${misses:-0}" -v t="${tok:-0}" 'BEGIN{ if (t > 0) printf "%.1f", m / t; else print "?" }') per token)  read_mb $(kv "$c" read_mb)  reads $(kv "$c" reads)"
  timing "$log"
}

# Where the time went: the cache's host waits, the readers' pread and conversion time, the per-token split.
timing() {
  $G -E '^QWEN4_EXPERT_CACHE_TIME close|^QWEN4_EXPERT_READ_TIME|^QWEN4_DECODE_GPU_S|^QWEN4_LAT_SUMMARY per_token' "$1" | sed 's/^/   /' | tee -a "$summary"
}

report_chat() {
  local log=$out/$1.log c
  c=$(cache_close "$log")
  say "   $($G -E '^TFQ4 rc ' "$log" | tail -1 | sed 's/^TFQ4 //') $(battery "$log")"
  say "   slots $(slots "$log")  hit_rate $(kv "$c" hit_rate)  misses $(kv "$c" misses)  read_mb $(kv "$c" read_mb)"
  $G -E '^QWEN4_EXPERT_READ_TIME' "$log" | sed 's/^/   /' | tee -a "$summary"
  say "   reply:"
  awk '/^TFQ4 reply: /{on=1; sub(/^TFQ4 reply: /,"")} /^TFQ4 rc /{on=0} on' "$log" | sed 's/^/     /' | tee -a "$summary"
}

ids_of() { $G -E '^TFQ4 autogreedy ids ' "$out/$1.log" | tail -1 | sed 's/^TFQ4 autogreedy ids //'; }

say "q2 phone A/B on $dev, $bundle, cache $cache_mb MB, $(date '+%Y-%m-%d %H:%M:%S %Z')"
forced='"TF_QWEN4_AUTOGREEDY":"400","TF_QWEN4_FORCED_IDS":"forced400.bin"'

# One chat turn's decode line: tokens a forward, tok/s, GPU ms a forward and a token.
report_decode() {
  local d=$($G -E '^QWEN4_DECODE ' "$out/$1.log" | tail -1)
  local tpp=$(kv "$d" tokens_per_pass) gpp=$(kv "$d" gpu_ms_per_pass)
  say "   decode: fed $(kv "$d" fed) passes $(kv "$d" passes) tokens_per_forward $tpp accepted $(kv "$d" accepted) tok_s $(kv "$d" tok_s) gpu_ms_per_forward $gpp gpu_ms_per_token $(awk -v g="${gpp:-0}" -v t="${tpp:-0}" 'BEGIN{ if (t > 0) printf "%.2f", g / t; else print "?" }') ms_one_row $(kv "$d" ms_one_row) ms_two_row $(kv "$d" ms_two_row) ms_head $(kv "$d" ms_head) demand_ms_per_forward $(kv "$d" demand_ms_per_pass)"
  $G -E '^QWEN4_MTP' "$out/$1.log" | sed 's/^/   /' | tee -a "$summary"
}
reply_of() { awk '/^TFQ4 reply: /{on=1; sub(/^TFQ4 reply: /,"")} /^TFQ4 rc /{on=0} on' "$out/$1.log"; }

if [[ ${SEQ:-q2} == mtp ]]; then
  q2_file=${Q2_FILE:-Qwen4-35B-A3B-NVFP4.experts_q2}
  file_env=",\"TF_QWEN4_EXPERT_Q2_FILE\":$(json_str "$q2_file"),\"TF_QWEN4_DECODE_LOG\":\"1\""
  mtp_prompt=${MTP_PROMPT:-Explain how a refrigerator works, step by step, in about 300 words.}
  chat="\"TF_QWEN4_AUTOCHAT\":$(json_str "$mtp_prompt")"
  launch forced_q2f 1 "$forced$file_env" || exit $?
  report_forced forced_q2f
  for name m in chat_mtp0a 0 chat_mtp1a 1 chat_mtp0b 0 chat_mtp1b 1; do
    sleep $gap
    launch $name 1 "$chat$file_env,\"TF_QWEN4_MTP\":\"$m\"" || exit $?
    say "   TF_QWEN4_MTP=$m"
    report_chat $name
    report_decode $name
  done
  ref=$(reply_of chat_mtp0a)
  for name in chat_mtp1a chat_mtp0b chat_mtp1b; do
    [[ "$(reply_of $name)" == "$ref" ]] && say "reply $name: same as chat_mtp0a" || say "reply $name: DIFFERS from chat_mtp0a"
  done
  say "done $(date '+%H:%M:%S'); logs in $out"
  exit 0
fi
if [[ ${SEQ:-q2} == gemv4 ]]; then
  q2_file=${Q2_FILE:-Qwen4-35B-A3B-NVFP4.experts_q2}
  level=${STAGES_LEVEL:-3}
  launch gemv 0 '"TF_QWEN4_AUTOGEMV":"1"' || exit $?
  $G -E '^GEMV4|^TFQ4 autogemv' "$out/gemv.log" | sed 's/^/   /' | tee -a "$summary"
  say "   $(battery "$out/gemv.log")"
  fe="$forced,\"TF_QWEN4_EXPERT_Q2_FILE\":$(json_str "$q2_file"),\"TF_QWEN4_Q2_WIDE\":\"3\",\"TF_QWEN4_RESIDENT_Q4\":\"1\""
  st=",\"TF_QWEN4_GPU_STAGES\":\"$level\""
  l0=',"TF_QWEN4_GEMV4_LANES":"0"'; l1=',"TF_QWEN4_GEMV4_LANES":"1"'
  runs=(l0 1 "$fe$l0" l1 1 "$fe$l1" l1_unfused 1 "$fe$l1,\"TF_QWEN4_FUSED_Q4\":\"0\"" l0_again 1 "$fe$l0"
        l0_stages 1 "$fe$l0$st" l1_stages 1 "$fe$l1$st")
  for name q extra in "${runs[@]}"; do
    sleep $gap
    launch $name $q "$extra" || exit $?
    report_forced $name
    if [[ $name == *_stages ]]; then
      $G -E '^QWEN4_GPU_STAGES_SUMMARY (tokens|per_token [a-z]+_us)' "$out/$name.log" | sed 's/^/   /' | tee -a "$summary"
      $G -E '^QWEN4_GPU_STAGES_SUMMARY per_token head\.[0-9]+_us' "$out/$name.log" | tail -1 | sed 's/^/   lm_head: /' | tee -a "$summary"
      [[ -n ${MODEL_HOST_DIR:-} ]] && ${PYTHON:-/opt/homebrew/bin/python3.13} -I "${0:A:h}/decode_bytes.py" "$MODEL_HOST_DIR" "$out/$name.log" | sed 's/^/   /' | tee -a "$summary"
    fi
  done
  same() { local -a x y; x=(${(P)1}); y=(${(P)2}); local n=0 i; (( ${#x} )) || { print "?"; return; }; for i in {1..${#x}}; do [[ ${x[i]} == ${y[i]:-} ]] && n=$((n + 1)); done; print "$n/${#x}"; }
  a=(${=$(ids_of l0)}); b=(${=$(ids_of l1)}); c=(${=$(ids_of l1_unfused)}); d=(${=$(ids_of l0_again)}); e=(${=$(ids_of l0_stages)}); f=(${=$(ids_of l1_stages)})
  say "same ids as l0 (expect all): l1 $(same b a), l1_unfused $(same c a), l0_again $(same d a), l0_stages $(same e a), l1_stages $(same f a)"
  say "done $(date '+%H:%M:%S'); logs in $out"
  exit 0
fi

if [[ ${SEQ:-q2} == q4fused ]]; then
  q2_file=${Q2_FILE:-Qwen4-35B-A3B-NVFP4.experts_q2}
  level=${STAGES_LEVEL:-3}
  fe="$forced,\"TF_QWEN4_EXPERT_Q2_FILE\":$(json_str "$q2_file"),\"TF_QWEN4_Q2_WIDE\":\"3\""
  q4=',"TF_QWEN4_RESIDENT_Q4":"1"'; st=",\"TF_QWEN4_GPU_STAGES\":\"$level\""
  runs=(r4_unfused 1 "$fe$q4,\"TF_QWEN4_FUSED_Q4\":\"0\"" r4_fused 1 "$fe$q4,\"TF_QWEN4_FUSED_Q4\":\"1\""
        r4_unfused_stages 1 "$fe$q4,\"TF_QWEN4_FUSED_Q4\":\"0\"$st" r4_fused_stages 1 "$fe$q4,\"TF_QWEN4_FUSED_Q4\":\"1\"$st")
  [[ ${R8:-0} == 1 ]] && runs+=(r8_fused_stages 1 "$fe$st")
  first=1
  for name q extra in "${runs[@]}"; do
    (( first )) || sleep $gap; first=0
    launch $name $q "$extra" || exit $?
    report_forced $name
    if [[ $name == *_stages ]]; then
      $G -E '^QWEN4_GPU_STAGES_SUMMARY (tokens|per_token [a-z]+_us)' "$out/$name.log" | sed 's/^/   /' | tee -a "$summary"
      say "   mixer + ahead + shared: $($G -oE '^QWEN4_GPU_STAGES_SUMMARY per_token (mixer|ahead|shared)_us mean=[0-9]+' "$out/$name.log" | sed 's/.*mean=//' | awk '{ s += $1 } END { print s }') us a token"
      [[ -n ${MODEL_HOST_DIR:-} ]] && ${PYTHON:-/opt/homebrew/bin/python3.13} -I "${0:A:h}/decode_bytes.py" "$MODEL_HOST_DIR" "$out/$name.log" | sed 's/^/   /' | tee -a "$summary"
    fi
  done
  same() { local -a x y; x=(${(P)1}); y=(${(P)2}); local n=0 i; (( ${#x} )) || { print "?"; return; }; for i in {1..${#x}}; do [[ ${x[i]} == ${y[i]:-} ]] && n=$((n + 1)); done; print "$n/${#x}"; }
  a=(${=$(ids_of r4_unfused)}); b=(${=$(ids_of r4_fused)}); c=(${=$(ids_of r4_unfused_stages)}); d=(${=$(ids_of r4_fused_stages)})
  say "fused 4-bit, same ids (expect all): $(same b a); stage-timed runs: $(same c a), $(same d a)"
  say "done $(date '+%H:%M:%S'); logs in $out"
  exit 0
fi
if [[ ${SEQ:-q2} == q4wide ]]; then
  q2_file=${Q2_FILE:-Qwen4-35B-A3B-NVFP4.experts_q2}
  level=${STAGES_LEVEL:-3}
  fe="$forced,\"TF_QWEN4_EXPERT_Q2_FILE\":$(json_str "$q2_file")"
  q4=',"TF_QWEN4_RESIDENT_Q4":"1"'; w3=',"TF_QWEN4_Q2_WIDE":"3"'; st=",\"TF_QWEN4_GPU_STAGES\":\"$level\""
  runs=(r8_w0 1 "$fe" r8_w3 1 "$fe$w3" r4_w0 1 "$fe$q4" r4_w3 1 "$fe$q4$w3")
  [[ ${STAGES:-1} == 1 ]] && runs+=(r8_w3_stages 1 "$fe$w3$st" r4_w3_stages 1 "$fe$q4$w3$st")
  [[ ${EXACT:-1} == 1 ]] && runs+=(exact_q0 0 "$forced")
  first=1
  for name q extra in "${runs[@]}"; do
    (( first )) || sleep $gap; first=0
    launch $name $q "$extra" || exit $?
    report_forced $name
    if [[ $name == *_stages ]]; then
      $G -E '^QWEN4_GPU_STAGES_SUMMARY (tokens|per_token [a-z]+_us)' "$out/$name.log" | sed 's/^/   /' | tee -a "$summary"
      [[ -n ${MODEL_HOST_DIR:-} ]] && ${PYTHON:-/opt/homebrew/bin/python3.13} -I "${0:A:h}/decode_bytes.py" "$MODEL_HOST_DIR" "$out/$name.log" | sed 's/^/   /' | tee -a "$summary"
    fi
  done
  same() { local -a x y; x=(${(P)1}); y=(${(P)2}); local n=0 i; (( ${#x} )) || { print "?"; return; }; for i in {1..${#x}}; do [[ ${x[i]} == ${y[i]:-} ]] && n=$((n + 1)); done; print "$n/${#x}"; }
  a=(${=$(ids_of r8_w0)}); b=(${=$(ids_of r8_w3)}); c=(${=$(ids_of r4_w0)}); d=(${=$(ids_of r4_w3)})
  say "wide kernel, same ids (expect all): resident 8-bit $(same b a), resident 4-bit $(same d c)"
  say "resident 4-bit vs 8-bit (both 2-bit experts): $(same c a)"
  if [[ ${EXACT:-1} == 1 ]]; then
    e=(${=$(ids_of exact_q0)})
    say "top-1 vs exact (4-bit experts, resident 8-bit): 8-bit + 2-bit $(same a e), 4-bit + 2-bit $(same c e)"
  fi
  say "done $(date '+%H:%M:%S'); logs in $out"
  exit 0
fi
if [[ ${SEQ:-q2} == stages ]]; then
  q2_file=${Q2_FILE:-Qwen4-35B-A3B-NVFP4.experts_q2}
  level=${STAGES_LEVEL:-3}
  launch forced_stages 1 "$forced,\"TF_QWEN4_EXPERT_Q2_FILE\":$(json_str "$q2_file"),\"TF_QWEN4_GPU_STAGES\":\"$level\"" || exit $?
  report_forced forced_stages
  $G -E '^QWEN4_GPU_STAGES' "$out/forced_stages.log" | sed 's/^/   /' | tee -a "$summary"
  if [[ -n ${MODEL_HOST_DIR:-} ]]; then
    ${PYTHON:-/opt/homebrew/bin/python3.13} -I "${0:A:h}/decode_bytes.py" "$MODEL_HOST_DIR" "$out/forced_stages.log" | sed 's/^/   /' | tee -a "$summary"
  fi
  say "done $(date '+%H:%M:%S'); logs in $out"
  exit 0
fi
if [[ ${FLASH:-1} == 1 ]]; then
  launch flash 0 '"TF_QWEN4_AUTOFLASH":"1"' || exit $?
  $G -E '^QWEN4_FLASH|^TFQ4 autoflash' "$out/flash.log" | sed 's/^/   /' | tee -a "$summary"
  say "   $(battery "$out/flash.log")"
  sleep $gap
fi
file_env=""
[[ -n $q2_file ]] && file_env=",\"TF_QWEN4_EXPERT_Q2_FILE\":$(json_str "$q2_file")"
runs=(forced_q0a 0 "" forced_q1 1 "")
[[ -n $q2_file ]] && runs+=(forced_q2f 1 "$file_env")
runs+=(forced_q0b 0 "")
first=1
for name q extra in "${runs[@]}"; do
  (( first )) || sleep $gap; first=0
  launch $name $q "$forced$extra" || exit $?
  report_forced $name
done
chat="\"TF_QWEN4_AUTOCHAT\":$(json_str "$chat_prompt")"
runs=(chat_q0 0 "" chat_q1 1 "")
[[ -n $q2_file ]] && runs+=(chat_q2f 1 "$file_env")
for name q extra in "${runs[@]}"; do
  sleep $gap
  launch $name $q "$chat$extra" || exit $?
  report_chat $name
done

# Top-1 agreement of the 2-bit run with the exact runs: same forced inputs, so position i compares like with like.
a=(${=$(ids_of forced_q0a)}); b=(${=$(ids_of forced_q1)}); c=(${=$(ids_of forced_q0b)})
same() { local -a x y; x=(${(P)1}); y=(${(P)2}); local n=0 i; (( ${#x} )) || { print "?"; return; }; for i in {1..${#x}}; do [[ ${x[i]} == ${y[i]:-} ]] && n=$((n + 1)); done; print "$n/${#x}"; }
say "top-1 agreement: q1 vs q0a $(same b a), q0b vs q0a $(same c a)"
if [[ -n $q2_file ]]; then
  f=(${=$(ids_of forced_q2f)})
  say "2-bit file vs on-the-fly 2-bit (same slot bytes, expect all): $(same f b)"
fi
say "done $(date '+%H:%M:%S'); logs in $out"
