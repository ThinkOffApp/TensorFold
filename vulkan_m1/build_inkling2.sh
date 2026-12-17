#!/bin/sh
# Builds inkling2-vk, the standalone Vulkan verifier for Inkling-2-Mini EXL3 (3.1 bpw).
set -eu
MODE=${1:-mac}
. "$(dirname -- "$0")/toolchain.sh"
mkdir -p "$ROOT/vulkan_m1/shaders/spv"
for s in ink2_exl3_rotate_in_off ink2_exl3_matmul_off ink2_exl3_matmul_mb ink2_exl3_rotate_out_off \
         ink2_exl3_rotate_out_logits ink2_exp_copy ink2_rms_norm ink2_attn_res ink2_bank_reset \
         ink2_loop_gate ink2_partial_update ink2_conv_static ink2_conv_dynamic \
         ink2_attn_prep ink2_attn ink2_route_top8 ink2_swiglu_cap ink2_moe_combine ink2_bf16_gemv; do
  "$GLSLC" --target-env=vulkan1.2 -I "$ROOT/vulkan_m1/shaders" \
    "$ROOT/vulkan_m1/shaders/${s}.comp" -o "$ROOT/vulkan_m1/shaders/spv/${s}.spv"
done
case "$MODE" in
mac)
  MVK=${MOLTENVK_DIR:-/opt/homebrew}
  "$ZIG" build-exe -O ReleaseFast -lc \
    -I "$MVK/include" -cflags -O2 -- "$ROOT/vulkan_m1/vk_layer0.c" \
    "$MVK/lib/libMoltenVK.dylib" \
    -Mroot="$ROOT/vulkan_m1/inkling2_main.zig" \
    -femit-bin="$VK_OUT_DIR/inkling2-vk-mac"
  ls -lh "$VK_OUT_DIR/inkling2-vk-mac"
  ;;
*) echo "usage: $0 mac" >&2; exit 2 ;;
esac
