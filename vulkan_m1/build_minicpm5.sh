#!/bin/sh
# Builds minicpm5-vk, the standalone Vulkan check for MiniCPM5-15B-A2.5B-NVFP4.
#   sh vulkan_m1/build_minicpm5.sh mac       # macOS through MoltenVK: $VK_OUT_DIR/minicpm5-vk-mac
#   sh vulkan_m1/build_minicpm5.sh android   # arm64 Android (API 35): $VK_OUT_DIR/minicpm5-vk-android
set -eu
MODE=${1:-mac}
. "$(dirname -- "$0")/toolchain.sh"
mkdir -p "$ROOT/vulkan_m1/shaders/spv"
for s in minicpm5_attn minicpm5_attn_mb minicpm5_attn_prep minicpm5_attn_prep_mb \
         minicpm5_route_topk minicpm5_route_topk_mb minicpm5_router_gemv \
         minicpm5_moe_gu_mb minicpm5_moe_dn_mb minicpm5_moe_combine_mb \
         moe_gate_up_silu moe_nvfp4_tg32 moe_combine_shared \
         dn_norm dn_resid dn_swiglu dn_q8_r2 dn_q8_mb bf16_gemv bf16_gemv_mb; do
  "$GLSLC" --target-env=vulkan1.2 -I "$ROOT/vulkan_m1/shaders" \
    "$ROOT/vulkan_m1/shaders/${s}.comp" -o "$ROOT/vulkan_m1/shaders/spv/${s}.spv"
done
case "$MODE" in
mac)
  MVK=${MOLTENVK_DIR:-/opt/homebrew}
  "$ZIG" build-exe -O ReleaseFast -lc \
    -I "$MVK/include" -cflags -O2 -- "$ROOT/vulkan_m1/vk_layer0.c" \
    "$MVK/lib/libMoltenVK.dylib" \
    -Mroot="$ROOT/vulkan_m1/minicpm5_main.zig" \
    -femit-bin="$VK_OUT_DIR/minicpm5-vk-mac"
  ls -lh "$VK_OUT_DIR/minicpm5-vk-mac"
  ;;
android)
  write_libc 35 "$VK_OUT_DIR/libc35.txt"
  "$TOOL/bin/aarch64-linux-android35-clang" -O3 -c "$ROOT/vulkan_m1/vk_layer0.c" -o "$VK_OUT_DIR/vk_layer0.o"
  "$ZIG" build-exe -O ReleaseFast \
    -target aarch64-linux-android -mcpu baseline \
    --libc "$VK_OUT_DIR/libc35.txt" \
    -I "$ROOT/vulkan_m1" -I "$SYSROOT/usr/include" \
    -L "$SYSROOT/usr/lib/aarch64-linux-android/35" \
    -lc -lvulkan \
    "$VK_OUT_DIR/vk_layer0.o" \
    -Mroot="$ROOT/vulkan_m1/minicpm5_main.zig" \
    -femit-bin="$VK_OUT_DIR/minicpm5-vk-android"
  ls -lh "$VK_OUT_DIR/minicpm5-vk-android"
  ;;
*) echo "usage: $0 mac|android" >&2; exit 2 ;;
esac
