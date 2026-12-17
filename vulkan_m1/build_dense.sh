#!/bin/sh
# Builds dense-vk, the command-line check of the dense engine (vk_dense.zig: MiniCPM5-2B as Llama, LFM3).
#   sh vulkan_m1/build_dense.sh mac       # macOS through MoltenVK: $VK_OUT_DIR/dense-vk-mac
#   sh vulkan_m1/build_dense.sh android   # arm64 Android (API 35) for adb shell: $VK_OUT_DIR/dense-vk
set -eu
MODE=${1:-mac}
. "$(dirname -- "$0")/toolchain.sh"
[ "${SKIP_SHADERS:-0}" = 1 ] || compile_shaders
MODS="--dep tokenizer --dep template -Mroot=$ROOT/vulkan_m1/dense_main.zig \
  --dep checkpoint_eos -Mtokenizer=$ROOT/zig/src/core/tokenizer/tokenizer.zig \
  -Mcheckpoint_eos=$ROOT/zig/src/core/tokenizer/eos.zig \
  --dep sys -Mtemplate=$ROOT/zig/src/core/template/template.zig \
  -Msys=$ROOT/zig/src/platform/sys.zig"
case "$MODE" in
mac)
  MVK=${MOLTENVK_DIR:-/opt/homebrew}
  # shellcheck disable=SC2086
  "$ZIG" build-exe -O ReleaseFast -lc \
    -I "$MVK/include" -cflags -O2 -- "$ROOT/vulkan_m1/vk_layer0.c" \
    "$MVK/lib/libMoltenVK.dylib" \
    $MODS \
    -femit-bin="$VK_OUT_DIR/dense-vk-mac"
  ls -lh "$VK_OUT_DIR/dense-vk-mac"
  ;;
android)
  write_libc 35 "$VK_OUT_DIR/libc35.txt"
  "$TOOL/bin/aarch64-linux-android35-clang" -O3 -c "$ROOT/vulkan_m1/vk_layer0.c" -o "$VK_OUT_DIR/vk_layer0.o"
  # shellcheck disable=SC2086
  "$ZIG" build-exe -O ReleaseFast \
    -target aarch64-linux-android -mcpu baseline \
    --libc "$VK_OUT_DIR/libc35.txt" \
    -I "$ROOT/vulkan_m1" -I "$SYSROOT/usr/include" \
    -L "$SYSROOT/usr/lib/aarch64-linux-android/35" \
    -lc -lvulkan \
    "$VK_OUT_DIR/vk_layer0.o" \
    $MODS \
    -femit-bin="$VK_OUT_DIR/dense-vk"
  ls -lh "$VK_OUT_DIR/dense-vk"
  ;;
*) echo "usage: $0 mac|android" >&2; exit 2 ;;
esac
