#!/bin/sh
# Builds libtensorfold_vulkan.so (arm64, Android API 28) and fold8-vk-chat, a command-line chat over the same C ABI.
set -eu
. "$(dirname -- "$0")/toolchain.sh"
CLANG28="${ANDROID_CC:-$TOOL/bin/aarch64-linux-android28-clang}"
LIB28="$SYSROOT/usr/lib/aarch64-linux-android/28"

if [ "${TF_LAB_REUSE_SHADERS:-0}" != 1 ]; then compile_shaders; fi
write_libc 28 "$VK_OUT_DIR/libc28.txt"

FLAGS="-fprofile-instr-use=${LAB_PROFDATA:?set LAB_PROFDATA} -Werror=profile-instr-out-of-date -Werror=profile-instr-unprofiled"
"$CLANG28" --target=aarch64-linux-android28 --sysroot="$SYSROOT" -O2 -fPIC -c "$ROOT/vulkan_m1/labprofile.c" -o "$VK_OUT_DIR/labprofile.o"
"$CLANG28" --target=aarch64-linux-android28 --sysroot="$SYSROOT" -O3 -g -fno-omit-frame-pointer -fPIC -c "$ROOT/vulkan_m1/vk_layer0.c" -o "$VK_OUT_DIR/plain.o"
"$LLVM_NM" -g --defined-only "$VK_OUT_DIR/plain.o" | awk '{print $3, "plain_"$3}' > "$VK_OUT_DIR/plain.map"
"$LLVM_OBJCOPY" --redefine-syms="$VK_OUT_DIR/plain.map" "$VK_OUT_DIR/plain.o"
"$CLANG28" --target=aarch64-linux-android28 --sysroot="$SYSROOT" -O3 -g -fno-omit-frame-pointer $FLAGS -fPIC -c "$ROOT/vulkan_m1/vk_layer0.c" -o "$VK_OUT_DIR/vk_layer0_pic.o"
"$CLANG28" --target=aarch64-linux-android28 --sysroot="$SYSROOT" -O3 -g -fno-omit-frame-pointer $FLAGS -fPIC -march=armv8.2-a+fp16 -c "$ROOT/vulkan_m1/vk_hmx_bridge.c" -o "$VK_OUT_DIR/vk_hmx_bridge_pic.o"

printf '%s\n' 'lab_gpu_ns trained_lab_gpu_ns' 'tf_vk_l0_begin trained_tf_vk_l0_begin' 'tf_vk_l0_dispatch trained_tf_vk_l0_dispatch' 'tf_vk_l0_dispatch_nb trained_tf_vk_l0_dispatch_nb' 'tf_vk_l0_barrier trained_tf_vk_l0_barrier' 'tf_vk_l0_submit_wait trained_tf_vk_l0_submit_wait' 'tf_vk_l0_submit_async trained_tf_vk_l0_submit_async' 'tf_vk_l0_wait trained_tf_vk_l0_wait' > "$VK_OUT_DIR/trained.map"
"$LLVM_OBJCOPY" --redefine-syms="$VK_OUT_DIR/trained.map" "$VK_OUT_DIR/vk_layer0_pic.o"
"$ZIG" build-lib -dynamic --name tensorfold_vulkan -O ReleaseFast \
  -target aarch64-linux-android \
  -mcpu baseline \
  --libc "$VK_OUT_DIR/libc28.txt" \
  -I "$ROOT/vulkan_m1" \
  -I "$SYSROOT/usr/include" \
  -L "$LIB28" \
  -lc -lvulkan -lm -landroid -lz -ldl --build-id=sha1 \
  "$VK_OUT_DIR/vk_layer0_pic.o" \
  "$VK_OUT_DIR/vk_hmx_bridge_pic.o" \
  "$VK_OUT_DIR/labprofile.o" "$VK_OUT_DIR/plain.o" \
  --dep qwen4 --dep hybrid_ngram --dep tokenizer --dep template \
  -Mroot="$ROOT/vulkan_m1/vk_android_chat.zig" \
  --dep core --dep hybrid_ngram --dep sys \
  -Mqwen4="$ROOT/zig/qwen4_family.zig" \
  -Mhybrid_ngram="$ROOT/zig/src/families/flashnext/ngram_geometry.zig" \
  --dep checkpoint_eos \
  -Mtokenizer="$ROOT/zig/src/core/tokenizer/tokenizer.zig" \
  -Mcheckpoint_eos="$ROOT/zig/src/core/tokenizer/eos.zig" \
  --dep sys \
  -Mtemplate="$ROOT/zig/src/core/template/template.zig" \
  --dep bf16_round --dep sys --dep profile --dep save_guard --dep checkpoint_config \
  -Mcore="$ROOT/zig/src/core/root.zig" \
  -Mbf16_round="$ROOT/zig/src/core/bf16_round.zig" \
  -Msys="$ROOT/zig/src/platform/sys.zig" \
  -Mprofile="$ROOT/zig/src/core/profile.zig" \
  -Msave_guard="$ROOT/zig/src/core/save_guard.zig" \
  -Mcheckpoint_config="$ROOT/zig/src/core/checkpoint_config.zig" \
  -z max-page-size=16384 -z common-page-size=16384 \
  -femit-bin="$VK_OUT_DIR/libtensorfold_vulkan.so"

# A small command-line chat that calls the library the way an app's JNI bridge does: one process, one turn per argument.
if [ "${TF_SKIP_CHAT_CLI:-0}" != 1 ]; then
cat > "$VK_OUT_DIR/chat_cli.c" <<'CLI'
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
extern int tf_chat_generate_messages(const char*, const uint8_t*, size_t, void(*)(void*, const uint8_t*, size_t), void*);
static size_t prev_len = 0;
static void on_tok(void *opaque, const uint8_t *bytes, size_t n) {
    (void)opaque;
    if (n > prev_len) {
        fwrite(bytes + prev_len, 1, n - prev_len, stdout);
        fflush(stdout);
    }
    prev_len = n;
}
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: fold8-vk-chat <model_dir> <messages_json> [messages_json_turn2]\n"); return 2; }
    for (int i = 2; i < argc; ++i) {
        prev_len = 0;
        fprintf(stderr, "\n=== TURN %d ===\n", i - 1);
        int rc = tf_chat_generate_messages(argv[1], (const uint8_t*)argv[i], strlen(argv[i]), on_tok, NULL);
        fprintf(stdout, "\n");
        if (rc != 0) return rc;
    }
    return 0;
}
CLI

"$CLANG28" --target=aarch64-linux-android28 --sysroot="$SYSROOT" -O2 "$VK_OUT_DIR/chat_cli.c" \
  -L "$VK_OUT_DIR" -ltensorfold_vulkan -Wl,-rpath,'$ORIGIN' \
  -o "$VK_OUT_DIR/fold8-vk-chat"

ls -lh "$VK_OUT_DIR/libtensorfold_vulkan.so" "$VK_OUT_DIR/fold8-vk-chat"
fi
