#!/bin/sh
# Builds fold8-vk-model40: the whole 40-layer model as a command-line decoder (verify_teacher.sh, power_ablation.sh).
set -eu
. "$(dirname -- "$0")/toolchain.sh"
build_harness model40_main.zig fold8-vk-model40
