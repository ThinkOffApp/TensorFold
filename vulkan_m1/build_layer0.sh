#!/bin/sh
# Builds fold8-vk-layer0: layer 0 on the GPU, checked against the CPU reference in layer0_main.zig.
set -eu
. "$(dirname -- "$0")/toolchain.sh"
build_harness layer0_main.zig fold8-vk-layer0
