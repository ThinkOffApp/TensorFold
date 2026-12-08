# iPhone engine: Qwen4-35B-A3B NVFP4

This branch carries the Metal engine changes we use to run Qwen4-35B-A3B in its NVFP4 checkpoint (44 GB on the
phone) on an iPhone.

It is our working code, cut as a few commits on top of upstream TensorFold commit `df7412d48` (4 Dec 2026). It is
not a port to today's upstream `main`. The same work is being sent upstream as a series of small pull requests;
until those land, this branch is the place to build it from.

Everything here builds on a Mac. The iOS target is a static library with a small C interface, plus a SwiftUI test
app that links it.

## What is in it

- Shared core: lazy per-tensor checkpoint maps, changes to the flash reader (`zig/src/core/fsr`), and faster
  kernels for the weight-only Metal projections.
- Qwen4: routed experts on Metal, a bounded cache of expert weights streamed from the checkpoint, an 8 bit resident
  profile for the large shared matrices, and the diagnostics switches we used while measuring.
- `libtfqwen4.a` for aarch64 iOS, with the header `tools/ios/tfqwen4.h`.
- A test app: `tools/ios/TFQwen4Test`.
- A macOS twin of the app entry, `qwen4-app-check`, for checking the engine on a Mac.

## Requirements

- macOS with Xcode and the iOS SDK
- Zig 0.17.0 (the version in `.zig-version`)
- `xcodegen` for the test app
- The model folder, as downloaded, with its `config.json`. On Hugging Face it is `RadixArk/Qwen4-35B-A3B-NVFP4`.
- An iPhone with 8 GB of memory and room for the checkpoint. Everything here was measured on an iPhone 16 Pro Max;
  no other phone has been tried.
- An Apple developer account whose provisioning profile grants the increased memory limit entitlement (see below).
  As far as we know a free Apple ID cannot get that entitlement; we have not tried one.

## Building the iOS library

Zig 0.17's `std.Io.Threaded` does not compile for iOS as shipped. `tools/ios/zig_lib_ios.sh` makes a copy of the
Zig lib directory with a one-line fix, and the library step takes that copy as an option:

```sh
ZIG=/path/to/zig-0.17.0/zig
LIB=$("$ZIG" env | sed -n 's/.*\.lib_dir = "\(.*\)".*/\1/p')
tools/ios/zig_lib_ios.sh "$LIB" /tmp/zig-lib-ios

"$ZIG" build qwen4-app-lib -Dios-zig-lib=/tmp/zig-lib-ios             # zig-out/ios/libtfqwen4.a, tfqwen4.h
```

## Building the test app

The script builds the library, generates the Xcode project, builds the app for a device and signs it. It never
installs anything.

```sh
TFQWEN4_BUNDLE_ID=your.bundle.id tools/ios/build_app.sh OUT_DIR [PROFILE]
```

No signing identity is stored in this repository:

- The bundle id comes from `TFQWEN4_BUNDLE_ID`. The default is the placeholder `org.example.tfqwen4test`.
- The team comes from your provisioning profile. Pass the profile file as the second argument, or let the script
  pick an installed development profile that matches the bundle id (or a wildcard one).
- The project files set no `DEVELOPMENT_TEAM`. If you build in Xcode instead, choose your team under Signing and
  Capabilities.
- `ZIG` points the script at your Zig 0.17.0 binary.

To build without signing, run the same steps by hand and stop before `codesign`:

```sh
(cd tools/ios/TFQwen4Test && xcodegen generate --quiet)
xcodebuild -project tools/ios/TFQwen4Test/TFQwen4Test.xcodeproj -scheme TFQwen4Test -configuration Release \
  -sdk iphoneos -destination 'generic/platform=iOS' -derivedDataPath OUT_DIR/dd CODE_SIGNING_ALLOWED=NO build
```

The app needs the `com.apple.developer.kernel.increased-memory-limit` entitlement to run the configuration
below. The script signs it in only when your provisioning profile grants it, and prints a line when it does not.

Copy the model folder into the app's Documents folder with Finder or the Files app. The app enables file sharing.

## The measured configuration

The engine reads its switches from the process environment when the model loads. The test app sets the basic
ones itself without overwriting what is already set, so the others can be passed in the launch environment.
The app takes its expert cache size from its menu, or from the launch argument `-expertCacheMB N`, and caps it
to what the memory limit leaves.

Qwen4-35B-A3B NVFP4:

```
TF_QWEN4_ROUTED=1 TF_QWEN4_RESIDENT_Q8=1 TF_QWEN4_GPU_WARM=1 TF_QWEN4_GPU_WARM_GAP_US=1000
TF_QWEN4_EXPERT_SPLIT=1 TF_QWEN4_EXPERT_FORECAST_SRC=1 TF_QWEN4_EXPERT_FORECAST=2 TF_QWEN4_TG32=3
TF_QWEN4_MOE_SERIAL=3 TF_QWEN4_MOE_SERIAL_T=1 TF_QWEN4_EXPERT_CACHE_MB=1536
```

## Numbers

Measured on an iPhone 16 Pro Max on 8 Dec 2026 with the switches above:

| Model | Checkpoint on the phone | Expert cache | Decode speed |
| --- | --- | --- | --- |
| Qwen4-35B-A3B NVFP4 | 44 GB | 1536 MB | 5.9 to 6.0 tok/s |

On every run the reply was checked to be identical to the engine's own reference.

These are short answers (about 110 tokens) on a phone that started cool. In a long spoken conversation we saw 4.2
to 5.8 tok/s. Peak memory of the app in these runs was about 4.3 GiB.

The `RESIDENT_Q8` profile stores the large shared matrices at 8 bit. No quality benchmark of that step has been
run.

## Checking on a Mac

```sh
"$ZIG" build qwen4-app-check -Doptimize=ReleaseFast
TF_QWEN4_ROUTED=1 TF_QWEN4_RESIDENT_Q8=1 TF_QWEN4_EXPERT_CACHE_MB=1024 \
  zig-out/bin/qwen4-app-check MODEL_DIR chat zig/tests/qwen4/reference/qwen4_35b_resident_q8_greedy.json
```

The check prints `REFERENCE ALL MATCH` when every reply in the reference file is reproduced.
