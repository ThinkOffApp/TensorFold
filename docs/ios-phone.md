<p align="center">
  <img src="../assets/tensorfold-logo.png" alt="TensorFold logo" width="112">
</p>

<h1 align="center">TensorFold on iPhone: Qwen4-35B-A3B NVFP4</h1>

<p align="center">
  <strong>46.9 GB (43.7 GiB) MoE model running fully offline on an 8 GB iPhone 16 Pro Max in ~4.3 GiB peak RAM</strong>
</p>

<p align="center">
  <a href="https://x.com/i/status/2130257525756821724">Watch the Offline Demo Video</a> ·
  <a href="#measured-numbers">Measured Numbers</a> ·
  <a href="#quick-start-build-from-source">Build from Source</a> ·
  <a href="#the-measured-configuration">Measured Switches</a> ·
  <a href="#verifying-on-macos">Verify on Mac</a>
</p>

---

> [!NOTE]
> **Phone Preview Branch.** This branch carries our working Metal + iOS engine changes cut cleanly on top of upstream TensorFold commit `df7412d48` (4 Dec 2026). It is not yet merged into upstream `main`; the same work is being ported upstream as a series of small pull requests. Until those land, this branch is the place to build and measure it.

## Demo Video

A spoken conversation about quantum gravity and consciousness, fully offline in airplane mode. The video is real time, not sped up; two long answer parts were cut for length.

- **[Watch the offline iPhone demo video on X](https://x.com/i/status/2130257525756821724)**

> **Note on the app shown in the video:** The video shows our upcoming voice-enabled iOS app (planned for TestFlight, not yet public). This `phone-preview` branch provides the **iOS Metal engine (`libtfqwen4.a`)** and the **SwiftUI test app (`tools/ios/TFQwen4Test`)** used to verify and benchmark it.

---

## How It Works

![TensorFold on iPhone: Flash-Streamed MoE Architecture](img/iphone-architecture.png)

A 46.9 GB (43.7 GiB) checkpoint cannot fit in an 8 GB phone's RAM. Instead, TensorFold streams routed experts on demand from iPhone flash storage while keeping hot experts and shared weights inside a tight memory ceiling:

1. **Lazy per-tensor checkpoint maps:** opens the NVFP4 checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`) without pre-loading unused tensors.
2. **Bounded flash-streamed expert cache (`1536 MB`):** reads only the active routed experts needed by each token from flash (`zig/src/core/fsr`), reading ahead at most 2 predicted next-layer experts (`TF_QWEN4_EXPERT_FORECAST=2`).
3. **8-bit resident shared matrices (`TF_QWEN4_RESIDENT_Q8=1`):** keeps the large dense shared matrices resident in memory at 8-bit instead of 16-bit so total peak app memory stays around `4.3 GiB`.
4. **A18 Pro Metal kernels:** 32-thread threadgroups for 8-bit and 4-bit expert projections (`TF_QWEN4_TG32=3`), one-thread-per-column serial 4-bit routed experts without threadgroup memory (`TF_QWEN4_MOE_SERIAL=3`, `T=1`), split expert execution (`TF_QWEN4_EXPERT_SPLIT=1`), and GPU warm-keep (`TF_QWEN4_GPU_WARM=1`).

---

## Measured Numbers

![Measured Footprint and Throughput on iPhone 16 Pro Max](img/iphone-metrics.png)

Measured on an **iPhone 16 Pro Max** on **8 Dec 2026** using the switches in [The measured configuration](#the-measured-configuration):

| Metric | Measured Result | Notes |
| --- | --- | --- |
| **Model** | `RadixArk/Qwen4-35B-A3B-NVFP4` | Full 40 layers, 256 experts/layer (46.9 GB / 43.7 GiB on disk) |
| **Short answers (cool phone)** | **5.9 - 6.0 tok/s** | ~110-token replies starting cool |
| **Long spoken conversation** | **4.2 - 5.8 tok/s** | Sustained real-world spoken chat |
| **Reading a 163-token prompt (prefill)** | **11.9 tok/s** (13.7 s) | 6.7 tok/s (24.3 s) with `TF_QWEN4_PREFILL_LAYER_MAJOR=0` in the same build on the same day. Flash read while reading the prompt: 8.3 GB against 24.1 GB |
| **Reading a 19-token prompt (prefill)** | **5.8 tok/s** | Too short for the whole-prompt pass to help: nearly every expert it needs is a first read |
| **Peak app memory** | **~4.3 GiB** | Inside 8 GB iPhone RAM (`1536 MB` expert cache) |
| **Reply verification** | **Reference-identical (short benchmarks)** | Short benchmark replies identical to the engine's own reference for this 8-bit profile |

> [!IMPORTANT]
> **Measured scope & caveats:**
> - **Device:** Measured on an **iPhone 16 Pro Max** only; no other iPhone model has been tested yet.
> - **8-bit shared weights:** `TF_QWEN4_RESIDENT_Q8=1` stores the large shared matrices at 8-bit to fit in 8 GB RAM. No formal quality benchmark of that step has been run yet.
> - **Weights file (optional):** with `TF_QWEN4_RESIDENT_Q8_FILE=1` a later model load took 4.5 s instead of 13 s on the iPhone 16 Pro Max (9 Dec 2026; the first load writes the file and took 14.5 s), the short benchmark reply was identical and decode speed was unchanged (6.0 - 6.1 tok/s). iOS then counts about 2.05 GiB against the app instead of 4.3 GiB, because mapped file pages are not the app's own. The phone still needs that memory: a `3072 MB` expert cache ran the phone out of memory and `2560 MB` was slower than `1536 MB`, so the file does not make a larger cache usable.
> - **Entitlement:** Running with a `1536 MB` expert cache (~4.3 GiB peak) requires Apple's `com.apple.developer.kernel.increased-memory-limit` entitlement, which requires a paid Apple Developer account.
> - **Prompt reading numbers:** the two prefill rows were measured with this prompt-reading code in a build of our working tree. This branch's commit was checked on a Mac with the phone's switches (`REFERENCE ALL MATCH`, and the same reply with the whole-prompt pass on and off) and compiled for iOS; it has not been run on the phone as this exact commit.

### Reading long prompts

With routed experts and an expert cache that holds at least one layer's 256 experts, a prompt longer than one 16-token window is read layer by layer instead of window by window: each layer runs once over the whole prompt (in blocks of at most 512 tokens), so the experts a layer needs are asked of the flash cache once, deduplicated, instead of once per window. The reply is the same token for token; only the order of the work changes. On the 163-token prompt above that cut the flash read from 147.7 MB to 51.0 MB per prompt token. After the pass, the experts the last prompt token routed to are warmed in every layer so the first reply token finds them in memory.

| Switch | Default | Role |
| --- | --- | --- |
| `TF_QWEN4_PREFILL_LAYER_MAJOR` | on | `0` goes back to reading the prompt one 16-token window at a time (for comparison) |
| `TF_QWEN4_PREFILL_WARM_ROWS` | `1` | How many trailing prompt tokens have their experts warmed after the pass (`0` turns it off) |
| `TF_QWEN4_PREFILL_WARM_RANKED` | off | `N,K`: instead, per layer the experts of the last `N` prompt tokens ranked by how many of them picked each, the top `K` warmed (`K` cut so every layer's warm together fits in the expert cache); the reply is the same |
| `TF_QWEN4_EXPERT_FORECAST_PREFILL` | off | `1` restores next-layer read-ahead during multi-token prompt reading (for comparison) |
| `TF_QWEN4_PREFILL_STATS` | off | `1` prints per-window and whole-prompt counters: unique experts, misses, MB read, wall, GPU and read time |

The faster prompt-reading kernels are opt-in, because their sums are not added in the same order as the scalar path and the replies can differ from the reference. With none of them set, the engine reads prompts exactly as the reference replies were made (`REFERENCE ALL MATCH` below).

| Switch | Default | Role (not exact) |
| --- | --- | --- |
| `TF_WO_MLX8_SG` / `TF_WO_MLX8_SG64` | off | simdgroup-matrix GEMMs for the 8-bit and 4-bit resident weights (32- and 64-row tiles) |
| `TF_WO_BF16_SG` | off | simdgroup-matrix GEMMs for BF16 weights |
| `TF_QWEN4_ROUTER_SG` | off | simdgroup-matrix router logits |
| `TF_QWEN4_QSA_FLASH16` | off | 16-row flash attention |
| `TF_QWEN4_PREFILL_MOE_SG` / `TF_QWEN4_PREFILL_P1_WIDE` | off | simdgroup-matrix routed-expert GEMMs, and the wide first pass of them |
| `TF_QWEN4_PREFILL_PREFETCH` | off | reads the next layer's experts while the current layer computes |
| `TF_QWEN4_PREFILL_MACRO` | `512` | tokens per layer-major pass; the app's fast mode uses `4096` |
| `TF_WO_ANE_GEMM` / `TF_WO_MPS_GEMM` | off | the resident projections on the Neural Engine (Core ML) or through MPS |

The iPhone app (`tensorfold-iphone`) sets every one of these at each model load: on in its fast mode (MPS off), off in its exact mode (macro `512`). Its fast mode also uses 4-bit resident weights, the 2-bit expert file, `TF_QWEN4_GEMV4_LANES=1`, `TF_QWEN4_Q2_WIDE=3` and `TF_QWEN4_EXPERT_FORECAST=4`. Measured with that fast mode on 11 Dec 2026 (forced 400-token decode):

| Phone | Decode, 2560 MB cache | Decode, 3008 MB cache | Prompt reading |
| --- | --- | --- | --- |
| iPhone 18 Pro (A20 Pro) | 23.41, 22.91 tok/s | 25.35 tok/s | 374.6 tok/s (MPS path), 361.6 tok/s (Core ML, Neural Engine) |
| iPhone 16 Pro Max (8 GB) | 11.11, 11.12 tok/s | 11.62 tok/s | 229.4 tok/s (Core ML, Neural Engine) |

---

## What Is Included in This Branch

| Component | Path | Purpose |
| --- | --- | --- |
| **Shared core** | `zig/src/core/fsr`, Metal kernels | Lazy per-tensor maps, flash reader arena/cache, faster weight-only Metal kernels |
| **Qwen4 phone engine** | `zig/src/families/qwen4/` | Metal routed experts, bounded expert cache, 8-bit resident profile, diagnostic switches |
| **iOS static library** | `zig-out/ios/libtfqwen4.a`, `tools/ios/tfqwen4.h` | `aarch64-ios` static archive with a small C interface |
| **iOS SwiftUI test app** | `tools/ios/TFQwen4Test` | Minimal chat + greedy check + cache-size picker app linking `libtfqwen4.a` |
| **macOS reference twin** | `qwen4-app-check` | Runs the exact same C entry point on macOS to verify reference replies |

---

## Quick Start: Build from Source

### Prerequisites

- **macOS** with **Xcode** and the iOS SDK installed
- **Zig 0.17.0** (matching `.zig-version`)
- **`xcodegen`** (`brew install xcodegen`) for generating the Xcode project
- **Checkpoint:** Download [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (46.9 GB / 43.7 GiB; keep `config.json` and all weight shards together in one folder)
- **Device & Signing:** An 8 GB iPhone with about 47 GB free storage (tested on iPhone 16 Pro Max) and an Apple Developer provisioning profile granting `com.apple.developer.kernel.increased-memory-limit` (as far as we know, a free Apple ID cannot obtain this entitlement; we have not tried one)

### Step 1: Build the iOS Static Library (`libtfqwen4.a`)

Zig 0.17's `std.Io.Threaded` does not compile for iOS as shipped. `tools/ios/zig_lib_ios.sh` creates a patched copy of the Zig standard library directory with a one-line fix, which you pass to `zig build`:

```sh
ZIG=/path/to/zig-0.17.0/zig
LIB=$("$ZIG" env | sed -n 's/.*\.lib_dir = "\(.*\)".*/\1/p')
tools/ios/zig_lib_ios.sh "$LIB" /tmp/zig-lib-ios

"$ZIG" build qwen4-app-lib -Dios-zig-lib=/tmp/zig-lib-ios
# Output: zig-out/ios/libtfqwen4.a and tools/ios/tfqwen4.h
```

### Step 2: Build and Sign the Test App (`TFQwen4Test`)

The build script compiles the library, generates the Xcode project, builds for `iphoneos`, and signs the `.app` bundle (it never installs anything automatically):

```sh
ZIG=/path/to/zig-0.17.0/zig \
TFQWEN4_BUNDLE_ID=your.bundle.id \
  tools/ios/build_app.sh /tmp/tfqwen4-out [PATH_TO_PROFILE.mobileprovision]
```

**Signing notes (zero credentials are stored in this repository):**

- `TFQWEN4_BUNDLE_ID` sets your bundle identifier (defaults to `org.example.tfqwen4test`).
- Your signing team is read from your provisioning profile. Pass the `.mobileprovision` file as the second argument, or let the script match an installed development profile.
- The Xcode project sets no `DEVELOPMENT_TEAM`. If you open it in Xcode directly, select your team under **Signing & Capabilities**.
- `com.apple.developer.kernel.increased-memory-limit` is signed in automatically when your provisioning profile grants it (the script prints a notice if it does not).

<details>
<summary>Optional: Build unsigned (no provisioning profile needed)</summary>

```sh
(cd tools/ios/TFQwen4Test && xcodegen generate --quiet)
xcodebuild \
  -project tools/ios/TFQwen4Test/TFQwen4Test.xcodeproj \
  -scheme TFQwen4Test \
  -configuration Release \
  -sdk iphoneos \
  -destination 'generic/platform=iOS' \
  -derivedDataPath /tmp/tfqwen4-out/dd \
  CODE_SIGNING_ALLOWED=NO \
  build
```

</details>

### Step 3: Copy the Model to the iPhone

1. Install the signed `TFQwen4Test.app` onto your iPhone via Xcode (**Window -> Devices and Simulators**) or `xcrun devicectl`.
2. Copy your downloaded `Qwen4-35B-A3B-NVFP4` folder (containing `config.json` and the `.safetensors` shards) into the app's **Documents** folder using **Finder** or the iOS **Files** app (file sharing is enabled). The test app discovers the model folder in **Documents** automatically.
3. Open **TFQwen4Test**, pick `1.5 GB` in the **Expert cache (next launch)** menu (default is `256 MB`), then close and reopen the app.

---

## The Measured Configuration

The engine reads its tuning switches from the process environment at model load time. The test app sets the baseline flags automatically without overriding values already present in the launch environment. Expert cache size can be set from the **Expert cache (next launch)** menu or via `-expertCacheMB N` (automatically capped to available memory).

```sh
TF_QWEN4_ROUTED=1 \
TF_QWEN4_RESIDENT_Q8=1 \
TF_QWEN4_GPU_WARM=1 \
TF_QWEN4_GPU_WARM_GAP_US=1000 \
TF_QWEN4_EXPERT_SPLIT=1 \
TF_QWEN4_EXPERT_FORECAST_SRC=1 \
TF_QWEN4_EXPERT_FORECAST=2 \
TF_QWEN4_TG32=3 \
TF_QWEN4_MOE_SERIAL=3 \
TF_QWEN4_MOE_SERIAL_T=1 \
TF_QWEN4_EXPERT_CACHE_MB=1536
```

<details>
<summary>What each switch controls</summary>

| Switch | Value | Role |
| --- | --- | --- |
| `TF_QWEN4_ROUTED` | `1` | Enables Metal routed MoE execution with flash-streamed experts |
| `TF_QWEN4_RESIDENT_Q8` | `1` | Stores large shared dense matrices at 8-bit in RAM |
| `TF_QWEN4_RESIDENT_Q8_FILE` | unset, or `1` | Optional. `1` keeps the 8-bit matrices in `tf-resident-q8.bin` beside the checkpoint (2.3 GB, written on the first load) and maps them from it on later loads. Any other value is the file's path |
| `TF_QWEN4_RESIDENT_Q8_MAP` | unset, or `0` | With the file: `0` only loads the matrices from it into the app's own memory instead of mapping it |
| `TF_QWEN4_EXPERT_AHEAD_BATCH` | `4` | Experts per read-ahead batch (1 to 4) |
| `TF_QWEN4_EXPERT_CACHE_MB` | `1536` | Bounded in-RAM expert cache size (MiB) |
| `TF_QWEN4_PREFIX_CACHE_MB` | unset | Optional. MiB budget for one saved prefix: `tf_qwen4_prime` in a new conversation with the same system message and tools then restores it instead of reading it again. Costs about 62 MiB and 23 KiB a prefix token on top of the memory above; a larger prefix is not saved. The text must match byte for byte |
| `TF_QWEN4_EXPERT_SPLIT` | `1` | Computes experts already in memory before waiting for the ones still being read |
| `TF_QWEN4_EXPERT_FORECAST_SRC` | `1` | Picks the next layer's own mixer and router as the prediction source |
| `TF_QWEN4_EXPERT_FORECAST` | `2` | Reads ahead at most 2 predicted next-layer experts |
| `TF_QWEN4_TG32` | `3` | Threadgroups of 32 threads instead of 128, for 8-bit projections (bit 1) and routed experts' 4-bit projections (bit 2) |
| `TF_QWEN4_MOE_SERIAL` / `_T` | `3` / `1` | One thread per column in the expert projections, with no threadgroup memory |
| `TF_QWEN4_GPU_WARM` / `_GAP_US` | `1` / `1000` | Keeps GPU clocks active across flash-read waits |

</details>

`TF_QWEN4_EXPERT_Q2=1` (off by default, not exact) makes the expert cache hold routed experts at 2 bits, converted from the 4-bit file as they are read, so about 1.8x as many fit. The test app passes it from the launch environment like the other switches. For headless runs the app also takes `TF_QWEN4_AUTOGREEDY=N` (a greedy decode of N tokens after prompt [9419], teacher forced when `TF_QWEN4_FORCED_IDS` names a file; `forced400.bin` in the app bundle holds 400 ids) and `TF_QWEN4_AUTOCHAT=TEXT` (one chat turn). Both print the thermal state first and refuse to run at 3 (critical). `tools/ios/q2_phone_ab.sh` runs the 2-bit A/B with them over `xcrun devicectl device process launch --console`.

`TF_QWEN4_EXPERT_Q2_FILE=NAME` (with `TF_QWEN4_EXPERT_Q2=1`) reads the 2-bit codes from a pre-converted file instead of converting the 4-bit codes on each miss: a bare name is looked up in the model folder, and `TF_QWEN4_EXPERT_Q2_WRITE=1` writes it once (7.53 GiB for Qwen4-35B-A3B; the slots hold the same bytes either way, so replies are identical). `TF_QWEN4_EXPERT_READ_TIME=1` prints the reader threads' pread and conversion time at close (`QWEN4_EXPERT_READ_TIME`). `TF_QWEN4_AUTOFLASH=1` (test app) or `qwen4-app-check MODEL_DIR flash` reads every routed expert through the cache's reader pool with no GPU work and prints the flash read speed (`QWEN4_FLASH`: a cold pass, the same bytes again, a shuffled pass).

Where a decode token's GPU time goes: `TF_QWEN4_GPU_STAGES=1` (off by default; the tokens are the same) puts a GPU timestamp at each compute pass's start and end and prints, at close, the time a token by stage (`QWEN4_GPU_STAGES_SUMMARY`: mixer, router, attention, gdn, shared, ahead, early and late routed experts, head); `3` gives every dispatch its own pass and adds a line per kernel (the routed gate, up, SwiGLU and down, the lm_head), at about 5% more GPU time on the Mac. `SEQ=stages tools/ios/q2_phone_ab.sh` runs one forced 400-token decode with it and the 2-bit file. `tools/ios/decode_bytes.py MODEL_DIR [LOG]` counts the bytes each stage reads a token in the iPhone profile (resident Q8, 2-bit expert slots, the lm_head) and, given a level-3 log, sets them beside the measured times.

`TF_QWEN4_Q2_WIDE=3` (off by default) computes the 2-bit routed experts with `qwen4_q2_experts_wide` (16-byte code loads, 8 lanes a column, the expert gate and up in one dispatch; `1` without the pairing). It gives the same values bit for bit as the current 2-bit kernels (Metal MoE test; Mac forced 400: the same ids), so it can be switched on per run. `TF_QWEN4_RESIDENT_Q4=1` (not exact) stores the resident matrices as 4-bit codes in decode too; the fused mixer and shared-expert kernels (hc_fused.metal) are also built for 4-bit codes and used under it, with the same values as the unfused 4-bit path (`TF_QWEN4_FUSED_Q4=0` leaves them unfused). `SEQ=q4wide tools/ios/q2_phone_ab.sh` measures both switches on the phone, and `SEQ=q4fused` compares 4-bit resident with and without the fused kernels.

`TF_QWEN4_GEMV4_LANES=1` (off by default) runs the 4-bit decode projections (resident 4-bit: lm_head, attention, gdn, mixer, shared expert) with a column's 64-group on one thread: two 16-byte code loads, eight 16-byte x loads, one scale and one bias, and the 32 products added in the same pairs as the 32-lane kernel's xor-shuffle, so the values are the same bit for bit (`qwen4_mlx4_gemv_lanes32/8/4` in tg32.metal, and the same form inside the fused hc kernels when a column has at least 8 groups). The 32-lane kernel spends its time on instructions, not bytes: on the Mac its lm_head takes about as long with constant codes, scales and biases as with only its reads and no arithmetic (`qwen4-app-check MODEL_DIR gemv`, or `TF_QWEN4_AUTOGEMV=1` in the test app, prints these as GEMV4 lines with no model load). `SEQ=gemv4 tools/ios/q2_phone_ab.sh` runs that test on the phone, then forced decodes with the switch off, on, on without the fused kernels, and off again. The test app also prints the battery level and charging state at the start and end of each headless run (`TFQ4 battery_start` / `battery_end`), and the run script copies them into each run's line.

---

## Verifying on macOS

You can run the exact same engine entry point on an Apple Silicon Mac and check every reply against the committed reference file:

```sh
"$ZIG" build qwen4-app-check -Doptimize=ReleaseFast

TF_QWEN4_ROUTED=1 \
TF_QWEN4_RESIDENT_Q8=1 \
TF_QWEN4_EXPERT_CACHE_MB=1024 \
  zig-out/bin/qwen4-app-check MODEL_DIR chat \
  zig/tests/qwen4/reference/qwen4_35b_resident_q8_greedy.json
```

When every reply matches the reference token-for-token, `qwen4-app-check` prints:

```text
REFERENCE ALL MATCH
```

---

## Credits

- **TensorFold** by Ash Hart ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold))
- **Qwen4-35B-A3B** by Qwen
- **NVFP4 Checkpoint** by RadixArk ([`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4))
