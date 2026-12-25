# Memory recovery ledger

Count heap bytes that remain live after a model is loaded and are now released. Count each model configuration once; do not add the same saving again on reload. Exclude file-backed mappings, Vulkan buffers, and temporary load scratch that was already freed.

## Running total

**S26+ runtime-confirmed: 0 bytes.** The device is not connected in this work session, so source-level recovery is not added to the measured total yet. The engine prints exact per-load amounts for the fixes below; add a model-specific entry after observing that log on-device.

The generic Qwen4 placement tests passed on Zig 0.17.1. Their recording-backend fixtures report **3,456 bytes**, **6,960 bytes**, and **15,552 bytes** released per fixture load. These are small synthetic host fixtures, not phone model measurements; repeated fixture opens are not summed into the S26+ total.

| Allocation | Change | Runtime evidence |
| --- | --- | --- |
| Dense checkpoint load index | Drop its tensor-name map and parser arena once weight placement ends; preserve file descriptors and the embedding descriptor used during inference. | `VK_DENSE_HOST_RECOVERED bytes=... source=checkpoint_load_index` |
| Qwen4 uploaded vectors | Free each widened F32 vector after the backend has copied it, instead of retaining it in the weights arena. | `QWEN4_HOST_RECOVERED bytes=... source=uploaded_vector_staging` |

The Qwen4 generic placement path and the Android Vulkan Qwen4 loader are distinct. Do not add the generic placement amount to the S26+ total unless that path is exercised on the device.

## Mapping and pressure notes

The source has no `mlock`, `mlockall`, or `munlock` calls. Safetensors mappings are read-only and created without populate; the Linux checkpoint release path advises `MADV_DONTNEED`. Dense model tensors are read with `pread` into bounded temporary buffers. These file-backed pages remain reclaimable by the OS.

The dense preflight logs `MemAvailable` and its allocation estimate, but currently allows an estimate up to 1 GiB above `MemAvailable`. Treat that as an admission tolerance, not a guarantee that the selected context fits without system pressure; an S26+ load is still needed to validate it.

## Dense context allocation growth

These figures cover only context-sized KV buffers, two F32 RoPE tables, and the host token-id array. They exclude model weights and the fixed 64 MiB estimate in the admission check.

| Model | 4K context | 16K context | 32K context | Growth from 4K to 16K | Growth from 4K to 32K |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5-2B | 172.02 MiB | 688.06 MiB | 1,376.13 MiB | 516.05 MiB | 1,204.11 MiB |
| LFM3-1.7B | 92.02 MiB | 368.06 MiB | 736.13 MiB | 276.05 MiB | 644.11 MiB |

The 64K planning growth from 4K is 2,580.23 MiB for MiniCPM5-2B and 1,380.23 MiB for LFM3-1.7B. The current picker stops at 32K.
