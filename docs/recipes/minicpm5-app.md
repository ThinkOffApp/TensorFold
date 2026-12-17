# MiniCPM5 MoE in the phone app ABI

This adapter adds `MiniCPM5MoEForCausalLM` dispatch to the existing `tf_qwen4_*` entries without changing
`tools/ios/tfqwen4.h`. It sits on the small-dense Q8 adapter (`862c7fbc1`); Qwen4 and the two small dense
models retain their existing arms. MiniCPM5-15B uses the existing Metal engine and kernels from
`1ae8d9f0b`: BF16 dense weights and NVFP4 routed experts. No kernel arithmetic is changed.

The adapter uses the shared tokenizer, Jinja renderer, EOS resolution and sampler (FP32 logits for MiniCPM,
BF16 logits for Qwen). It streams complete UTF-8 pieces and honors a nonzero callback return as Stop.
MiniCPM replays text history from position zero each turn, so reset/cancel recovery does not reuse an
unqualified prefix cache. `prime` is a no-op; image input is explicitly refused. MiniCPM MTP and Qwen's
tool-margin override are not enabled. The ordinary tool-result role still uses the model's template.

`TF_MINICPM5_CACHE_MB` defaults to 2048 for the app, with values 64 through 4096 admitted. The standalone
engine's unset value remains resident-all. App context must be between 1 and 4096. A cache bound does
not establish that a whole model fits a phone: measure physical process footprint with the real app.
The model must use the converted NVFP4-expert checkpoint; BF16 expert weights are not silently converted.

Build-only checks (Zig 0.17, Apple host):

```
zig build qwen4-app-check
zig build qwen4-app-lib -Dios-zig-lib=PATH_TO_PATCHED_ZIG_LIB
zig test zig/minicpm5_app_test.zig -lc
```

The first two compile, and the two host dispatch/UTF-8 tests pass. With cache set to zero, the actual
raw-greedy ABI refuses with `MiniCPM5CacheUnsupported` before opening Metal. No real-model or phone
inference has been run through this adapter yet. GPU owner must compare raw greedy IDs against the
standalone engine and exercise chat, sampling, tool results, reset, callback cancellation and the other
three model arms before claiming runtime support. Phone memory/speed and quality remain unqualified.

Q8 dense projections for the 15B are separate arithmetic/loader work; this adapter retains the exact
BF16 dense path of the supplied engine. Small MiniCPM5-2B and LFM3 keep their Q8 defaults.

### Experimental Q8 dense weights

`TF_MINICPM5_DENSE_Q8=1` packs attention projections, dense/shared MLP
projections and the output head into signed symmetric Q8 groups of 64 at load.
Each group stores one FP32 scale and 64 signed bytes (68 bytes); embeddings,
norms and routing matrices remain BF16, and routed experts remain NVFP4.
Packing uses a bounded 64 KiB staging buffer. It reads the same model files;
there is no converted download or on-disk weight mutation.

This is opt-in pending GPU/phone qualification. Unset retains the BF16 path
for reference comparisons. Q8 changes weights, so exact agreement with every
BF16 token is not expected or claimed. The 197 converted matrices in the local
15B checkpoint occupy 2,273,312,768 BF16 bytes or 1,207,697,408 packed bytes:
1,016.25 MiB less weight allocation. This arithmetic is not a measured phone
memory reduction, cache capacity or speed result. Run both reference cases and
normal answers, then reset/Stop/close/model-switch checks before promotion.

CPU pack checks: `zig test zig/src/families/minicpm5/q8.zig`.
