#!/usr/bin/env python3
"""Qwen4 decode: the bytes each GPU stage reads for one token, and (with a TF_QWEN4_GPU_STAGES log) what each stage
took against them.

usage: python3 -I tools/ios/decode_bytes.py MODEL_DIR [STAGES_LOG] [--gbps N] [--ctx N]

MODEL_DIR: the checkpoint (only the safetensors headers and config.json are read). The bytes follow the iPhone
profile (docs/ios-phone.md): TF_QWEN4_RESIDENT_Q8=1 (every BF16 matrix of at least 1M weights whose width is a
multiple of 64, except the router and the shared-expert gate, as 8-bit codes with a BF16 scale and bias per 64
weights: 1.0625 bytes a weight; device_weights.zig q8Eligible), the routed experts from the 2-bit cache (960 KiB a
slot: 256 KiB of codes and 64 KiB of FP8 scales per projection; expert_q2.zig), TF_QWEN4_EXPERT_FORECAST_SRC=1 (the
next layer's mlp mixer and router again as the read-ahead's prediction, `ahead`). Each routed expert is counted
once (8 a layer): the split's late pass recomputes the slots that were missing at the gate, and those re-reads are
not in the floor. Embedding rows and the PLE n-gram rows are looked up on the host. The GDN state (FP32, 128 x 128
a value head) is read and written once a token; the full-attention cache is BF16 K and V (2 heads x 256) and the
indexer's keys (128) for --ctx positions (default 400).

STAGES_LOG: a log with QWEN4_GPU_STAGES_SUMMARY lines (TF_QWEN4_GPU_STAGES=1, or 3 for the kernel lines). Each
stage's measured GPU time is set beside its bytes as bytes / time. With level 3 the routed experts split into
gate, up, SwiGLU, down and the combine, and the lm_head is its own dispatch (head.3).

The floor (ms at a bandwidth) needs a bandwidth. --gbps N uses N (GB/s, 1e9 bytes). Without it the floor uses the
lm_head dispatch's own measured rate from the log (level 3: head.3, 515 MiB in one dispatch), which is a measured
rate the GPU reached on this device, not its peak. No bandwidth is assumed when neither is given.
"""
import json
import re
import struct
import sys
from pathlib import Path

MIB = 1 << 20


def headers(d):
    out = {}
    for f in sorted(d.glob("model-*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                out[k] = (v["dtype"], v["shape"], v["data_offsets"][1] - v["data_offsets"][0])
    return out


def resident_bytes(name, dtype, shape, stored, q4=False):
    if dtype == "BF16" and len(shape) == 2 and shape[1] % 64 == 0 and shape[0] * shape[1] >= MIB:
        if not (name.endswith(".mlp.gate.weight") or name.endswith(".mlp.shared_expert_gate.weight")):
            # 8-bit: a byte a weight; 4-bit (TF_QWEN4_RESIDENT_Q4=1): half; both with a BF16 scale and bias per 64
            return shape[0] * shape[1] * (9 if q4 else 17) // 16
    return stored


def stage_bytes(d, ctx, q4=False):
    cfg = json.loads((d / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    t = headers(d)
    b = {}

    def add(k, v):
        b[k] = b.get(k, 0) + v

    layer_mixer = {}
    layer_router = {}
    q8 = 0
    for name, (dt, sh, n) in t.items():
        if "visual" in name or name.startswith("mtp.") or ".experts." in name or "ngram_embedding.shard" in name:
            continue
        if "embed_tokens" in name:
            continue  # one row, looked up on the host (not placed as 8-bit)
        r = resident_bytes(name, dt, sh, n, q4)
        if r != n:
            q8 += r
        m = re.search(r"layers\.(\d+)\.", name)
        layer = int(m.group(1)) if m else None
        if name.startswith("lm_head"):
            add("lm_head", r)
        elif "language_model.hyper_connection_mixer" in name:
            add("readout", r)
        elif "_hyper_connection." in name:
            add("mixer", r)
            if "mlp_hyper_connection." in name:
                layer_mixer[layer] = layer_mixer.get(layer, 0) + r
        elif name.endswith(".mlp.gate.weight") or name.endswith(".mlp.shared_expert_gate.weight"):
            add("router", r)
            layer_router[layer] = layer_router.get(layer, 0) + r
        elif ".shared_expert." in name:
            add("shared", r)
        elif ".linear_attn." in name:
            add("gdn", r)
        elif ".self_attn." in name:
            add("attention", r)
        elif ".ple." in name:
            add("ple", r)
        else:
            add("other", r)
    layers = tc["num_hidden_layers"] if "num_hidden_layers" in tc else len(tc["layer_types"])
    # The read-ahead's prediction of layer l + 1 (l = 0 .. layers - 2): that layer's mlp mixer and router.
    for l in range(1, layers):
        add("ahead", layer_mixer.get(l, 0) + layer_router.get(l, 0))
    linear = sum(1 for x in tc["layer_types"] if x == "linear_attention")
    full = len(tc["layer_types"]) - linear
    gdn_state = tc["linear_num_value_heads"] * tc["linear_value_head_dim"] * tc["linear_key_head_dim"] * 4
    add("gdn_state", linear * 2 * gdn_state)
    kv = full * ctx * (2 * 2 * 256 * 2 + tc.get("indexer_head_dim", 128) * 2)
    add("kv", kv)
    top_k = tc["num_experts_per_tok"]
    proj = 256 * 1024 + 64 * 1024  # one projection of a 2-bit slot: codes and FP8 scales
    for p in ("routed_gate", "routed_up", "routed_down"):
        add(p, layers * top_k * proj)
    return b, q8, layers, top_k


def stages_of(log):
    s, k = {}, {}
    for line in Path(log).read_text(errors="replace").splitlines():
        m = re.match(r"QWEN4_GPU_STAGES_SUMMARY per_token (\w+?)(?:\.(\d+))?_us mean=(\d+)", line)
        if m:
            (k if m.group(2) is not None else s)[(m.group(1), int(m.group(2))) if m.group(2) is not None else m.group(1)] = int(m.group(3))
        m = re.match(r"QWEN4_GPU_STAGES_SUMMARY tokens=(\d+) .*sum_us mean=(\d+)", line)
        if m:
            s["_sum"] = int(m.group(2))
    return s, k


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    if not args:
        print(__doc__)
        return 2
    d = Path(args[0]).expanduser()
    s, k = stages_of(args[1]) if len(args) > 1 else ({}, {})
    # TF_QWEN4_RESIDENT_Q4=1: the log's QWEN4_RESIDENT_Q8 line says four_bit=N (N > 0); --q4 says so without a log.
    q4 = "q4" in argv or "--q4" in argv or (len(args) > 1 and re.search(r"^QWEN4_RESIDENT_Q8 .*four_bit=[1-9]", Path(args[1]).read_text(errors="replace"), re.M) is not None)
    b, q8, layers, top_k = stage_bytes(d, int(opts.get("ctx", 400)), q4)
    bits = 4 if q4 else 8
    print(f"resident {bits}-bit bytes: {q8 / MIB:.1f} MiB (the engine's QWEN4_RESIDENT_Q8 q8_mb), {layers} layers, top-{top_k}")
    # Rows: name, bytes, measured us (level 3 kernels when there, else the stage).
    def kern(stage, *idx):
        v = [k.get((stage, i)) for i in idx]
        return sum(v) if all(x is not None for x in v) and v else None

    def both(i):
        a, c = kern("early", i), kern("late", i)
        return (a or 0) + (c or 0) if a is not None or c is not None else None

    rows = [
        ("attention (full, 10 layers): q/k/v/o, indexer", b.get("attention", 0) + b.get("kv", 0), s.get("attention")),
        ("gdn (linear, 30 layers): qkv/z/a/b/out, state r+w", b.get("gdn", 0) + b.get("gdn_state", 0), s.get("gdn")),
        ("mixer (hyper-connection, 2 a layer)", b.get("mixer", 0), s.get("mixer")),
        ("router (BF16) and route", b.get("router", 0), s.get("router")),
        ("ahead (next layer's mlp mixer + router)", b.get("ahead", 0), s.get("ahead")),
        ("shared expert", b.get("shared", 0), s.get("shared")),
    ]
    head_last = max((i for (st, i) in k if st == "head"), default=None)
    if k and ("early", 3) in k:
        rows += [
            ("routed gate (2-bit, 8 x layers)", b["routed_gate"], both(0)),
            ("routed up (2-bit, 8 x layers)", b["routed_up"], both(1)),
            ("routed SwiGLU", 0, both(2)),
            ("routed down (2-bit, 8 x layers)", b["routed_down"], both(3)),
            ("routed combine", 0, kern("late", 4)),
        ]
    elif k:  # TF_QWEN4_Q2_WIDE=3: gate and up are one dispatch
        rows += [
            ("routed gate+up (2-bit, one dispatch)", b["routed_gate"] + b["routed_up"], both(0)),
            ("routed SwiGLU", 0, both(1)),
            ("routed down (2-bit, 8 x layers)", b["routed_down"], both(2)),
            ("routed combine", 0, kern("late", 3)),
        ]
    if k:
        rows += [
            ("readout mixer", b.get("readout", 0), kern("head", *range(head_last))),
            (f"lm_head ({bits}-bit)", b.get("lm_head", 0), kern("head", head_last)),
        ]
    else:
        routed = b["routed_gate"] + b["routed_up"] + b["routed_down"]
        er = (s.get("early") or 0) + (s.get("late") or 0) if ("early" in s or "late" in s) else None
        rows += [
            ("routed experts (2-bit, 8 x layers) + combine", routed, er),
            (f"head: readout mixer + lm_head ({bits}-bit)", b.get("readout", 0) + b.get("lm_head", 0), s.get("head")),
        ]
    rows += [("ple (layer 1: key/value projections)", b.get("ple", 0), s.get("ple"))]
    total = sum(r[1] for r in rows)
    bw = None
    src = None
    if "gbps" in opts:
        bw, src = float(opts["gbps"]) * 1e9, f"--gbps {opts['gbps']}"
    elif head_last is not None and k.get(("head", head_last)):
        bw, src = b["lm_head"] / (k[("head", head_last)] * 1e-6), f"the lm_head dispatch's measured rate (head.{head_last})"
    print(f"{'stage':52} {'MiB/token':>10} {'GPU us':>8} {'GB/s':>7} {'floor ms':>9}")
    for name, by, us in rows:
        rate = f"{by / (us * 1e-6) / 1e9:7.1f}" if us and by else f"{'':>7}"
        fl = f"{by / bw * 1e3:9.2f}" if bw else f"{'':>9}"
        print(f"{name:52} {by / MIB:10.1f} {us if us is not None else '':>8} {rate} {fl}")
    measured = sum(us for _, _, us in rows if us)
    print(f"{'total':52} {total / MIB:10.1f} {measured if measured else '':>8} {f'{total / (measured * 1e-6) / 1e9:7.1f}' if measured else '':>7} {f'{total / bw * 1e3:9.2f}' if bw else ''}")
    if "_sum" in s:
        print(f"stage passes' GPU time a token (sum_us mean): {s['_sum']} us; the rows above: {measured} us")
    if bw:
        print(f"floor bandwidth: {bw / 1e9:.1f} GB/s from {src}")
    else:
        print("floor: no bandwidth given and no measured lm_head dispatch in a log; pass --gbps N or a level-3 log")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
