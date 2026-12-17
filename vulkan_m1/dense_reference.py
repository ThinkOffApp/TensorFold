#!/usr/bin/env python3
"""CPU reference for the dense Vulkan engine (vk_dense.zig), numpy only.

  dense_reference.py make SRC_MODEL_DIR OUT_DIR [--layers N] [--layer-types a,b,..] [--window W] [--seed S]
      A synthetic checkpoint with SRC's config.json (fewer layers), random BF16 weights of the real shapes, and SRC's
      tokenizer and template files. Llama checkpoints are written as model-00000-of-00001.safetensors with an index,
      LFM3 as model.safetensors, like the real repositories.

  dense_reference.py check MODEL_DIR IDS PREFILL_N ENGINE_LOGITS [--bf16-weights]
      Runs the same tokens as `dense-vk logits` and compares every logits row with the engine's. The default
      dequantizes the engine's own 4-bit weights (the same rounding as quantRows), so the two sides differ only by
      summation order and the bf16 rounding points; --bf16-weights uses the checkpoint's weights instead, which shows
      what the 4-bit weights change. Exits 1 when a row's greedy token differs although its reference margin is more
      than twice that row's largest logit error, or the worst logit error is over the tolerance.

The forward follows modeling_llama / modeling_lfm3 with the engine's storage points: an f32 residual; bf16 after
every norm, projection, RoPE, attention output, gate, conv product and SwiGLU; RoPE cos and sin from f32 angles
rounded to bf16 (as Hugging Face casts them to the model dtype).
"""
import json
import os
import struct
import sys

import numpy as np


def bf16_round(x):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    r = np.where(nan, (u >> 16) | 0x40, r).astype(np.uint32)
    return (r << 16).view(np.float32)


def bits_to_f32(b16):
    return (b16.astype(np.uint32) << 16).view(np.float32)


# ---------------------------------------------------------------- safetensors

class Ckpt:
    def __init__(self, d):
        self.d = d
        idx = os.path.join(d, "model.safetensors.index.json")
        shards = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
        self.t = {}
        for s in shards:
            p = os.path.join(d, s)
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            for k, v in h.items():
                if k != "__metadata__":
                    self.t[k] = (p, 8 + n + v["data_offsets"][0], v["dtype"], v["shape"])

    def has(self, k):
        return k in self.t

    def get(self, k, rows=None):
        p, off, dt, shape = self.t[k]
        assert dt in ("BF16", "F32"), (k, dt)
        es = 2 if dt == "BF16" else 4
        cols = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        r0, r1 = (0, shape[0]) if rows is None else rows
        with open(p, "rb") as f:
            f.seek(off + r0 * cols * es)
            raw = f.read((r1 - r0) * cols * es)
        if dt == "BF16":
            a = bits_to_f32(np.frombuffer(raw, dtype=np.uint16))
        else:
            a = np.frombuffer(raw, dtype=np.float32).copy()
        return a.reshape([r1 - r0] + list(shape[1:]))

    def raw_bf16(self, k, rows):
        p, off, dt, shape = self.t[k]
        assert dt == "BF16"
        cols = shape[1]
        with open(p, "rb") as f:
            f.seek(off + rows[0] * cols * 2)
            return np.frombuffer(f.read((rows[1] - rows[0]) * cols * 2), dtype=np.uint16).reshape(-1, cols)


def write_safetensors(path, tensors):
    hdr, off, blobs = {}, 0, []
    for k, a in tensors.items():
        b = a.tobytes()
        hdr[k] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


# ---------------------------------------------------------------- 4-bit weights, as quantRows

def q_dequant(raw16, top):
    """raw16: uint16 bf16 bits [rows][k] -> f32 [rows][k] of q * scale + bias (group 64); top is 255 or 15."""
    rows, k = raw16.shape
    v = bits_to_f32(raw16).reshape(rows, k // 64, 64)
    lo = v.min(axis=2)
    hi = v.max(axis=2)
    span = (hi - lo).astype(np.float32)
    scale = np.where(span > 0, span / np.float32(top), np.float32(0.0)).astype(np.float32)
    sc = bf16_round(scale)
    bi = bf16_round(lo)
    inv = np.where(sc > 0, np.float32(1.0) / np.where(sc > 0, sc, 1), np.float32(0.0)).astype(np.float32)
    x = ((v - bi[..., None]).astype(np.float32) * inv[..., None]).astype(np.float32)
    q = np.clip(np.sign(x) * np.floor(np.abs(x) + np.float32(0.5)), 0, top).astype(np.float32)
    return (q * sc[..., None] + bi[..., None]).astype(np.float32).reshape(rows, k)


def load_matrix(ck, name, q4):
    p, off, dt, shape = ck.t[name]
    if not q4:
        return ck.get(name)
    out = np.empty(shape, dtype=np.float32)
    step = max(1, (64 << 20) // (shape[1] * 4))
    for r in range(0, shape[0], step):
        e = min(shape[0], r + step)
        out[r:e] = q_dequant(ck.raw_bf16(name, (r, e)), 15 if os.environ.get("TF_VK_DENSE_BITS") == "4" else 255)
    return out


# ---------------------------------------------------------------- the forward

def rmsnorm_bf16(x, w, eps):
    inv = np.float32(1.0) / np.sqrt(np.mean(x.astype(np.float64) ** 2) + eps).astype(np.float32)
    return bf16_round(w * bf16_round(x * inv))


def silu(x):
    return x / (1.0 + np.exp(-x))


class Model:
    def __init__(self, d, q4=True):
        self.cfg = cfg = json.load(open(os.path.join(d, "config.json")))
        self.arch = "lfm3" if cfg["architectures"][0] == "Lfm3ForCausalLM" else "llama"
        self.ck = ck = Ckpt(d)
        self.H = cfg["hidden_size"]
        self.nh = cfg["num_attention_heads"]
        self.nkv = cfg.get("num_key_value_heads", self.nh)
        self.D = cfg.get("head_dim", self.H // self.nh)
        self.I = cfg["intermediate_size"]
        self.V = cfg["vocab_size"]
        llama = self.arch == "llama"
        self.eps = cfg.get("rms_norm_eps", 1e-6) if llama else cfg.get("norm_eps", 1e-5)
        nl = cfg["num_hidden_layers"]
        self.kinds = ["full_attention"] * nl if llama else cfg["layer_types"]
        self.window = cfg.get("sliding_window", 0) if not llama else 0
        self.sandwich = (not llama) and cfg.get("use_sandwich_norm", False)
        self.conv_l = cfg.get("conv_L_cache", 0)
        if llama:
            self.rope = {"full_attention": (cfg.get("rope_theta", 10000.0), self.D // 2)}
        else:
            self.rope = {}
            for k, p in cfg["rope_parameters"].items():
                self.rope[k] = (p["rope_theta"], int(p.get("partial_rotary_factor", 1.0) * self.D) // 2)
        P = "model.layers.%d."
        self.L = []
        for i in range(nl):
            p = P % i
            lay = {"kind": self.kinds[i]}
            lay["n1"] = ck.get(p + ("input_layernorm.weight" if llama else "operator_norm.weight"))
            lay["n2"] = ck.get(p + ("post_attention_layernorm.weight" if llama else "ffn_norm.weight"))
            if self.sandwich:
                lay["pn1"] = ck.get(p + "post_operator_norm.weight")
                lay["pn2"] = ck.get(p + "post_ffn_norm.weight")
            g = p + ("mlp.gate_proj.weight" if llama else "feed_forward.w1.weight")
            u = p + ("mlp.up_proj.weight" if llama else "feed_forward.w3.weight")
            dn = p + ("mlp.down_proj.weight" if llama else "feed_forward.w2.weight")
            lay["g"], lay["u"], lay["d"] = load_matrix(ck, g, q4), load_matrix(ck, u, q4), load_matrix(ck, dn, q4)
            if self.kinds[i] == "conv":
                lay["in"] = load_matrix(ck, p + "conv.in_proj.weight", q4)
                lay["out"] = load_matrix(ck, p + "conv.out_proj.weight", q4)
                lay["cw"] = ck.get(p + "conv.conv.weight").reshape(self.H, self.conv_l)
                lay["state"] = np.zeros((self.conv_l - 1, self.H), dtype=np.float32)
            else:
                lay["q"] = load_matrix(ck, p + "self_attn.q_proj.weight", q4)
                lay["k"] = load_matrix(ck, p + "self_attn.k_proj.weight", q4)
                lay["v"] = load_matrix(ck, p + "self_attn.v_proj.weight", q4)
                lay["o"] = load_matrix(ck, p + "self_attn.o_proj.weight", q4)
                if not llama:
                    lay["gate"] = load_matrix(ck, p + "self_attn.gate_proj.weight", q4)
                    lay["qn"] = ck.get(p + "self_attn.q_norm.weight")
                    lay["kn"] = ck.get(p + "self_attn.k_norm.weight")
                lay["K"], lay["Vc"] = [], []
            self.L.append(lay)
        self.final = ck.get("model.norm.weight" if llama else "model.embedding_norm.weight")
        tie = cfg.get("tie_word_embeddings", not llama)
        lm = "lm_head.weight" if (not tie and ck.has("lm_head.weight")) else "model.embed_tokens.weight"
        self.lm = load_matrix(ck, lm, q4)
        self.pos = 0

    def rope_cs(self, kind, pos):
        theta, nf = self.rope.get(kind, self.rope.get("full_attention"))
        i = np.arange(self.D // 2)
        inv = np.where(i < nf, (1.0 / theta ** (2.0 * i / self.D)), 0.0).astype(np.float32)
        ang = (np.float32(pos) * inv).astype(np.float32).astype(np.float64)
        return bf16_round(np.cos(ang).astype(np.float32)), bf16_round(np.sin(ang).astype(np.float32))

    def step(self, tok):
        H, D, nh, nkv = self.H, self.D, self.nh, self.nkv
        r = self.ck.get("model.embed_tokens.weight", rows=(tok, tok + 1))[0].astype(np.float32)
        for lay in self.L[:int(os.environ.get("TF_VK_DENSE_LAYERS", len(self.L)))]:
            xn = rmsnorm_bf16(r, lay["n1"], self.eps)
            if lay["kind"] == "conv":
                bcx = bf16_round(lay["in"] @ xn)
                B, C, x = bcx[:H], bcx[H:2 * H], bcx[2 * H:]
                bx = bf16_round(B * x)
                win = np.concatenate([lay["state"], bx[None]], axis=0)  # [L][H], last tap = current
                y = bf16_round(np.einsum("lh,hl->h", win.astype(np.float64), lay["cw"].astype(np.float64)).astype(np.float32))
                lay["state"] = win[1:]
                mix = bf16_round(C * y)
                o2 = bf16_round(lay["out"] @ mix)
            else:
                q = bf16_round(lay["q"] @ xn).reshape(nh, D)
                k = bf16_round(lay["k"] @ xn).reshape(nkv, D)
                v = bf16_round(lay["v"] @ xn).reshape(nkv, D)
                if "qn" in lay:
                    q = np.stack([rmsnorm_bf16(q[h], lay["qn"], self.eps) for h in range(nh)])
                    k = np.stack([rmsnorm_bf16(k[h], lay["kn"], self.eps) for h in range(nkv)])
                cs, sn = self.rope_cs(lay["kind"], self.pos)

                def rope(a):
                    a1, a2 = a[:, :D // 2], a[:, D // 2:]
                    return bf16_round(np.concatenate([a1 * cs - a2 * sn, a2 * cs + a1 * sn], axis=1).astype(np.float32))
                q, k = rope(q), rope(k)
                lay["K"].append(k)
                lay["Vc"].append(v)
                Ks = np.stack(lay["K"])  # [T][nkv][D]
                Vs = np.stack(lay["Vc"])
                lo = 0
                if lay["kind"] == "sliding_attention" and self.window > 0:
                    lo = max(0, self.pos + 1 - self.window)
                out = np.empty((nh, D), dtype=np.float32)
                g = nh // nkv
                for h in range(nh):
                    kk = Ks[lo:, h // g].astype(np.float64)
                    s = (kk @ q[h].astype(np.float64)) / np.sqrt(D)
                    p = np.exp(s - s.max())
                    o = (p @ Vs[lo:, h // g].astype(np.float64)) / p.sum()
                    out[h] = bf16_round(o.astype(np.float32))
                if "gate" in lay:
                    gate = bf16_round(lay["gate"] @ xn)
                    sig = bf16_round((1.0 / (1.0 + np.exp(-gate.astype(np.float64)))).astype(np.float32))
                    out = bf16_round(out * sig[:, None])
                o2 = bf16_round(lay["o"] @ out.reshape(-1))
            if self.sandwich:
                r = r + rmsnorm_bf16(o2, lay["pn1"], self.eps)
            else:
                r = r + o2
            xn = rmsnorm_bf16(r, lay["n2"], self.eps)
            gg = bf16_round(lay["g"] @ xn)
            uu = bf16_round(lay["u"] @ xn)
            a = bf16_round(bf16_round(silu(gg.astype(np.float64)).astype(np.float32)) * uu)
            f2 = bf16_round(lay["d"] @ a)
            r = r + (rmsnorm_bf16(f2, lay["pn2"], self.eps) if self.sandwich else f2)
        self.pos += 1
        return bf16_round(self.lm @ rmsnorm_bf16(r, self.final, self.eps))


# ---------------------------------------------------------------- commands

def make(src, out, layers=None, layer_types=None, window=None, seed=1):
    cfg = json.load(open(os.path.join(src, "config.json")))
    lfm = cfg["architectures"][0] == "Lfm3ForCausalLM"
    if layer_types:
        cfg["layer_types"] = layer_types
        cfg["num_hidden_layers"] = len(layer_types)
    elif layers:
        cfg["num_hidden_layers"] = layers
        if lfm:
            cfg["layer_types"] = cfg["layer_types"][:layers]
    if window and lfm:
        cfg["sliding_window"] = window
    os.makedirs(out, exist_ok=True)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    for f in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        if os.path.exists(os.path.join(src, f)):
            with open(os.path.join(src, f), "rb") as a, open(os.path.join(out, f), "wb") as b:
                b.write(a.read())
    rng = np.random.default_rng(seed)
    H, nh = cfg["hidden_size"], cfg["num_attention_heads"]
    nkv, D = cfg.get("num_key_value_heads", nh), cfg.get("head_dim", H // nh)
    I, V = cfg["intermediate_size"], cfg["vocab_size"]

    def w(*shape, scale=0.02):
        a = (rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)).astype(np.float32)
        return (bf16_round(a).view(np.uint32) >> 16).astype(np.uint16)

    def norm(n):
        return (bf16_round((1.0 + rng.standard_normal(n).astype(np.float32) * 0.1).astype(np.float32)).view(np.uint32) >> 16).astype(np.uint16)
    # A tied head with large embedding rows would only echo the input token; small rows let the layers decide.
    t = {"model.embed_tokens.weight": w(V, H, scale=0.05 if lfm else 1.0)}
    for i in range(cfg["num_hidden_layers"]):
        p = "model.layers.%d." % i
        kind = cfg["layer_types"][i] if lfm else "full_attention"
        if lfm:
            t[p + "operator_norm.weight"] = norm(H)
            t[p + "ffn_norm.weight"] = norm(H)
            if cfg.get("use_sandwich_norm"):
                t[p + "post_operator_norm.weight"] = norm(H)
                t[p + "post_ffn_norm.weight"] = norm(H)
            t[p + "feed_forward.w1.weight"] = w(I, H)
            t[p + "feed_forward.w3.weight"] = w(I, H)
            t[p + "feed_forward.w2.weight"] = w(H, I)
        else:
            t[p + "input_layernorm.weight"] = norm(H)
            t[p + "post_attention_layernorm.weight"] = norm(H)
            t[p + "mlp.gate_proj.weight"] = w(I, H)
            t[p + "mlp.up_proj.weight"] = w(I, H)
            t[p + "mlp.down_proj.weight"] = w(H, I)
        if kind == "conv":
            t[p + "conv.in_proj.weight"] = w(3 * H, H, scale=0.05)
            t[p + "conv.out_proj.weight"] = w(H, H)
            t[p + "conv.conv.weight"] = w(H, 1, cfg["conv_L_cache"], scale=0.3)
        else:
            t[p + "self_attn.q_proj.weight"] = w(nh * D, H, scale=0.05)
            t[p + "self_attn.k_proj.weight"] = w(nkv * D, H, scale=0.05)
            t[p + "self_attn.v_proj.weight"] = w(nkv * D, H)
            t[p + "self_attn.o_proj.weight"] = w(H, nh * D)
            if lfm:
                t[p + "self_attn.gate_proj.weight"] = w(nh, H)
                t[p + "self_attn.q_norm.weight"] = norm(D)
                t[p + "self_attn.k_norm.weight"] = norm(D)
    t["model.norm.weight" if not lfm else "model.embedding_norm.weight"] = norm(H)
    if not cfg.get("tie_word_embeddings", lfm):
        t["lm_head.weight"] = w(V, H, scale=0.05)
    if lfm:
        write_safetensors(os.path.join(out, "model.safetensors"), t)
    else:
        name = "model-00000-of-00001.safetensors"
        write_safetensors(os.path.join(out, name), t)
        json.dump({"metadata": {}, "weight_map": {k: name for k in t}}, open(os.path.join(out, "model.safetensors.index.json"), "w"))
    print("wrote", out, cfg["num_hidden_layers"], "layers")


def check(d, ids, pre, engine_path, bf16_weights=False, tol=None):
    m = Model(d, q4=not bf16_weights)
    V = m.V
    eng = bits_to_f32(np.fromfile(engine_path, dtype=np.uint16)).reshape(-1, V)
    rows = []
    for i, t in enumerate(ids):
        lg = m.step(t)
        if i >= pre - 1:
            rows.append(lg)
    assert len(rows) == eng.shape[0], (len(rows), eng.shape)
    worst, misses, bad = 0.0, 0, 0
    for r, (ref, got) in enumerate(zip(rows, eng)):
        err = float(np.max(np.abs(ref - got)))
        spread = float(np.std(ref))
        worst = max(worst, err / spread)
        ra, ga = int(np.argmax(ref)), int(np.argmax(got))
        top = np.sort(ref)[-2:]
        margin = float(top[1] - top[0])
        ok = ra == ga
        if not ok:
            misses += 1
            # a reference margin within the rounding noise may go either way
            if margin > 2 * err:
                bad += 1
        print(f"row {r:3d} pos {pre - 1 + r:4d}: ref top1 {ra:6d} engine top1 {ga:6d} {'same' if ok else 'DIFF'}"
              f"  max|err| {err:.4f}  ({err / spread:.4f} of logit std {spread:.3f})  ref margin {margin:.4f}")
    lim = tol if tol is not None else (0.1 if not bf16_weights else 1e9)
    print(f"rows {len(rows)}  greedy differs {misses} (clear differences {bad})  worst max|err| / std {worst:.4f}")
    return 0 if bad == 0 and worst <= lim else 1


def main(argv):
    if len(argv) >= 3 and argv[0] == "make":
        kw = {}
        rest = argv[3:]
        while rest:
            k, v = rest[0], rest[1]
            rest = rest[2:]
            if k == "--layers":
                kw["layers"] = int(v)
            elif k == "--layer-types":
                kw["layer_types"] = v.split(",")
            elif k == "--window":
                kw["window"] = int(v)
            elif k == "--seed":
                kw["seed"] = int(v)
        make(argv[1], argv[2], **kw)
        return 0
    if len(argv) >= 5 and argv[0] == "check":
        ids = [int(x) for x in argv[2].strip("[]").split(",") if x.strip()]
        return check(argv[1], ids, int(argv[3]), argv[4], bf16_weights="--bf16-weights" in argv)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
