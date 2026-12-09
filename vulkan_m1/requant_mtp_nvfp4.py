#!/usr/bin/env python3
"""
Standalone host tool: requantize Qwen4 MTP head's 256 BF16 experts into NVFP4
(exact same U8 nibble + F8_E4M3 group-16 scale + F32 global weight_scale_2 packing
as main layers 0..39), writing a standard .safetensors sidecar file (~432 MiB).

Usage:
  python3 vulkan_m1/requant_mtp_nvfp4.py <checkpoint_dir> [out_safetensors]
"""
import json
import os
import struct
import sys
import time
import numpy as np

# Build exact FP8 E4M3 positive finite LUT (codes 0..126; 127 is NaN)
def build_fp8_e4m3_lut():
    lut = np.zeros(127, dtype=np.float32)
    for code in range(127):
        e = (code >> 3) & 15
        m = code & 7
        if e == 0:
            lut[code] = m / 512.0
        else:
            lut[code] = (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return lut

FP8_LUT = build_fp8_e4m3_lut()  # strictly increasing, 0.0 .. 448.0
FP8_MIDS = 0.5 * (FP8_LUT[:-1] + FP8_LUT[1:])

# FP4 E2M1 positive levels (codes 0..7): [0, 0.5, 1, 1.5, 2, 3, 4, 6]
FP4_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
FP4_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

def bf16_bytes_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)

def quantize_nvfp4(mat_f32: np.ndarray):
    """Quantize [N, K] f32 matrix (K % 16 == 0) to (w_u8[N, K/2], sc_u8[N, K/16], gs_f32)."""
    N, K = mat_f32.shape
    assert K % 16 == 0
    G = K // 16
    abs_max = float(np.max(np.abs(mat_f32)))
    gs = np.float32(abs_max / (6.0 * 448.0) if abs_max > 0.0 else 1.0)

    blocks = mat_f32.reshape(N, G, 16)
    bmax = np.max(np.abs(blocks), axis=2)  # [N, G]
    s_ideal = bmax / (6.0 * gs)
    s_codes = np.searchsorted(FP8_MIDS, s_ideal, side="right").astype(np.uint8)
    s_vals = FP8_LUT[s_codes]  # [N, G]

    denom = s_vals * gs
    # Avoid div-by-zero for all-zero groups
    inv_denom = np.where(denom > 0.0, 1.0 / np.where(denom > 0.0, denom, 1.0), 0.0)
    scaled = blocks * inv_denom[:, :, None]  # [N, G, 16] in [-6, 6]

    signs = (scaled < 0.0).astype(np.uint8) << 3
    mags = np.searchsorted(FP4_MIDS, np.abs(scaled), side="right").astype(np.uint8)
    nibbles = (signs | mags).reshape(N, K)
    # Pack: low nibble = even k, high nibble = odd k
    w_u8 = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).astype(np.uint8)

    # Compute reconstruction RMSE for verification
    recon = np.where(signs != 0, -FP4_POS[mags], FP4_POS[mags]) * denom[:, :, None]
    err = mat_f32 - recon.reshape(N, K)
    rel_rmse = float(np.sqrt(np.mean(err * err)) / (np.sqrt(np.mean(mat_f32 * mat_f32)) + 1e-12))
    return w_u8, s_codes, gs, rel_rmse

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 requant_mtp_nvfp4.py <checkpoint_dir> [out_safetensors]")
        sys.exit(1)
    ckpt_dir = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) >= 3 else os.path.join(ckpt_dir, "mtp_experts_nvfp4.safetensors")

    idx = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))["weight_map"]
    k_gu = "mtp.layers.0.mlp.experts.gate_up_proj"
    k_dn = "mtp.layers.0.mlp.experts.down_proj"
    sh_gu = os.path.join(ckpt_dir, idx[k_gu])
    sh_dn = os.path.join(ckpt_dir, idx[k_dn])

    def read_hdr(path):
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            return 8 + hlen, hdr

    base_gu, hdr_gu = read_hdr(sh_gu)
    base_dn, hdr_dn = read_hdr(sh_dn)
    info_gu = hdr_gu[k_gu]
    info_dn = hdr_dn[k_dn]
    assert info_gu["dtype"] == "BF16" and info_dn["dtype"] == "BF16"
    E, GU_N, D = info_gu["shape"]  # [256, 1024, 2048]
    E2, D2, MI = info_dn["shape"]  # [256, 2048, 512]
    assert E == E2 and D == D2 and GU_N == 2 * MI
    print(f"Input: E={E} D={D} MI={MI} from {os.path.basename(sh_gu)}")

    # Pre-build safetensors header (exact byte offsets)
    tensors_meta = []
    cur_off = 0
    for e in range(E):
        for pname, w_shape, s_shape in [
            ("gate_proj", [MI, D // 2], [MI, D // 16]),
            ("up_proj", [MI, D // 2], [MI, D // 16]),
            ("down_proj", [D, MI // 2], [D, MI // 16]),
        ]:
            stem = f"mtp.layers.0.mlp.experts.{e}.{pname}"
            w_bytes = int(np.prod(w_shape))
            s_bytes = int(np.prod(s_shape))
            tensors_meta.append((f"{stem}.weight", "U8", w_shape, cur_off, cur_off + w_bytes))
            cur_off += w_bytes
            tensors_meta.append((f"{stem}.weight_scale", "F8_E4M3", s_shape, cur_off, cur_off + s_bytes))
            cur_off += s_bytes
            tensors_meta.append((f"{stem}.weight_scale_2", "F32", [], cur_off, cur_off + 4))
            cur_off += 4

    header_dict = {
        "__metadata__": {
            "format": "pt",
            "source_checkpoint": os.path.basename(ckpt_dir.rstrip("/")),
            "quant": "nvfp4_e2m1_g16_e4m3_f32",
        }
    }
    for name, dt, shape, o0, o1 in tensors_meta:
        header_dict[name] = {"dtype": dt, "shape": shape, "data_offsets": [o0, o1]}
    hdr_bytes = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    t0 = time.time()
    rmses = []
    gu_off0 = base_gu + info_gu["data_offsets"][0]
    dn_off0 = base_dn + info_dn["data_offsets"][0]
    gu_expert_bytes = GU_N * D * 2
    dn_expert_bytes = D * MI * 2

    with open(sh_gu, "rb") as fgu, open(sh_dn, "rb") as fdn, open(out_path, "wb") as fout:
        fout.write(struct.pack("<Q", len(hdr_bytes)))
        fout.write(hdr_bytes)
        for e in range(E):
            fgu.seek(gu_off0 + e * gu_expert_bytes)
            raw_gu = np.frombuffer(fgu.read(gu_expert_bytes), dtype=np.uint16).reshape(GU_N, D)
            f32_gu = bf16_bytes_to_f32(raw_gu)
            gate_f32 = f32_gu[:MI, :]
            up_f32 = f32_gu[MI:, :]

            fdn.seek(dn_off0 + e * dn_expert_bytes)
            raw_dn = np.frombuffer(fdn.read(dn_expert_bytes), dtype=np.uint16).reshape(D, MI)
            down_f32 = bf16_bytes_to_f32(raw_dn)

            for mat in (gate_f32, up_f32, down_f32):
                w_u8, s_u8, gs_f32, rmse = quantize_nvfp4(mat)
                rmses.append(rmse)
                fout.write(w_u8.tobytes())
                fout.write(s_u8.tobytes())
                fout.write(struct.pack("<f", float(gs_f32)))

            if (e + 1) % 64 == 0:
                print(f"  quantized {e + 1}/{E} experts ({time.time() - t0:.1f}s, mean_rel_rmse={np.mean(rmses):.4f})")

    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"DONE: {out_path} ({sz_mb:.1f} MiB) in {time.time() - t0:.1f}s | mean_rel_rmse={np.mean(rmses):.4f} max_rel_rmse={np.max(rmses):.4f}")

if __name__ == "__main__":
    main()
