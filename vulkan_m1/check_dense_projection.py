"""Compare a one-layer dense Q8 prefill dump with the CPU reference, grouped by output row."""
import argparse
import json
from pathlib import Path

import numpy as np

from dense_reference import Ckpt, bf16_round, bits_to_f32, load_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dump", type=Path)
    args = parser.parse_args()
    cfg = json.loads((args.checkpoint / "config.json").read_text())
    hidden, inter = cfg["hidden_size"], cfg["intermediate_size"]
    name = ("feed_forward.w2" if cfg["architectures"][0] == "Lfm3ForCausalLM"
            else "mlp.down_proj")

    def read(file, width):
        data = np.fromfile(args.dump / file, dtype="<u2")
        return bits_to_f32(data).reshape(-1, width)

    act = read("act.bf16", inter)
    actual = read("y.bf16", hidden)
    if len(act) != len(actual) or len(act) < 2:
        parser.error("expected a multi-token prefill with matching activation and output lengths")
    weights = load_matrix(Ckpt(str(args.checkpoint)), f"model.layers.0.{name}.weight", True)
    expected = bf16_round(act @ weights.T)
    # Using the captured activation isolates the projection from all earlier operations.
    failed = False
    for row in range(4):
        ref = expected[:, row::4]
        got = actual[:, row::4]
        scale = np.linalg.norm(ref)
        error = np.linalg.norm(ref - got) / scale if scale else np.inf
        print(f"row % 4 = {row}  relative L2 {error:.6g}  exact {np.mean(ref == got):.3%}")
        failed |= not np.isfinite(error) or error > 0.01
    if failed:
        raise SystemExit("dense projection mismatch")


if __name__ == "__main__":
    main()
