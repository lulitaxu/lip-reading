import argparse
import hashlib
import time
from pathlib import Path

import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lipreading.ctc import greedy_decode
from lipreading.model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/lipnet-grid-v3-best.pt")
    args = parser.parse_args()
    path = Path(args.checkpoint)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    state = torch.load(path, map_location="cpu", weights_only=True)
    weights = state.get("model", state) if isinstance(state, dict) else state
    model = build_model()
    incompatible = model.load_state_dict(weights, strict=True)
    model.eval()
    params = sum(parameter.numel() for parameter in model.parameters())
    rng = np.random.default_rng(7)
    frames = rng.normal(0, 1, size=(1, 1, 75, 50, 100)).astype(np.float32)
    started = time.perf_counter()
    with torch.no_grad():
        logits = model(torch.from_numpy(frames))
    elapsed = time.perf_counter() - started
    print(f"checkpoint: {path}")
    print(f"size_mb: {path.stat().st_size / 1e6:.2f}")
    print(f"sha256: {digest}")
    print(f"state_keys: {len(weights)}")
    print(f"missing_keys: {len(incompatible.missing_keys)}")
    print(f"unexpected_keys: {len(incompatible.unexpected_keys)}")
    print(f"parameters: {params}")
    print(f"logits_shape: {tuple(logits.shape)}")
    print(f"logits_finite: {bool(torch.isfinite(logits).all())}")
    print(f"noise_decode: {greedy_decode(logits[0].numpy())!r}")
    print(f"forward_seconds_cpu: {elapsed:.3f}")


if __name__ == "__main__":
    main()
