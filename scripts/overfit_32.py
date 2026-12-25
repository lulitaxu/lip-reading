import argparse
import random
import time
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    parser = argparse.ArgumentParser(description="Overfit 32 GRID clips, no augmentation. Pass: CER under 0.05.")
    parser.add_argument("--data-dir", default="/tmp/grid")
    parser.add_argument("--speaker", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=None, help="deprecated alias for --steps")
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    if args.epochs is not None:
        args.steps = args.epochs

    import torch
    from torch import nn

    from lipreading.ctc import greedy_decode
    from lipreading.grammar import edit_distance
    from lipreading.model import build_model
    from lipreading.vocab import encode
    from train_grid_v4 import collect_samples, load_crops

    samples = [item for item in collect_samples(Path(args.data_dir)) if item[0] == args.speaker]
    if len(samples) < 32:
        raise SystemExit(f"need GRID speaker {args.speaker} clips under {args.data_dir}, found {len(samples)}")
    random.Random(7).shuffle(samples)
    items = samples[:32]
    print("crops use strict FaceMesh; inspect a montage before trusting this run")
    crops = np.stack([load_crops(item[1]) for item in items]).astype(np.float32) / 255.0
    crops = (crops - crops.mean(axis=(1, 2, 3), keepdims=True)) / (crops.std(axis=(1, 2, 3), keepdims=True) + 1e-6)
    videos = torch.from_numpy(np.ascontiguousarray(crops[:, None]))
    texts = [item[2] for item in items]
    targets = [encode(text) for text in texts]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, "torch threads", torch.get_num_threads(), flush=True)
    started = time.time()
    model = build_model(cnn_dropout=0.0, gru_dropout=0.0).to(device)
    print("dropout off, steps", args.steps, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    for epoch in range(args.steps + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(videos.to(device))
        loss = criterion(
            logits.float().log_softmax(2).transpose(0, 1),
            torch.cat([torch.tensor(t) for t in targets]).to(device),
            torch.full((32,), logits.shape[1], dtype=torch.long, device=device),
            torch.tensor([len(t) for t in targets], device=device),
        )
        if epoch % 100 == 0 or epoch == args.steps:
            model.eval()
            with torch.no_grad():
                preds = [greedy_decode(item) for item in model(videos.to(device)).float().cpu().numpy()]
            cer = sum(edit_distance(t, p) for t, p in zip(texts, preds)) / sum(len(t) for t in texts)
            print("step", epoch, "loss", round(float(loss.detach()), 4), "train CER", round(cer, 4), "elapsed_s", round(time.time() - started), flush=True)
            print("true:", texts[0]); print("pred:", preds[0])
            if cer < 0.05:
                print("PASS overfit 32")
                return
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    raise SystemExit("FAIL overfit 32: pipeline or optimizer bug, do not scale up")


if __name__ == "__main__":
    main()
