import argparse
import copy
import glob
import json
import math
import os
import random
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VAL_SPEAKER = 10
TRAIN_SPEAKERS = [speaker for speaker in range(1, 21) if speaker != VAL_SPEAKER]
ZENODO = "https://zenodo.org/records/3625687/files"
# Zenodo alignments.zip folders are mis-assigned for these speakers. Verified
# 2026-12-25 by matching each speaker zip central-directory stem set against
# every alignment folder stem set: each video set matches exactly one folder.
ALIGN_TO_SPEAKER = {5: 6, 6: 5, 10: 11, 11: 12, 12: 13, 13: 10, 14: 15, 15: 14, 18: 19, 19: 18, 21: 20}
EXPECTED_CLIPS = 1000


def archive_ok(path, name):
    if not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            names = [item for item in archive.namelist() if "__MACOSX" not in item]
    except zipfile.BadZipFile:
        return False
    if name == "alignments.zip":
        return sum(item.endswith(".align") for item in names) >= 34000
    return sum(item.endswith(".mpg") for item in names) == EXPECTED_CLIPS


def fetch(data_dir, name, attempts=5):
    path = data_dir / name
    for attempt in range(1, attempts + 1):
        if archive_ok(path, name):
            return path
        print("download", name, "attempt", attempt, flush=True)
        result = subprocess.run(
            ["wget", "-c", "--tries=20", "--timeout=30", "-q", f"{ZENODO}/{name}", "-O", str(path)],
        )
        if result.returncode == 0 and archive_ok(path, name):
            return path
        print("retry", name, "wget exit", result.returncode, "size", path.stat().st_size if path.exists() else 0, flush=True)
    raise SystemExit(f"{name} download incomplete or corrupt after {attempts} attempts, rerun to resume")


def preflight(names):
    import urllib.request

    for name in names:
        request = urllib.request.Request(f"{ZENODO}/{name}", method="HEAD")
        with urllib.request.urlopen(request, timeout=30) as response:
            size = int(response.headers.get("Content-Length") or 0)
        if size <= 0:
            raise SystemExit(f"preflight failed for {name}: no content length")
        print("preflight ok", name, size, flush=True)


def extract(data_dir, name, marker):
    suffix = ".align" if name == "alignments.zip" else ".mpg"
    existing = [item for item in marker.rglob(f"*{suffix}") if "__MACOSX" not in str(item)] if marker.exists() else []
    needed = 34000 if name == "alignments.zip" else EXPECTED_CLIPS
    if len(existing) >= needed:
        return
    archive_path = fetch(data_dir, name)
    with zipfile.ZipFile(archive_path) as archive:
        members = [item for item in archive.namelist() if "__MACOSX" not in item and not item.endswith("Thumbs.db")]
        archive.extractall(data_dir, members=members)
    existing = [item for item in marker.rglob(f"*{suffix}") if "__MACOSX" not in str(item)]
    if len(existing) < needed:
        raise SystemExit(f"{name} extracted {len(existing)} {suffix} files, expected {needed}")
    archive_path.unlink(missing_ok=True)
    print("ready", name, len(existing), suffix, "zip removed to save disk", flush=True)


def speaker_of(path):
    for part in Path(path).parts:
        match = re.fullmatch(r"s([0-9]+)", part)
        if match:
            return int(match.group(1))
    return 0


def collect_samples(data_dir):
    videos = {}
    for pattern in ("**/*.mpg", "**/*.mp4"):
        for video_path in glob.glob(str(data_dir / pattern), recursive=True):
            if "__MACOSX" in video_path:
                continue
            key = (speaker_of(video_path), Path(video_path).stem)
            videos.setdefault(key, video_path)
    samples = []
    seen = set()
    for align_path in sorted(glob.glob(str(data_dir / "**/*.align"), recursive=True)):
        if "__MACOSX" in align_path:
            continue
        speaker = speaker_of(align_path)
        speaker = ALIGN_TO_SPEAKER.get(speaker, speaker)
        key = (speaker, Path(align_path).stem)
        if key in seen or key not in videos:
            continue
        seen.add(key)
        words = []
        for line in open(align_path):
            parts = line.split()
            if len(parts) == 3 and parts[2] != "sil":
                words.append(parts[2])
        if words:
            samples.append((speaker, videos[key], " ".join(words)))
    return samples


def validate_samples(samples, expected=EXPECTED_CLIPS):
    counts = {}
    for speaker, _, _ in samples:
        counts[speaker] = counts.get(speaker, 0) + 1
    print("speaker counts", {speaker: counts.get(speaker, 0) for speaker in range(1, 21)}, flush=True)
    wanted = set(TRAIN_SPEAKERS + [VAL_SPEAKER])
    bad = sorted(speaker for speaker in wanted if counts.get(speaker, 0) != expected)
    unexpected = sorted(set(counts) - wanted)
    if bad or unexpected:
        raise SystemExit(
            f"early guard: exact speaker set required, wrong-count speakers {bad}, "
            f"unexpected {unexpected}, counts {counts}. Fix downloads before preprocessing."
        )
    return counts


def select_val_items(samples, count=200, seed=7):
    items = [item for item in samples if item[0] == VAL_SPEAKER]
    random.Random(seed).shuffle(items)
    return items[:count]


def constant_baseline_cer(texts, guess="bin blue at a zero now"):
    return sum(edit_distance(text, guess) for text in texts) / max(1, sum(len(text) for text in texts))


def baseline_cers(texts):
    from lipreading.baseline import baseline_report

    return baseline_report(texts)


def load_crops(video_path, return_misses=False):
    import cv2

    from lipreading.preprocess import mouth_crop_sequence, resize_gray, to_gray

    capture = cv2.VideoCapture(video_path)
    frames = []
    while len(frames) < 75:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise ValueError(f"no frames decoded from {video_path}")
    raw_crops, misses = mouth_crop_sequence(frames)
    crops = [resize_gray(to_gray(crop)) for crop in raw_crops]
    while len(crops) < 75:
        crops.append(crops[-1])
    stacked = np.stack(crops).astype(np.uint8)
    return (stacked, misses) if return_misses else stacked


def cache_split(items, cache_path):
    meta_path = cache_path.with_suffix(".json")
    if cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["texts"] == [item[2] for item in items]:
            return np.memmap(cache_path, dtype=np.uint8, mode="r", shape=(len(items), 75, 50, 100)), meta["texts"]
    crops = np.memmap(cache_path, dtype=np.uint8, mode="w+", shape=(len(items), 75, 50, 100))
    total_misses = 0
    for index, item in enumerate(items):
        crops[index], misses = load_crops(item[1], return_misses=True)
        total_misses += misses
        if (index + 1) % 500 == 0:
            crops.flush()
            print("cached", index + 1, "/", len(items), flush=True)
    crops.flush()
    print("face-miss frames reused from previous crop", total_misses, "of", len(items) * 75, flush=True)
    texts = [item[2] for item in items]
    meta_path.write_text(json.dumps({"texts": texts, "speakers": [item[0] for item in items]}))
    return crops, texts


def augment(frames, rng):
    frames = frames.astype(np.float32)
    if rng.random() < 0.5:
        frames = frames[:, :, ::-1].copy()
    if rng.random() < 0.7:
        dy = int(rng.integers(-3, 4))
        dx = int(rng.integers(-5, 6))
        padded = np.pad(frames, ((0, 0), (3, 3), (5, 5)), mode="edge")
        frames = padded[:, 3 + dy : 3 + dy + frames.shape[1], 5 + dx : 5 + dx + frames.shape[2]]
    if rng.random() < 0.7:
        frames = frames * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12)
    if rng.random() < 0.5:
        rate = rng.uniform(0.9, 1.1)
        new_length = max(2, int(round(frames.shape[0] / rate)))
        positions = np.linspace(0, frames.shape[0] - 1, new_length).round().astype(int)
        frames = frames[positions]
        if new_length < 75:
            frames = np.concatenate([frames, np.repeat(frames[-1:], 75 - new_length, axis=0)])
        elif new_length > 75:
            start = (new_length - 75) // 2
            frames = frames[start : start + 75]
    if rng.random() < 0.3:
        start = int(rng.integers(0, 65))
        frames[start : start + int(rng.integers(3, 11))] = frames.mean()
    return np.clip(frames, 0, 255)


def edit_distance(truth, prediction):
    previous = list(range(len(prediction) + 1))
    for i, truth_char in enumerate(truth, 1):
        current = [i]
        for j, pred_char in enumerate(prediction, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (truth_char != pred_char)))
        previous = current
    return previous[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/tmp/grid")
    parser.add_argument("--work-dir", default="/kaggle/working")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--warm-start", default="")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    names = [f"s{speaker}.zip" for speaker in TRAIN_SPEAKERS + [VAL_SPEAKER]] + ["alignments.zip"]
    if args.preflight_only:
        preflight(names)
        return

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    from lipreading.ctc import greedy_decode
    from lipreading.model import build_model
    from lipreading.vocab import encode

    if not torch.cuda.is_available():
        raise SystemExit("enable a Kaggle GPU accelerator first")
    device = "cuda"
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    data_dir = Path(args.data_dir)
    work_dir = Path(args.work_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    if args.download:
        preflight(names)
        extract(data_dir, "alignments.zip", data_dir / "alignments")
        for speaker in TRAIN_SPEAKERS + [VAL_SPEAKER]:
            extract(data_dir, f"s{speaker}.zip", data_dir / f"s{speaker}")

    samples = collect_samples(data_dir)
    validate_samples(samples)
    train_items = [item for item in samples if item[0] in TRAIN_SPEAKERS]
    val_items = select_val_items(samples, 200, seed=7)
    print("train", len(train_items), "speakers", sorted({item[0] for item in train_items}))
    print("val", len(val_items), "held-out speaker", VAL_SPEAKER, "seeded random, not first-sorted")
    print("val command counts", {word: sum(1 for item in val_items if item[2].split()[0] == word) for word in ("bin", "lay", "place", "set")})
    for name, (guess, score) in baseline_cers([item[2] for item in val_items]).items():
        print("no-video baseline", name, round(score, 4), repr(guess))
    if len(train_items) != 19000 or len(val_items) != 200:
        raise SystemExit("early guard: expected 19000 train clips and 200 val clips")
    train_crops, train_texts = cache_split(train_items, work_dir / "train-crops-v4.dat")
    val_crops, val_texts = cache_split(val_items, work_dir / "val-crops-v4.dat")

    class GridDataset(Dataset):
        def __init__(self, crops, texts, training):
            self.crops = crops
            self.texts = texts
            self.training = training

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, index):
            frames = np.array(self.crops[index])
            if self.training:
                frames = augment(frames, np.random.default_rng(random.randrange(2**31)))
            batch = frames.astype(np.float32) / 255.0
            batch = (batch - batch.mean()) / (batch.std() or 1.0)
            return torch.from_numpy(np.ascontiguousarray(batch[None])), torch.tensor(encode(self.texts[index]), dtype=torch.long)

    def collate(batch):
        videos = torch.stack([item[0] for item in batch])
        targets = torch.cat([item[1] for item in batch])
        lengths = torch.tensor([len(item[1]) for item in batch], dtype=torch.long)
        return videos, targets, lengths

    train_loader = DataLoader(
        GridDataset(train_crops, train_texts, True),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=2,
        pin_memory=True,
    )
    model = build_model().to(device)
    if args.warm_start:
        print("WARNING warm-starting from a v1-v3 checkpoint that never beat the no-video baseline; fresh start is the default")
        state = torch.load(args.warm_start, map_location=device, weights_only=True)
        model.load_state_dict(state.get("model", state))
        print("warm-started from", args.warm_start)
    ema = copy.deepcopy(model).eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)

    def lr_at(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda")

    def evaluate(network, label):
        loader = DataLoader(GridDataset(val_crops, val_texts, False), batch_size=16, shuffle=False, collate_fn=collate)
        predictions = []
        network.eval()
        with torch.no_grad():
            for videos, _, _ in loader:
                with torch.amp.autocast("cuda"):
                    logits = network(videos.to(device, non_blocking=True)).float().cpu().numpy()
                predictions.extend(greedy_decode(item) for item in logits)
        chars = sum(len(text) for text in val_texts)
        cer = sum(edit_distance(truth, pred) for truth, pred in zip(val_texts, predictions)) / chars
        print(label, "val CER", round(cer, 4), flush=True)
        for truth, pred in list(zip(val_texts, predictions))[:5]:
            print("true:", truth)
            print("pred:", pred)
        return cer

    best_cer = evaluate(model, "baseline")
    step = 0
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for videos, targets, lengths in train_loader:
            videos = videos.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(videos)
                loss = criterion(
                    logits.float().log_softmax(2).transpose(0, 1),
                    targets,
                    torch.full((videos.shape[0],), logits.shape[1], dtype=torch.long, device=device),
                    lengths,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            with torch.no_grad():
                decay = 0.999
                for ema_param, param in zip(ema.parameters(), model.parameters()):
                    ema_param.mul_(decay).add_(param.detach(), alpha=1 - decay)
                for ema_buffer, buffer in zip(ema.buffers(), model.buffers()):
                    ema_buffer.copy_(buffer)
            total_loss += float(loss.detach())
        print("epoch", epoch, "loss", round(total_loss / len(train_loader), 4), "lr", optimizer.param_groups[0]["lr"], flush=True)
        for label, network in (("raw", model), ("ema", ema)):
            cer = evaluate(network, f"epoch {epoch} {label}")
            if cer < best_cer:
                best_cer = cer
                torch.save(
                    {"model": network.state_dict(), "epoch": epoch, "cer": cer, "version": 4, "val_speaker": VAL_SPEAKER},
                    work_dir / "checkpoints" / "lipnet-grid-v4-best.pt",
                )
                print("new best", round(best_cer, 4), label, flush=True)
        torch.save(
            {"model": model.state_dict(), "ema": ema.state_dict(), "epoch": epoch, "version": 4},
            work_dir / "checkpoints" / "lipnet-grid-v4-last.pt",
        )
    print("best val CER", round(best_cer, 4), "speaker", VAL_SPEAKER)


if __name__ == "__main__":
    main()
