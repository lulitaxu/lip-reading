import argparse
import copy
import glob
import json
import math
import os
import random
import hashlib
import re
import shutil
import subprocess
import time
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
VERSION = 5
SEED = 7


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


def select_val_items(samples, count=200, seed=SEED):
    items = sorted(
        (item for item in samples if item[0] == VAL_SPEAKER),
        key=lambda item: Path(item[1]).stem,
    )
    random.Random(seed).shuffle(items)
    return items[:count]


def constant_baseline_cer(texts, guess="bin blue at a zero now"):
    return sum(edit_distance(text, guess) for text in texts) / max(1, sum(len(text) for text in texts))


def baseline_cers(texts):
    from lipreading.baseline import baseline_report

    return baseline_report(texts)


def load_crops(video_path, return_misses=False, tolerant=False, return_stats=False):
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
    raw_crops, misses, stats = mouth_crop_sequence(frames, tolerant=tolerant, return_stats=True)
    crops = [resize_gray(to_gray(crop)) for crop in raw_crops]
    while len(crops) < 75:
        crops.append(crops[-1])
    stacked = np.stack(crops).astype(np.uint8)
    if return_stats:
        return stacked, misses, stats
    return (stacked, misses) if return_misses else stacked


def cache_fingerprint(items):
    from lipreading.preprocess import CROP_VERSION

    payload = {
        "crop_version": CROP_VERSION,
        "shape": [len(items), 75, 50, 100],
        "items": [[item[0], Path(item[1]).stem, item[2]] for item in items],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), payload


def _cache_worker(item):
    try:
        return load_crops(item[1], tolerant=True, return_stats=True)
    except Exception as error:
        stats = {
            "misses": 75,
            "frames": 75,
            "miss_fraction": 1.0,
            "fallback": "failed",
            "strict_pass": False,
            "error": f"{type(error).__name__}: {error}",
        }
        return np.zeros((75, 50, 100), dtype=np.uint8), 75, stats


def _write_cache_meta(meta_path, meta):
    partial = meta_path.with_suffix(".json.partial")
    partial.write_text(json.dumps(meta))
    partial.replace(meta_path)


def cache_split(items, cache_path, workers=1):
    cache_path = Path(cache_path)
    meta_path = cache_path.with_suffix(".json")
    fingerprint, payload = cache_fingerprint(items)
    shape = (len(items), 75, 50, 100)
    expected_bytes = int(np.prod(shape))
    meta = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("fingerprint") != fingerprint:
            raise SystemExit(
                f"stale crop cache {cache_path}: fingerprint mismatch (crop version, "
                "speakers, clips or texts changed). Delete or rename the .dat and .json "
                "instead of training on stale crops."
            )
        if meta.get("complete") and cache_path.exists() and cache_path.stat().st_size == expected_bytes:
            print("crop cache hit", cache_path, len(items), "clips, face-miss frames", meta.get("total_misses"),
                  "quality", meta.get("quality"), flush=True)
            return np.memmap(cache_path, dtype=np.uint8, mode="r", shape=shape), [item[2] for item in items]
    done = int(meta.get("done", 0)) if meta else 0
    total_misses = int(meta.get("total_misses", 0)) if meta else 0
    quality = dict(meta.get("quality") or {}) if meta else {}
    if done and (not cache_path.exists() or cache_path.stat().st_size != expected_bytes):
        print("partial crop cache file missing or wrong size, restarting cache", cache_path, flush=True)
        done, total_misses, quality = 0, 0, {}
    quality.setdefault("strict_pass_clips", done)
    quality.setdefault("high_miss_clips", 0)
    quality.setdefault("center_fallback_clips", 0)
    quality.setdefault("failed_clips", 0)
    quality.setdefault("bad_clips", [])
    quality.setdefault("stats_from_index", done if meta and not meta.get("quality") else 0)
    if done >= len(items):
        done = len(items)
    meta = {
        **payload,
        "fingerprint": fingerprint,
        "texts": [item[2] for item in items],
        "speakers": [item[0] for item in items],
        "done": done,
        "complete": done == len(items),
        "total_misses": total_misses,
        "quality": quality,
        "backend": os.environ.get("LIP_MEDIAPIPE_BACKEND", "auto"),
    }
    if done == len(items) and cache_path.exists():
        _write_cache_meta(meta_path, meta)
        return np.memmap(cache_path, dtype=np.uint8, mode="r", shape=shape), meta["texts"]
    if workers > 1:
        try:
            import mediapipe as mp

            if not hasattr(mp, "solutions"):
                from lipreading.preprocess import ensure_face_landmarker_model

                ensure_face_landmarker_model()
        except ImportError:
            pass
    mode = "r+" if done else "w+"
    crops = np.memmap(cache_path, dtype=np.uint8, mode=mode, shape=shape)
    if done:
        print("resuming crop cache", cache_path, "at", done, "/", len(items), flush=True)
    started = time.time()
    start_done = done
    remaining = items[done:]
    new_bad = 0

    def record(result):
        nonlocal done, total_misses, new_bad
        stacked, misses = result[:2]
        stats = result[2] if len(result) > 2 else {
            "misses": misses, "frames": 75, "miss_fraction": misses / 75,
            "fallback": "previous_reuse" if misses else "none",
            "strict_pass": misses <= 0.25 * 75,
        }
        item = items[done]
        crops[done] = stacked
        done += 1
        total_misses += misses
        fallback = stats.get("fallback", "none")
        if stats.get("strict_pass"):
            quality["strict_pass_clips"] += 1
        else:
            new_bad += 1
            if fallback == "high_miss_previous_reuse":
                quality["high_miss_clips"] += 1
            elif fallback == "center":
                quality["center_fallback_clips"] += 1
            elif fallback == "failed":
                quality["failed_clips"] += 1
            entry = {
                "index": done - 1, "speaker": item[0], "clip": Path(item[1]).stem,
                "misses": stats.get("misses", misses), "frames": stats.get("frames", 75),
                "fallback": fallback,
            }
            if stats.get("error"):
                entry["error"] = stats["error"]
            if len(quality["bad_clips"]) < 1000:
                quality["bad_clips"].append(entry)
            print("bad clip kept with fallback", entry, flush=True)
            crops.flush()
            meta.update(done=done, total_misses=total_misses, quality=quality, complete=False)
            _write_cache_meta(meta_path, meta)
        if done % 100 == 0:
            crops.flush()
            meta.update(done=done, total_misses=total_misses, quality=quality, complete=False)
            _write_cache_meta(meta_path, meta)
        if done % 500 == 0 or done == len(items):
            rate = (done - start_done) / max(1.0, time.time() - started)
            print("cached", done, "/", len(items), f"{rate:.1f} clips/s",
                  "strict", quality["strict_pass_clips"], "bad", new_bad, flush=True)
        processed = done - start_done
        if processed == 100 and new_bad > 50:
            raise RuntimeError(
                f"crop quality circuit breaker: {new_bad}/100 new clips failed strict crop; "
                "landmarker or data is systemically broken, progress saved"
            )

    try:
        if workers > 1:
            import multiprocessing

            with multiprocessing.Pool(workers) as pool:
                for result in pool.imap(_cache_worker, remaining, chunksize=8):
                    record(result)
        else:
            for item in remaining:
                record(_cache_worker(item))
    except BaseException:
        crops.flush()
        meta.update(done=done, total_misses=total_misses, quality=quality, complete=False)
        _write_cache_meta(meta_path, meta)
        print("crop cache progress saved at", done, "/", len(items), "rerun to resume", flush=True)
        raise
    crops.flush()
    meta.update(done=done, total_misses=total_misses, quality=quality, complete=True)
    _write_cache_meta(meta_path, meta)
    print("face-miss frames", total_misses, "of", len(items) * 75, "quality", quality, flush=True)
    del crops
    return np.memmap(cache_path, dtype=np.uint8, mode="r", shape=shape), meta["texts"]


def resolve_cache_path(work_path, input_dir, items=None):
    work_path = Path(work_path)
    if work_path.exists() or not input_dir:
        return work_path
    candidates = sorted(Path(input_dir).glob(f"**/{work_path.name}")) if Path(input_dir).exists() else []
    fingerprint = cache_fingerprint(items)[0] if items else None
    usable = []
    for candidate in candidates:
        meta_path = candidate.with_suffix(".json")
        if not meta_path.exists():
            continue
        try:
            candidate_meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            continue
        if fingerprint and candidate_meta.get("fingerprint") != fingerprint:
            print("ignoring stale crop cache from input", candidate, flush=True)
            continue
        usable.append((bool(candidate_meta.get("complete")), int(candidate_meta.get("done", 0)), candidate, meta_path))
    if not usable:
        return work_path
    complete, done, candidate, meta_path = max(usable, key=lambda entry: (entry[0], entry[1]))
    if complete:
        print("using complete crop cache from input", candidate, flush=True)
        return candidate
    print("copying partial crop cache from input to resume at", done, candidate, flush=True)
    work_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidate, work_path)
    shutil.copy2(meta_path, work_path.with_suffix(".json"))
    return work_path


def restore_checkpoint_from_input(work_dir, input_dir):
    destination = Path(work_dir) / "checkpoints" / f"lipnet-grid-v{VERSION}-last.pt"
    if destination.exists() or not input_dir or not Path(input_dir).exists():
        return destination
    candidates = sorted(Path(input_dir).glob(f"**/{destination.name}"))
    if candidates:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidates[0], destination)
        print("restored resume checkpoint from input", candidates[0], flush=True)
    return destination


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
    parser.add_argument("--resume", default="auto",
                        help="auto resumes this run's own v5 last checkpoint if present; "
                             "'none' forces fresh; or a path to a v5 last checkpoint. "
                             "There is no warm start from v1-v3.")
    parser.add_argument("--cache-workers", type=int, default=4)
    parser.add_argument("--input-dir", default="/kaggle/input",
                        help="previous Kaggle notebook output attached as input, for cache/checkpoint resume")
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
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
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
    train_items = sorted(
        (item for item in samples if item[0] in TRAIN_SPEAKERS),
        key=lambda item: (item[0], Path(item[1]).stem),
    )
    val_items = select_val_items(samples, 200, seed=SEED)
    print("train", len(train_items), "speakers", sorted({item[0] for item in train_items}))
    print("val", len(val_items), "held-out speaker", VAL_SPEAKER, "seeded random, not first-sorted")
    print("val command counts", {word: sum(1 for item in val_items if item[2].split()[0] == word) for word in ("bin", "lay", "place", "set")})
    baselines = baseline_cers([item[2] for item in val_items])
    for name, (guess, score) in baselines.items():
        print("no-video baseline", name, round(score, 4), repr(guess))
    if len(train_items) != 19000 or len(val_items) != 200:
        raise SystemExit("early guard: expected 19000 train clips and 200 val clips")
    train_crops, train_texts = cache_split(
        train_items,
        resolve_cache_path(work_dir / f"train-crops-v{VERSION}.dat", args.input_dir, train_items),
        workers=max(1, args.cache_workers),
    )
    val_crops, val_texts = cache_split(
        val_items,
        resolve_cache_path(work_dir / f"val-crops-v{VERSION}.dat", args.input_dir, val_items),
        workers=max(1, args.cache_workers),
    )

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
        persistent_workers=True,
    )
    model = build_model().to(device)
    print("fresh model built; no warm start from v1-v3", flush=True)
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

    def evaluate(network, label, crops=None, texts=None):
        crops = val_crops if crops is None else crops
        texts = val_texts if texts is None else texts
        loader = DataLoader(GridDataset(crops, texts, False), batch_size=16, shuffle=False, collate_fn=collate)
        predictions = []
        network.eval()
        with torch.no_grad():
            for videos, _, _ in loader:
                with torch.amp.autocast("cuda"):
                    logits = network(videos.to(device, non_blocking=True)).float().cpu().numpy()
                predictions.extend(greedy_decode(item) for item in logits)
        chars = sum(len(text) for text in texts)
        cer = sum(edit_distance(truth, pred) for truth, pred in zip(texts, predictions)) / chars
        words = sum(len(text.split()) for text in texts)
        wer = sum(edit_distance(truth.split(), pred.split()) for truth, pred in zip(texts, predictions)) / words
        print(label, "CER", round(cer, 4), "WER", round(wer, 4), flush=True)
        for truth, pred in list(zip(texts, predictions))[:5]:
            print("true:", truth)
            print("pred:", pred)
        return cer, wer

    run_config = {
        "version": VERSION,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "warmup_epochs": args.warmup_epochs,
        "seed": SEED,
        "train_speakers": TRAIN_SPEAKERS,
        "val_speaker": VAL_SPEAKER,
        "val_clips": len(val_items),
        "fresh_start": True,
    }
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, timeout=10
        ).strip()
    except Exception:
        commit = "unknown"
    last_path = restore_checkpoint_from_input(work_dir, args.input_dir)
    best_path = work_dir / "checkpoints" / f"lipnet-grid-v{VERSION}-best.pt"
    resume_path = None
    if args.resume == "auto":
        resume_path = last_path if last_path.exists() else None
    elif args.resume.lower() not in ("", "none"):
        resume_path = Path(args.resume)
    start_epoch = 0
    step = 0
    best_cer = None
    if resume_path is not None:
        if not Path(resume_path).exists():
            raise SystemExit(f"resume checkpoint not found: {resume_path}")
        saved = torch.load(resume_path, map_location=device, weights_only=False)
        if saved.get("version") != VERSION or saved.get("config") != run_config:
            raise SystemExit(
                "resume checkpoint config mismatch; refusing to resume a different run. "
                f"saved={saved.get('config')} current={run_config}"
            )
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch = int(saved["epoch"]) + 1
        step = int(saved.get("step", 0))
        best_cer = float(saved["best_cer"])
        if saved.get("rng"):
            random.setstate(saved["rng"]["random"])
            np.random.set_state(saved["rng"]["numpy"])
            torch.set_rng_state(saved["rng"]["torch"].cpu())
            if torch.cuda.is_available() and saved["rng"].get("cuda") is not None:
                torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
        print("resumed own v5 run at epoch", start_epoch, "best val CER", round(best_cer, 4), flush=True)
        if start_epoch >= args.epochs:
            print("run already complete; best val CER", round(best_cer, 4), "speaker", VAL_SPEAKER)
            return
    else:
        best_cer, baseline_wer = evaluate(model, "untrained baseline")
        print("checkpoint will only be saved below untrained CER", round(best_cer, 4), flush=True)
    for epoch in range(start_epoch, args.epochs):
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
        epoch_loss = total_loss / len(train_loader)
        print("epoch", epoch, "loss", round(epoch_loss, 4), "lr", optimizer.param_groups[0]["lr"], flush=True)
        train_indices = random.Random(SEED).sample(range(len(train_texts)), 200)
        train_cer, train_wer = evaluate(
            model,
            f"epoch {epoch} train-subset",
            crops=np.array(train_crops[train_indices]),
            texts=[train_texts[index] for index in train_indices],
        )
        results = {"train_subset": {"cer": train_cer, "wer": train_wer, "clips": 200}}
        for label, network in (("raw", model), ("ema", ema)):
            cer, wer = evaluate(network, f"epoch {epoch} {label}")
            results[label] = {"cer": cer, "wer": wer}
            if cer < best_cer:
                best_cer = cer
                torch.save(
                    {
                        "model": network.state_dict(),
                        "epoch": epoch,
                        "cer": cer,
                        "wer": wer,
                        "weights": label,
                        "version": VERSION,
                        "val_speaker": VAL_SPEAKER,
                        "val_clips": len(val_items),
                        "seed": SEED,
                        "baselines": {name: score for name, (_, score) in baselines.items()},
                        "commit": commit,
                        "config": run_config,
                    },
                    best_path,
                )
                print("new best", round(best_cer, 4), label, "saved", best_path, flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "step": step,
                "best_cer": best_cer,
                "version": VERSION,
                "config": run_config,
                "rng": {
                    "random": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
            },
            last_path,
        )
        record = {
            "commit": commit,
            "epoch": epoch,
            "loss": epoch_loss,
            "results": results,
            "best_cer": best_cer,
            "baselines": {name: score for name, (_, score) in baselines.items()},
            "config": run_config,
        }
        with open(work_dir / "runs.jsonl", "a") as handle:
            handle.write(json.dumps(record) + "\n")
        print("saved resumable checkpoint", last_path, flush=True)
    print("best val CER", round(best_cer, 4), "speaker", VAL_SPEAKER, "baselines",
          {name: round(score, 4) for name, (_, score) in baselines.items()})


if __name__ == "__main__":
    main()
