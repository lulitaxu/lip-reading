import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def collect_speaker10(data_dir):
    video_dir = Path(data_dir) / "s10"
    align_dir = Path(data_dir) / "alignments" / "s13"
    items = []
    for video in sorted(video_dir.glob("*.mpg"), key=lambda path: path.stem):
        align = align_dir / f"{video.stem}.align"
        if not align.exists():
            continue
        words = []
        for line in align.read_text().splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[2] != "sil":
                words.append(parts[2])
        if words:
            items.append({"stem": video.stem, "video": str(video), "text": " ".join(words)})
    return items


def select_split(items, seed=7, val_count=200, test_count=200):
    shuffled = sorted(items, key=lambda item: item["stem"])
    random.Random(seed).shuffle(shuffled)
    val = shuffled[:val_count]
    test = shuffled[val_count : val_count + test_count]
    if {item["stem"] for item in val} & {item["stem"] for item in test}:
        raise ValueError("validation and unseen test clips overlap")
    return val, test


def crop_one(item):
    import cv2

    from lipreading.preprocess import detector_backend, mouth_crop_sequence, resize_gray, to_gray

    capture = cv2.VideoCapture(item["video"])
    frames = []
    while len(frames) < 75:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        return item["stem"], None, {"error": "no frames", "misses": 75, "frames": 0}
    try:
        crops, misses, stats = mouth_crop_sequence(frames, tolerant=False, return_stats=True)
    except Exception as error:
        return item["stem"], None, {"error": f"{type(error).__name__}: {error}", "frames": len(frames)}
    resized = [resize_gray(to_gray(crop)) for crop in crops]
    while len(resized) < 75:
        resized.append(resized[-1])
    return item["stem"], np.stack(resized).astype(np.uint8), {
        **stats,
        "frames": len(frames),
        "backend": detector_backend(),
    }


def score(truths, predictions):
    from lipreading.grammar import edit_distance

    cer = sum(edit_distance(truth, pred) for truth, pred in zip(truths, predictions)) / sum(
        len(truth) for truth in truths
    )
    wer = sum(
        edit_distance(truth.split(), pred.split()) for truth, pred in zip(truths, predictions)
    ) / sum(len(truth.split()) for truth in truths)
    exact = sum(truth == pred for truth, pred in zip(truths, predictions))
    return {"cer": cer, "wer": wer, "exact": exact, "exact_fraction": exact / len(truths)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", default="unseen-test.json")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--val-count", type=int, default=200)
    parser.add_argument("--test-count", type=int, default=200)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    started = time.time()

    import torch

    from lipreading.baseline import baseline_report
    from lipreading.ctc import greedy_decode
    from lipreading.grammar import edit_distance, snap_sentence
    from lipreading.model import build_model

    checkpoint = Path(args.checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "model" not in state:
        raise SystemExit("checkpoint must be a dict with a model state_dict")
    model = build_model()
    incompatible = model.load_state_dict(state["model"], strict=True)
    model.eval()
    items = collect_speaker10(args.data_dir)
    if len(items) != 1000:
        raise SystemExit(f"expected 1000 speaker-10 clips, found {len(items)}")
    val, test = select_split(items, args.seed, args.val_count, args.test_count)

    cropped = {}
    crop_stats = {}
    crop_started = time.time()
    with Pool(args.workers) as pool:
        for index, (stem, crops, stats) in enumerate(pool.imap(crop_one, test, chunksize=2), 1):
            cropped[stem] = crops
            crop_stats[stem] = stats
            if index % 25 == 0 or index == len(test):
                print(f"cropped {index}/{len(test)}", flush=True)
    ok_items = [item for item in test if cropped[item["stem"]] is not None]
    failed = [
        {"stem": item["stem"], "text": item["text"], **crop_stats[item["stem"]]}
        for item in test
        if cropped[item["stem"]] is None
    ]

    predictions = []
    inference_started = time.time()
    with torch.no_grad():
        for start in range(0, len(ok_items), 8):
            batch_items = ok_items[start : start + 8]
            batch = np.stack([cropped[item["stem"]] for item in batch_items]).astype(np.float32) / 255.0
            means = batch.mean(axis=(1, 2, 3), keepdims=True)
            stds = batch.std(axis=(1, 2, 3), keepdims=True)
            stds[stds == 0] = 1.0
            batch = (batch - means) / stds
            logits = model(torch.from_numpy(np.ascontiguousarray(batch[:, None]))).numpy()
            predictions.extend(greedy_decode(item) for item in logits)

    truths = [item["text"] for item in ok_items]
    snapped = [snap_sentence(prediction) for prediction in predictions]
    rows = []
    for item, prediction, snap in zip(ok_items, predictions, snapped):
        rows.append(
            {
                "stem": item["stem"],
                "truth": item["text"],
                "raw": prediction,
                "snap": snap,
                "raw_cer": edit_distance(item["text"], prediction) / len(item["text"]),
                "snap_cer": edit_distance(item["text"], snap) / len(item["text"]),
                "face_misses": crop_stats[item["stem"]].get("misses", 0),
            }
        )
    baselines = baseline_report(truths)
    result = {
        "checkpoint_file": checkpoint.name,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "weights_only": True,
        "metadata": {key: value for key, value in state.items() if key != "model"},
        "state_keys": len(state["model"]),
        "missing_keys": incompatible.missing_keys,
        "unexpected_keys": incompatible.unexpected_keys,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "crop_backend": crop_stats[ok_items[0]["stem"]].get("backend") if ok_items else None,
        "split": {
            "speaker": 10,
            "total_clips": len(items),
            "seed": args.seed,
            "method": "sorted by stem, seeded shuffle; validation first, unseen test next",
            "val_stems_sha256": hashlib.sha256(
                "\n".join(item["stem"] for item in val).encode()
            ).hexdigest(),
            "test_stems": [item["stem"] for item in test],
            "test_stems_sha256": hashlib.sha256(
                "\n".join(item["stem"] for item in test).encode()
            ).hexdigest(),
            "overlap": 0,
            "test_command_counts": dict(Counter(item["text"].split()[0] for item in test)),
        },
        "crops": {
            "attempted": len(test),
            "strict_ok": len(ok_items),
            "failed": failed,
            "total_face_miss_frames": sum(
                int(crop_stats[item["stem"]].get("misses", 0)) for item in ok_items
            ),
            "clips_with_misses": sum(
                1 for item in ok_items if crop_stats[item["stem"]].get("misses", 0)
            ),
            "seconds": time.time() - crop_started,
        },
        "unseen_test": {
            "clips_scored": len(ok_items),
            "raw_greedy": score(truths, predictions),
            "grammar_snap": score(truths, snapped),
            "baselines": {
                name: {"guess": guess, "cer": cer} for name, (guess, cer) in baselines.items()
            },
            "inference_seconds": time.time() - inference_started,
            "examples_first_10": rows[:10],
            "examples_best_5": sorted(rows, key=lambda row: (row["raw_cer"], row["stem"]))[:5],
            "examples_worst_5": sorted(rows, key=lambda row: (-row["raw_cer"], row["stem"]))[:5],
            "rows": rows,
        },
        "total_seconds": time.time() - started,
    }
    Path(args.output).write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result["unseen_test"]["raw_greedy"], indent=2))
    print(json.dumps(result["unseen_test"]["grammar_snap"], indent=2))
    print(json.dumps(result["unseen_test"]["baselines"], indent=2))


if __name__ == "__main__":
    main()
