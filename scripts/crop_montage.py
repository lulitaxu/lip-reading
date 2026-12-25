import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    parser = argparse.ArgumentParser(description="Montage real GRID mouth crops and report centering/size stats.")
    parser.add_argument("--data-dir", default="/tmp/grid")
    parser.add_argument("--speakers", default="1,10")
    parser.add_argument("--clips-per-speaker", type=int, default=6)
    parser.add_argument("--out", default="crop-montage.png")
    args = parser.parse_args()

    import cv2

    from lipreading.preprocess import mouth_box, mouth_geometry_or_none, resize_gray, to_gray
    from train_grid_v4 import baseline_cers, collect_samples, select_val_items

    samples = collect_samples(Path(args.data_dir))
    counts = Counter(item[0] for item in samples)
    print("sample counts", dict(sorted(counts.items())), flush=True)
    val_items = select_val_items(samples)
    if val_items:
        commands = Counter(item[2].split()[0] for item in val_items)
        print("val speaker 10 seeded random n", len(val_items), "commands", dict(sorted(commands.items())), flush=True)
        print("val baselines", baseline_cers([item[2] for item in val_items]), flush=True)

    rows = []
    stats = []
    for speaker in [int(item) for item in args.speakers.split(",")]:
        items = [item for item in samples if item[0] == speaker]
        if not items:
            raise SystemExit(f"no clips for speaker {speaker} under {args.data_dir}")
        random.Random(7 + speaker).shuffle(items)
        for _, video_path, text in items[: args.clips_per_speaker]:
            capture = cv2.VideoCapture(video_path)
            frames = []
            while len(frames) < 75:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
            capture.release()
            cells = []
            for index in (10, 30, 50):
                frame = frames[min(index, len(frames) - 1)]
                geometry = mouth_geometry_or_none(frame)
                if geometry is None:
                    raise SystemExit(f"FaceMesh missed speaker {speaker} {Path(video_path).name} frame {index}")
                x1, y1, x2, y2 = mouth_box(frame.shape, *geometry)
                crop = resize_gray(to_gray(frame[y1:y2, x1:x2]))
                cells.append(cv2.resize(crop, (200, 100), interpolation=cv2.INTER_NEAREST))
                stats.append({
                    "speaker": speaker,
                    "clip": Path(video_path).name,
                    "text": text,
                    "frame": index,
                    "frame_shape": list(frame.shape[:2]),
                    "center_x_frac": round(geometry[0] / frame.shape[1], 4),
                    "center_y_frac": round(geometry[1] / frame.shape[0], 4),
                    "mouth_width_px": round(geometry[2], 1),
                    "mouth_frac_of_box_w": round(geometry[2] / (x2 - x1), 4),
                    "box": [x1, y1, x2, y2],
                    "box_w_frac": round((x2 - x1) / frame.shape[1], 4),
                    "box_h_frac": round((y2 - y1) / frame.shape[0], 4),
                })
            label = np.full((100, 260), 255, dtype=np.uint8)
            cv2.putText(label, f"s{speaker} {Path(video_path).stem}", (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1)
            cv2.putText(label, text[:34], (8, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1)
            rows.append(np.hstack([label] + cells))

    montage = np.vstack(rows)
    cv2.imwrite(args.out, montage)
    Path(args.out).with_suffix(".json").write_text(json.dumps(stats, indent=2))
    centers_x = [item["center_x_frac"] for item in stats]
    centers_y = [item["center_y_frac"] for item in stats]
    print("montage", args.out, montage.shape, "cells", len(stats), flush=True)
    print("center_x_frac min/max", min(centers_x), max(centers_x), flush=True)
    print("center_y_frac min/max", min(centers_y), max(centers_y), flush=True)
    print("box fractions", sorted({(item["box_w_frac"], item["box_h_frac"]) for item in stats}), flush=True)


if __name__ == "__main__":
    main()
