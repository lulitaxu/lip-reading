import argparse
import sys

import numpy as np

from lipreading.ctc import greedy_decode
from lipreading.grammar import snap_sentence
from lipreading.preprocess import mouth_crop_sequence, normalize_frames


def read_video(path, max_frames=75):
    import cv2

    capture = cv2.VideoCapture(path)
    frames = []
    while len(frames) < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise SystemExit("no frames could be read")
    crops, misses = mouth_crop_sequence(frames)
    if misses:
        print(f"face missed on {misses}/{len(frames)} frames, reused previous crop", file=sys.stderr)
    return crops


def read_webcam(seconds=3, fps=25):
    import cv2

    capture = cv2.VideoCapture(0)
    frames = []
    target = int(seconds * fps)
    print("Recording. Speak one GRID-style sentence.", file=sys.stderr)
    while len(frames) < target:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
        cv2.imshow("lip-reading", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    capture.release()
    cv2.destroyAllWindows()
    if not frames:
        raise SystemExit("webcam gave no frames")
    crops, misses = mouth_crop_sequence(frames)
    if misses:
        print(f"face missed on {misses}/{len(frames)} frames, reused previous crop", file=sys.stderr)
    return crops


def predict(frames, checkpoint):
    import torch

    from lipreading.model import build_model

    batch = normalize_frames(frames)
    model = build_model()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state))
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(batch))[0].numpy()
    return greedy_decode(logits)


def synthetic():
    from lipreading.vocab import CHAR_TO_INDEX, VOCAB_SIZE

    text = "bin blue at f 2 now"
    sequence = []
    for char in text:
        sequence.extend([CHAR_TO_INDEX[char], CHAR_TO_INDEX[char], 0])
    logits = np.full((len(sequence), VOCAB_SIZE), -10.0, dtype=np.float32)
    for time, index in enumerate(sequence):
        logits[time, index] = 10.0
    frames = [np.zeros((80, 160, 3), dtype=np.uint8) for _ in range(75)]
    batch = normalize_frames(frames)
    print(f"synthetic batch shape: {batch.shape}")
    print(f"synthetic decode: {greedy_decode(logits)}")


def main():
    parser = argparse.ArgumentParser(description="Read lips from silent video")
    parser.add_argument("--video")
    parser.add_argument("--webcam", action="store_true")
    parser.add_argument("--checkpoint", default="checkpoints/lipnet-grid.pt")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--grammar-snap", action="store_true")
    args = parser.parse_args()
    if args.synthetic:
        synthetic()
        return
    if args.webcam:
        frames = read_webcam()
    elif args.video:
        frames = read_video(args.video)
    else:
        parser.error("give --video, --webcam, or --synthetic")
    result = predict(frames, args.checkpoint)
    print(snap_sentence(result) if args.grammar_snap else result)


if __name__ == "__main__":
    main()
