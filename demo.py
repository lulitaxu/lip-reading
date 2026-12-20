import argparse

from infer import predict, read_video, read_webcam, synthetic
from lipreading.grammar import snap_sentence


def main():
    parser = argparse.ArgumentParser(description="Lip-reading demo")
    parser.add_argument("--video")
    parser.add_argument("--webcam", action="store_true")
    parser.add_argument(
        "--checkpoint", default="checkpoints/lipnet-grid-epoch19.pt"
    )
    parser.add_argument("--text", help="snap a raw prediction without a checkpoint")
    args = parser.parse_args()
    if args.text:
        print(f"raw:  {args.text}")
        print(f"snap: {snap_sentence(args.text)}")
        return
    if args.webcam:
        frames = read_webcam()
    elif args.video:
        frames = read_video(args.video)
    else:
        synthetic()
        print("snap demo: bin gren in d one agan ->", snap_sentence("bin gren in d one agan"))
        print("video demo: python demo.py --video clip.mp4")
        return
    raw = predict(frames, args.checkpoint)
    print(f"raw:  {raw}")
    print(f"snap: {snap_sentence(raw)}")


if __name__ == "__main__":
    main()
