import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lipreading.grammar import DIGIT_WORDS, edit_distance, snap_sentence

SAMPLE_PAIRS = [
    ("bin red at l zero soon", "lay gre in n fife snon"),
    ("set blue at a three now", "set blu in a fie snon"),
    ("bin white in d one again", "bin gren in d one agan"),
    ("place green by r four soon", "plas gren iy a fie snon"),
    ("bin red at q zero again", "lay gre in n fife agan"),
]


DIGIT_TO_WORD = {value: key for key, value in DIGIT_WORDS.items()}


def normalize(text):
    return " ".join(DIGIT_TO_WORD.get(word, word) for word in text.lower().split())


def score(pairs, transform):
    cer = sum(
        edit_distance(normalize(truth), normalize(transform(prediction)))
        for truth, prediction in pairs
    ) / sum(len(normalize(truth)) for truth, _ in pairs)
    wer = sum(
        edit_distance(normalize(truth).split(), normalize(transform(prediction)).split())
        for truth, prediction in pairs
    ) / sum(len(normalize(truth).split()) for truth, _ in pairs)
    return cer, wer


def main():
    parser = argparse.ArgumentParser(description="Score raw vs grammar-snapped predictions")
    parser.add_argument("--pairs", help="JSON list of [truth, prediction] pairs")
    args = parser.parse_args()
    if args.pairs:
        with open(args.pairs, encoding="utf-8") as handle:
            pairs = [tuple(pair) for pair in json.load(handle)]
        source = args.pairs
    else:
        pairs = SAMPLE_PAIRS
        source = "5 saved v2 validation examples, not the full 200-clip validation set"
    print(f"source: {source}")
    print(f"pairs: {len(pairs)}")
    for label, transform in (("raw", lambda text: text), ("grammar-snap", snap_sentence)):
        cer, wer = score(pairs, transform)
        print(f"{label}: CER {cer:.4f} WER {wer:.4f}")
    for truth, prediction in pairs:
        print(f"true: {truth}")
        print(f"raw:  {prediction}")
        print(f"snap: {snap_sentence(prediction)}")


if __name__ == "__main__":
    main()
