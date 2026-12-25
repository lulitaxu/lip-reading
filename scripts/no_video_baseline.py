import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lipreading.grammar import edit_distance

COMMANDS = ["bin", "lay", "place", "set"]
COLORS = ["blue", "green", "red", "white"]
PREPS = ["at", "by", "in", "with"]
LETTERS = [c for c in "abcdefghijklmnopqrstuvwxyz" if c != "w"]
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
ADVERBS = ["again", "now", "please", "soon"]


def simulate(count, bin_only=False, seed=0):
    rng = random.Random(seed)
    return [
        " ".join([
            "bin" if bin_only else rng.choice(COMMANDS),
            rng.choice(COLORS), rng.choice(PREPS), rng.choice(LETTERS),
            rng.choice(DIGITS), rng.choice(ADVERBS),
        ])
        for _ in range(count)
    ]


def constant_cer(texts, guess="bin blue at a zero now"):
    return sum(edit_distance(text, guess) for text in texts) / sum(len(text) for text in texts)


if __name__ == "__main__":
    for label, texts in (("uniform GRID", simulate(3000)), ("all-bin val bias", simulate(3000, bin_only=True))):
        print(label, "constant-guess CER", round(constant_cer(texts), 4))
    print("A model that cannot beat this is not measurably reading lips.")
