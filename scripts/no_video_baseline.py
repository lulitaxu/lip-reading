import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lipreading.baseline import COMMANDS, COLORS, DIGITS, LETTERS, PREPS, ADVERBS, baseline_report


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


if __name__ == "__main__":
    for label, texts in (("uniform GRID", simulate(3000)), ("all-bin val bias", simulate(3000, bin_only=True))):
        print(label)
        for name, (guess, score) in baseline_report(texts).items():
            print(" ", name, round(score, 4), repr(guess))
    print("Optimized constants are searched on the same texts, so they are a blind upper bound, not a held-out baseline.")
    print("A model that cannot beat the optimized constant is not measurably reading lips.")
