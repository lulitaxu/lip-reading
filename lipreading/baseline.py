from collections import Counter

from .grammar import edit_distance

COMMANDS = ["bin", "lay", "place", "set"]
COLORS = ["blue", "green", "red", "white"]
PREPS = ["at", "by", "in", "with"]
LETTERS = [char for char in "abcdefghijklmnopqrstuvwxyz" if char != "w"]
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
ADVERBS = ["again", "now", "please", "soon"]
SLOTS = [COMMANDS, COLORS, PREPS, LETTERS, DIGITS, ADVERBS]
REAL_SENTENCE_GUESS = "bin blue at a zero now"


def cer(texts, guess):
    return sum(edit_distance(text, guess) for text in texts) / max(1, sum(len(text) for text in texts))


def best_real_sentence(texts):
    sample = texts[:: max(1, len(texts) // 500)][:500]
    words = REAL_SENTENCE_GUESS.split()
    for slot, options in enumerate(SLOTS):
        scored = []
        for option in options:
            candidate = words.copy()
            candidate[slot] = option
            scored.append((cer(sample, " ".join(candidate)), option))
        words[slot] = min(scored)[1]
    guess = " ".join(words)
    return guess, cer(texts, guess)


def modal_string(texts):
    lengths = sorted(len(text) for text in texts)
    length = lengths[len(lengths) // 2]
    chars = []
    for position in range(length):
        counts = Counter(text[position] for text in texts if len(text) > position)
        chars.append(counts.most_common(1)[0][0])
    guess = "".join(chars).strip()
    return guess, cer(texts, guess)


def optimized_constant(texts):
    candidates = [best_real_sentence(texts), modal_string(texts)]
    sample = texts[:: max(1, len(texts) // 80)][:80]
    guess = min(candidates, key=lambda item: item[1])[0]
    for _ in range(2):
        improved = False
        for position in range(len(guess)):
            chars = sorted({text[position] for text in sample if len(text) > position} | {" "})
            options = [guess[:position] + char + guess[position + 1 :] for char in chars]
            options.append(guess[:position] + guess[position + 1 :])
            best = min(options, key=lambda candidate: cer(sample, candidate))
            if cer(sample, best) < cer(sample, guess) - 1e-9:
                guess = best
                improved = True
        for position in range(len(guess) + 1):
            chars = sorted({text[position] for text in sample if len(text) > position} | {" "})
            options = [guess[:position] + char + guess[position:] for char in chars]
            best = min(options, key=lambda candidate: cer(sample, candidate))
            if cer(sample, best) < cer(sample, guess) - 1e-9:
                guess = best
                improved = True
        if not improved:
            break
    candidates.append((guess, cer(texts, guess)))
    return min(candidates, key=lambda item: item[1])


def baseline_report(texts):
    real_guess, real_cer = best_real_sentence(texts)
    optimized_guess, optimized_cer = optimized_constant(texts)
    return {
        "fixed_real_sentence": (REAL_SENTENCE_GUESS, cer(texts, REAL_SENTENCE_GUESS)),
        "best_real_sentence_on_same_texts": (real_guess, real_cer),
        "optimized_constant_on_same_texts": (optimized_guess, optimized_cer),
    }
