import re

COMMANDS = ("bin", "lay", "place", "set")
COLORS = ("blue", "green", "red", "white")
PREPOSITIONS = ("at", "by", "in", "with")
LETTERS = tuple(chr(code) for code in range(ord("a"), ord("z") + 1) if chr(code) != "w")
DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
DIGIT_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
ADVERBS = ("again", "now", "please", "soon")
SLOTS = (COMMANDS, COLORS, PREPOSITIONS, LETTERS, DIGITS, ADVERBS)


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, 1):
        current = [i]
        for j, right_char in enumerate(right, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def snap_word(word, options):
    cleaned = re.sub(r"[^a-z0-9]", "", word.lower())
    if options == DIGITS and cleaned.isdigit():
        return DIGITS[int(cleaned)]
    cleaned = {value: key for key, value in DIGIT_WORDS.items()}.get(cleaned, cleaned)
    return min(options, key=lambda option: (edit_distance(cleaned, option), option))


def snap_sentence(text):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < len(SLOTS):
        tokens.extend([""] * (len(SLOTS) - len(tokens)))
    if len(tokens) > len(SLOTS):
        tokens = tokens[:3] + ["".join(tokens[3:-2])] + tokens[-2:]
    return " ".join(snap_word(token, options) for token, options in zip(tokens, SLOTS))
