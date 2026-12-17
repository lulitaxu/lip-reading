CHARACTERS = "abcdefghijklmnopqrstuvwxyz0123456789 "
BLANK_INDEX = 0
CHAR_TO_INDEX = {char: index + 1 for index, char in enumerate(CHARACTERS)}
INDEX_TO_CHAR = {index: char for char, index in CHAR_TO_INDEX.items()}
VOCAB_SIZE = len(CHARACTERS) + 1


def encode(text):
    cleaned = " ".join(text.lower().strip().split())
    return [CHAR_TO_INDEX[char] for char in cleaned if char in CHAR_TO_INDEX]


def decode_indices(indices):
    return "".join(INDEX_TO_CHAR.get(int(index), "") for index in indices)
