import numpy as np

from .vocab import BLANK_INDEX, decode_indices


def greedy_decode(logits):
    array = np.asarray(logits)
    if array.ndim != 2:
        raise ValueError("logits must have shape [time, vocab]")
    best = np.argmax(array, axis=1)
    collapsed = []
    previous = None
    for index in best:
        index = int(index)
        if index != previous and index != BLANK_INDEX:
            collapsed.append(index)
        previous = index
    return " ".join(decode_indices(collapsed).split())
