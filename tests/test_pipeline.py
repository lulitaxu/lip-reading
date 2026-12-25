import numpy as np

from lipreading.ctc import greedy_decode
from lipreading.preprocess import crop_box, normalize_frames
from lipreading.vocab import CHAR_TO_INDEX, VOCAB_SIZE, encode


def test_encode():
    assert encode("Bin Blue!") == [CHAR_TO_INDEX[char] for char in "bin blue"]


def test_greedy_decode_collapses_repeats_and_blanks():
    sequence = []
    for char in "set red":
        sequence.extend([CHAR_TO_INDEX[char], CHAR_TO_INDEX[char], 0])
    logits = np.full((len(sequence), VOCAB_SIZE), -10.0)
    for time, index in enumerate(sequence):
        logits[time, index] = 10.0
    assert greedy_decode(logits) == "set red"


def test_normalize_shape():
    frames = [np.zeros((60, 120, 3), dtype=np.uint8) for _ in range(10)]
    assert normalize_frames(frames).shape == (1, 1, 75, 50, 100)


def test_crop_box_stays_inside():
    x1, y1, x2, y2 = crop_box((100, 200, 3), 0, 0)
    assert 0 <= x1 < x2 <= 200
    assert 0 <= y1 < y2 <= 100


def test_face_mesh_missing_raises(monkeypatch):
    import lipreading.preprocess as preprocess
    monkeypatch.delenv("LIP_ALLOW_FIXED_CROP", raising=False)
    monkeypatch.setattr(preprocess, "_DETECTOR_TRIED", False)
    monkeypatch.setattr(preprocess, "_DETECTOR", None)
    monkeypatch.setattr(preprocess, "_make_detector", lambda: (_ for _ in ()).throw(RuntimeError("no mediapipe")))
    try:
        preprocess.mouth_center(np.zeros((100, 200, 3), dtype=np.uint8))
    except RuntimeError as error:
        assert "fixed crop" in str(error)
    else:
        raise AssertionError("missing FaceMesh must raise, not silently fall back")
    preprocess._DETECTOR_TRIED = False
    preprocess._DETECTOR = None
