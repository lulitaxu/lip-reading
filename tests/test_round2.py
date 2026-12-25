import numpy as np

import lipreading.preprocess as preprocess
from lipreading.baseline import baseline_report, cer


def frame(value):
    return np.full((100, 200, 3), value, dtype=np.uint8)


def test_missed_face_reuses_previous_and_counts(monkeypatch):
    centers = iter([(100, 70, 40), None, None] + [(100, 70, 40)] * 5)
    monkeypatch.setattr(preprocess, "mouth_geometry_or_none", lambda item: next(centers))
    monkeypatch.delenv("LIP_ALLOW_FIXED_CROP", raising=False)
    crops, misses = preprocess.mouth_crop_sequence([frame(i) for i in range(8)])
    assert misses == 2
    assert len(crops) == 8
    assert crops[1] is crops[0] and crops[2] is crops[0]


def test_many_missed_faces_fail_clip(monkeypatch):
    centers = iter([(100, 70, 40)] + [None] * 9)
    monkeypatch.setattr(preprocess, "mouth_geometry_or_none", lambda item: next(centers))
    monkeypatch.delenv("LIP_ALLOW_FIXED_CROP", raising=False)
    try:
        preprocess.mouth_crop_sequence([frame(i) for i in range(10)])
    except RuntimeError as error:
        assert "9/10" in str(error)
    else:
        raise AssertionError("clip with 90% missed faces must fail")


def test_leading_misses_backfill(monkeypatch):
    centers = iter([None] + [(100, 70, 40)] * 7)
    monkeypatch.setattr(preprocess, "mouth_geometry_or_none", lambda item: next(centers))
    monkeypatch.delenv("LIP_ALLOW_FIXED_CROP", raising=False)
    crops, misses = preprocess.mouth_crop_sequence([frame(i) for i in range(8)])
    assert misses == 1 and len(crops) == 8 and crops[0] is crops[1]


def test_optimized_constant_beats_fixed_real_sentence():
    texts = ["bin blue at a zero now", "bin green in b one soon", "bin red by c two again"] * 20
    report = baseline_report(texts)
    assert report["optimized_constant_on_same_texts"][1] <= report["fixed_real_sentence"][1]
    assert report["best_real_sentence_on_same_texts"][1] <= report["fixed_real_sentence"][1] + 1e-9
    assert cer(texts, report["optimized_constant_on_same_texts"][0]) == report["optimized_constant_on_same_texts"][1]


def test_mouth_box_scales_to_mouth_width():
    x1, y1, x2, y2 = preprocess.mouth_box((576, 720, 3), 360, 400, 100)
    assert (x2 - x1, y2 - y1) == (220, 110)
    assert (x1 + x2) / 2 == 360 and (y1 + y2) / 2 == 400
