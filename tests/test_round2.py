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


def test_tolerant_high_miss_reuses_previous_and_reports_stats(monkeypatch):
    centers = iter([(100, 70, 40)] * 47 + [None] * 28)
    monkeypatch.setattr(preprocess, "mouth_geometry_or_none", lambda item: next(centers))
    monkeypatch.delenv("LIP_ALLOW_FIXED_CROP", raising=False)
    crops, misses, stats = preprocess.mouth_crop_sequence(
        [frame(i) for i in range(75)], tolerant=True, return_stats=True
    )
    assert misses == 28 and len(crops) == 75
    assert stats["fallback"] == "high_miss_previous_reuse"
    assert stats["strict_pass"] is False
    assert crops[-1] is crops[46]


def test_tolerant_no_face_uses_counted_center_crop(monkeypatch):
    monkeypatch.setattr(preprocess, "mouth_geometry_or_none", lambda item: None)
    monkeypatch.delenv("LIP_ALLOW_FIXED_CROP", raising=False)
    crops, misses, stats = preprocess.mouth_crop_sequence(
        [frame(i) for i in range(75)], tolerant=True, return_stats=True
    )
    assert misses == 75 and len(crops) == 75
    assert stats["fallback"] == "center" and stats["strict_pass"] is False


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


def test_geometry_from_landmarks_tasks_shape():
    class Point:
        def __init__(self, x, y):
            self.x, self.y = x, y

    landmarks = [Point(0.5, 0.5)] * 468
    landmarks[61] = Point(0.4, 0.7)
    landmarks[291] = Point(0.6, 0.7)
    landmarks[13] = Point(0.5, 0.68)
    landmarks[14] = Point(0.5, 0.72)
    center_x, center_y, mouth_width = preprocess.geometry_from_landmarks(landmarks, 720, 576)
    assert center_x == 360 and abs(center_y - 0.7 * 576) < 1e-6
    assert abs(mouth_width - 0.2 * 720) < 1e-6


def test_tasks_backend_geometry(monkeypatch):
    class Point:
        def __init__(self, x, y):
            self.x, self.y = x, y

    landmarks = [Point(0.5, 0.5)] * 468
    landmarks[61] = Point(0.4, 0.7)
    landmarks[291] = Point(0.6, 0.7)
    landmarks[13] = Point(0.5, 0.68)
    landmarks[14] = Point(0.5, 0.72)

    class Result:
        face_landmarks = [landmarks]

    class Detector:
        def detect(self, image):
            assert image.data.shape == (100, 200, 3)
            return Result()

    class FakeImage:
        def __init__(self, image_format, data):
            self.data = data

    class FakeMp:
        Image = FakeImage

        class ImageFormat:
            SRGB = "srgb"

    monkeypatch.setattr(preprocess, "_detector", lambda: ("tasks", Detector(), FakeMp))
    geometry = preprocess.mouth_geometry_or_none(frame(0))
    assert geometry[0] == 100 and abs(geometry[2] - 40) < 1e-6
