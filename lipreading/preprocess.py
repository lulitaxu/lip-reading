import os
import sys
from pathlib import Path

import numpy as np

CROP_VERSION = 2
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

MOUTH_WIDTH = 100
MOUTH_HEIGHT = 50
MAX_FRAMES = 75


MOUTH_BOX_SCALE = 2.2


def crop_box(frame_shape, center_x, center_y, width_ratio=0.42, height_ratio=0.22):
    height, width = frame_shape[:2]
    box_width = max(8, int(width * width_ratio))
    box_height = max(8, int(height * height_ratio))
    x1 = min(max(0, int(center_x - box_width / 2)), max(0, width - box_width))
    y1 = min(max(0, int(center_y - box_height / 2)), max(0, height - box_height))
    return x1, y1, x1 + box_width, y1 + box_height


def mouth_box(frame_shape, center_x, center_y, mouth_width):
    height, width = frame_shape[:2]
    box_width = int(round(MOUTH_BOX_SCALE * mouth_width))
    box_width = min(max(16, box_width), width)
    box_height = min(max(8, int(round(box_width * MOUTH_HEIGHT / MOUTH_WIDTH))), height)
    x1 = min(max(0, int(round(center_x - box_width / 2))), max(0, width - box_width))
    y1 = min(max(0, int(round(center_y - box_height / 2))), max(0, height - box_height))
    return x1, y1, x1 + box_width, y1 + box_height


def resize_gray(frame, width=MOUTH_WIDTH, height=MOUTH_HEIGHT):
    try:
        import cv2
    except ImportError:
        rows = np.linspace(0, frame.shape[0] - 1, height).astype(int)
        cols = np.linspace(0, frame.shape[1] - 1, width).astype(int)
        return frame[np.ix_(rows, cols)]
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def to_gray(frame):
    array = np.asarray(frame)
    if array.ndim == 2:
        return array
    return (0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2]).astype(np.uint8)


def normalize_frames(frames, max_frames=MAX_FRAMES):
    if len(frames) == 0:
        raise ValueError("no frames")
    selected = list(frames[:max_frames])
    while len(selected) < max_frames:
        selected.append(selected[-1])
    batch = np.stack([resize_gray(to_gray(frame)) for frame in selected]).astype(np.float32)
    batch = batch / 255.0
    mean = float(batch.mean())
    std = float(batch.std()) or 1.0
    batch = (batch - mean) / std
    return batch[None, None, :, :, :]


_DETECTOR = None
_DETECTOR_TRIED = False


def face_landmarker_model_path():
    configured = os.environ.get("LIP_FACE_LANDMARKER_MODEL")
    if configured:
        return Path(configured)
    return Path.home() / ".cache" / "lip-reading" / "face_landmarker.task"


def ensure_face_landmarker_model():
    path = face_landmarker_model_path()
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    if os.environ.get("LIP_FACE_LANDMARKER_MODEL"):
        raise RuntimeError(f"LIP_FACE_LANDMARKER_MODEL does not exist or is too small: {path}")
    import subprocess
    import urllib.request

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".task.partial")
    print("downloading MediaPipe FaceLandmarker model to", path, flush=True)
    for attempt in range(1, 6):
        result = subprocess.run(
            ["wget", "-c", "--tries=20", "--timeout=30", "-q", FACE_LANDMARKER_URL, "-O", str(partial)]
        )
        if result.returncode == 0 and partial.exists() and partial.stat().st_size > 1_000_000:
            break
        print("model download retry", attempt, "wget exit", result.returncode, flush=True)
    else:
        urllib.request.urlretrieve(FACE_LANDMARKER_URL, partial)
    if partial.stat().st_size <= 1_000_000:
        partial.unlink(missing_ok=True)
        raise RuntimeError("FaceLandmarker model download was unexpectedly small")
    partial.replace(path)
    return path


def _make_detector():
    backend = os.environ.get("LIP_MEDIAPIPE_BACKEND", "auto").lower()
    if backend not in ("auto", "solutions", "tasks"):
        raise RuntimeError(f"LIP_MEDIAPIPE_BACKEND must be auto, solutions or tasks, got {backend!r}")
    import mediapipe as mp

    if backend == "solutions" or (backend == "auto" and hasattr(mp, "solutions")):
        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                f"mediapipe {getattr(mp, '__version__', '?')} has no mp.solutions "
                f"on Python {sys.version.split()[0]}; use LIP_MEDIAPIPE_BACKEND=tasks"
            )
        mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)
        return "solutions", mesh, mp
    from mediapipe.tasks import python as tasks_python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=tasks_python.BaseOptions(model_asset_path=str(ensure_face_landmarker_model())),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )
    return "tasks", vision.FaceLandmarker.create_from_options(options), mp


def _detector():
    global _DETECTOR, _DETECTOR_TRIED
    if not _DETECTOR_TRIED:
        _DETECTOR_TRIED = True
        try:
            _DETECTOR = _make_detector()
        except Exception as error:
            if os.environ.get("LIP_ALLOW_FIXED_CROP") != "1":
                raise RuntimeError(
                    f"MediaPipe landmarker unavailable on Python {sys.version.split()[0]}, "
                    "refusing silent fixed crop. Install mediapipe>=0.10.30 for the Tasks API "
                    "(Python 3.13+ included) or mediapipe<0.10.30 for solutions on Python 3.12 "
                    "or lower. Set LIP_ALLOW_FIXED_CROP=1 only to opt in."
                ) from error
            _DETECTOR = (None, None, None)
    return _DETECTOR


def detector_backend():
    return _detector()[0]


def geometry_from_landmarks(landmarks, width, height):
    mouth = [landmarks[index] for index in (61, 291, 13, 14)]
    center_x = sum(point.x for point in mouth) / len(mouth) * width
    center_y = sum(point.y for point in mouth) / len(mouth) * height
    mouth_width = abs(landmarks[291].x - landmarks[61].x) * width
    return center_x, center_y, max(mouth_width, 8.0)


def mouth_geometry_or_none(frame):
    backend, detector, mp = _detector()
    height, width = frame.shape[:2]
    if backend is None:
        return width / 2, height * 0.72, width * 0.42 / MOUTH_BOX_SCALE
    rgb = np.ascontiguousarray(frame[:, :, ::-1], dtype=np.uint8)
    if backend == "solutions":
        result = detector.process(rgb)
        if not result.multi_face_landmarks:
            return None
        landmarks = result.multi_face_landmarks[0].landmark
    else:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(image)
        if not result.face_landmarks:
            return None
        landmarks = result.face_landmarks[0]
    return geometry_from_landmarks(landmarks, width, height)


def mouth_center_or_none(frame):
    geometry = mouth_geometry_or_none(frame)
    return None if geometry is None else geometry[:2]


def mouth_center(frame):
    center = mouth_center_or_none(frame)
    if center is None:
        if os.environ.get("LIP_ALLOW_FIXED_CROP") != "1":
            raise RuntimeError("landmarker found no face; refusing silent fixed crop")
        height, width = frame.shape[:2]
        return width / 2, height * 0.72
    return center


def mouth_crop(frame):
    geometry = mouth_geometry_or_none(frame)
    if geometry is None:
        if os.environ.get("LIP_ALLOW_FIXED_CROP") != "1":
            raise RuntimeError("landmarker found no face; refusing silent fixed crop")
        height, width = frame.shape[:2]
        geometry = width / 2, height * 0.72, width * 0.42 / MOUTH_BOX_SCALE
    x1, y1, x2, y2 = mouth_box(frame.shape, *geometry)
    return frame[y1:y2, x1:x2]


def _smooth(values, window=5):
    array = np.asarray(values, dtype=np.float64)
    if len(array) < 3:
        return array
    pad = window // 2
    padded = np.pad(array, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    return np.stack([np.convolve(padded[:, column], kernel, mode="valid") for column in range(array.shape[1])], axis=1)


def mouth_crop_sequence(frames, max_miss_fraction=0.25, tolerant=False, return_stats=False):
    frames = list(frames)
    if not frames:
        raise ValueError("no frames")
    geometries = [mouth_geometry_or_none(frame) for frame in frames]
    misses = sum(geometry is None for geometry in geometries)
    fixed_crop = os.environ.get("LIP_ALLOW_FIXED_CROP") == "1"
    if misses == len(frames) and not tolerant and not fixed_crop:
        raise RuntimeError(f"landmarker found no face in any of {len(frames)} frames")
    if misses > max_miss_fraction * len(frames) and not tolerant and not fixed_crop:
        raise RuntimeError(
            f"landmarker missed {misses}/{len(frames)} frames, over the "
            f"{max_miss_fraction:.0%} per-clip limit; inspect this clip instead of training on it"
        )
    good = [geometry for geometry in geometries if geometry is not None]
    fallback = "none"
    if misses and good:
        fallback = "high_miss_previous_reuse" if misses > max_miss_fraction * len(frames) else "previous_reuse"
    if not good:
        height, width = frames[0].shape[:2]
        good = [(width / 2, height * 0.72, width * 0.42 / MOUTH_BOX_SCALE)]
        geometries = good * len(frames)
        fallback = "center"
    median_width = float(np.median([geometry[2] for geometry in good]))
    filled = []
    last = good[0]
    for geometry in geometries:
        if geometry is None:
            filled.append(last)
        else:
            last = (geometry[0], geometry[1], median_width)
            filled.append(last)
    first_good = next(index for index, geometry in enumerate(geometries) if geometry is not None)
    for index in range(first_good):
        filled[index] = filled[first_good]
    smoothed = _smooth([(geometry[0], geometry[1]) for geometry in filled])
    crops = []
    last_crop = None
    for index, frame in enumerate(frames):
        if geometries[index] is None and index > first_good:
            crops.append(last_crop)
            continue
        x1, y1, x2, y2 = mouth_box(frame.shape, smoothed[index][0], smoothed[index][1], median_width)
        last_crop = frame[y1:y2, x1:x2]
        crops.append(last_crop)
    for index in range(first_good):
        crops[index] = crops[first_good]
    if not return_stats:
        return crops, misses
    stats = {
        "misses": misses,
        "frames": len(frames),
        "miss_fraction": misses / len(frames),
        "fallback": fallback,
        "strict_pass": misses <= max_miss_fraction * len(frames) and fallback != "center",
    }
    return crops, misses, stats
