import os
import sys

import numpy as np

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


_FACE_MESH = None
_FACE_MESH_TRIED = False


def _face_mesh():
    global _FACE_MESH, _FACE_MESH_TRIED
    if not _FACE_MESH_TRIED:
        _FACE_MESH_TRIED = True
        try:
            import mediapipe as mp

            if not hasattr(mp, "solutions"):
                raise RuntimeError(
                    f"mediapipe {getattr(mp, '__version__', '?')} has no mp.solutions "
                    f"on Python {sys.version.split()[0]}; pin mediapipe<0.10.30 on "
                    "Python 3.12 or lower, or move to the Tasks API on Python 3.13+"
                )
            _FACE_MESH = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1
            )
        except Exception as error:
            if os.environ.get("LIP_ALLOW_FIXED_CROP") != "1":
                raise RuntimeError(
                    f"FaceMesh unavailable on Python {sys.version.split()[0]}, refusing silent fixed crop. "
                    "mediapipe<0.10.30 needs Python 3.12 or lower; on Python 3.13+ "
                    "use the Tasks API instead. Set LIP_ALLOW_FIXED_CROP=1 only to opt in."
                ) from error
            _FACE_MESH = None
    return _FACE_MESH


def mouth_geometry_or_none(frame):
    face_mesh = _face_mesh()
    height, width = frame.shape[:2]
    if face_mesh is None:
        return width / 2, height * 0.72, width * 0.42 / MOUTH_BOX_SCALE
    result = face_mesh.process(np.ascontiguousarray(frame[:, :, ::-1]))
    if not result.multi_face_landmarks:
        return None
    landmarks = result.multi_face_landmarks[0].landmark
    mouth = [landmarks[index] for index in (61, 291, 13, 14)]
    center_x = sum(point.x for point in mouth) / len(mouth) * width
    center_y = sum(point.y for point in mouth) / len(mouth) * height
    mouth_width = abs(landmarks[291].x - landmarks[61].x) * width
    return center_x, center_y, max(mouth_width, 8.0)


def mouth_center_or_none(frame):
    geometry = mouth_geometry_or_none(frame)
    return None if geometry is None else geometry[:2]


def mouth_center(frame):
    center = mouth_center_or_none(frame)
    if center is None:
        if os.environ.get("LIP_ALLOW_FIXED_CROP") != "1":
            raise RuntimeError("FaceMesh found no face; refusing silent fixed crop")
        height, width = frame.shape[:2]
        return width / 2, height * 0.72
    return center


def mouth_crop(frame):
    geometry = mouth_geometry_or_none(frame)
    if geometry is None:
        if os.environ.get("LIP_ALLOW_FIXED_CROP") != "1":
            raise RuntimeError("FaceMesh found no face; refusing silent fixed crop")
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


def mouth_crop_sequence(frames, max_miss_fraction=0.25):
    frames = list(frames)
    if not frames:
        raise ValueError("no frames")
    geometries = [mouth_geometry_or_none(frame) for frame in frames]
    misses = sum(geometry is None for geometry in geometries)
    if misses == len(frames) and os.environ.get("LIP_ALLOW_FIXED_CROP") != "1":
        raise RuntimeError(f"FaceMesh found no face in any of {len(frames)} frames")
    if misses > max_miss_fraction * len(frames) and os.environ.get("LIP_ALLOW_FIXED_CROP") != "1":
        raise RuntimeError(
            f"FaceMesh missed {misses}/{len(frames)} frames, over the "
            f"{max_miss_fraction:.0%} per-clip limit; inspect this clip instead of training on it"
        )
    good = [geometry for geometry in geometries if geometry is not None]
    if not good:
        height, width = frames[0].shape[:2]
        good = [(width / 2, height * 0.72, width * 0.42 / MOUTH_BOX_SCALE)]
        geometries = good * len(frames)
        misses = 0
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
    return crops, misses
