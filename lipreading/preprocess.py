import os
import sys

import numpy as np

MOUTH_WIDTH = 100
MOUTH_HEIGHT = 50
MAX_FRAMES = 75


def crop_box(frame_shape, center_x, center_y, width_ratio=0.42, height_ratio=0.22):
    height, width = frame_shape[:2]
    box_width = max(8, int(width * width_ratio))
    box_height = max(8, int(height * height_ratio))
    x1 = min(max(0, int(center_x - box_width / 2)), max(0, width - box_width))
    y1 = min(max(0, int(center_y - box_height / 2)), max(0, height - box_height))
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


def mouth_center_or_none(frame):
    face_mesh = _face_mesh()
    height, width = frame.shape[:2]
    if face_mesh is None:
        return width / 2, height * 0.72
    result = face_mesh.process(np.ascontiguousarray(frame[:, :, ::-1]))
    if not result.multi_face_landmarks:
        return None
    landmarks = result.multi_face_landmarks[0].landmark
    mouth = [landmarks[index] for index in (61, 291, 13, 14)]
    return (
        sum(point.x for point in mouth) / len(mouth) * width,
        sum(point.y for point in mouth) / len(mouth) * height,
    )


def mouth_center(frame):
    center = mouth_center_or_none(frame)
    if center is None:
        if os.environ.get("LIP_ALLOW_FIXED_CROP") != "1":
            raise RuntimeError("FaceMesh found no face; refusing silent fixed crop")
        height, width = frame.shape[:2]
        return width / 2, height * 0.72
    return center


def mouth_crop(frame):
    center_x, center_y = mouth_center(frame)
    x1, y1, x2, y2 = crop_box(frame.shape, center_x, center_y)
    return frame[y1:y2, x1:x2]


def mouth_crop_sequence(frames, max_miss_fraction=0.25):
    frames = list(frames)
    if not frames:
        raise ValueError("no frames")
    crops = []
    misses = 0
    last_crop = None
    pending = 0
    for frame in frames:
        center = mouth_center_or_none(frame)
        if center is None and os.environ.get("LIP_ALLOW_FIXED_CROP") != "1":
            misses += 1
            if last_crop is None:
                pending += 1
            else:
                crops.append(last_crop)
            continue
        if center is None:
            height, width = frame.shape[:2]
            center = width / 2, height * 0.72
        x1, y1, x2, y2 = crop_box(frame.shape, center[0], center[1])
        last_crop = frame[y1:y2, x1:x2]
        if pending:
            crops.extend([last_crop] * pending)
            pending = 0
        crops.append(last_crop)
    if last_crop is None:
        raise RuntimeError(f"FaceMesh found no face in any of {len(frames)} frames")
    if misses > max_miss_fraction * len(frames):
        raise RuntimeError(
            f"FaceMesh missed {misses}/{len(frames)} frames, over the "
            f"{max_miss_fraction:.0%} per-clip limit; inspect this clip instead of training on it"
        )
    return crops, misses
