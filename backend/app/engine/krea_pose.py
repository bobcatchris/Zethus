"""DWPose OpenPose skeleton extractor for Krea 2 Pose Control ("PV" mode).

Uses the ONNX models in ``ckpts/support/pose/`` (``yolox_l.onnx`` and ``dw-ll_ucoco_384.onnx``)
together with the SCAIL ONNX runners and OpenPose drawing utilities without requiring
``preprocessing.dwpose.assets`` or a CUDA-only ONNX Runtime build.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PIL import Image

from .. import config

_SESSION_LOCK = threading.Lock()
_SESSIONS: dict[str, object] = {}

_SCORE_THRESHOLD = 0.3
_MMPOSE_IDX = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]
_OPENPOSE_IDX = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]


def _ensure_engine_on_path() -> None:
    import sys

    for root in (str(config.REFERENCE_ENGINE_ROOT), str(config.BACKEND_ROOT)):
        if root not in sys.path:
            sys.path.insert(0, root)


def _onnx_providers() -> list[str]:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    ordered = [
        p
        for p in ("ROCMExecutionProvider", "CPUExecutionProvider")
        if p in available
    ]
    return ordered or ["CPUExecutionProvider"]


def _get_sessions():
    if "det" in _SESSIONS and "pose" in _SESSIONS:
        return _SESSIONS["det"], _SESSIONS["pose"]
    with _SESSION_LOCK:
        if "det" in _SESSIONS and "pose" in _SESSIONS:
            return _SESSIONS["det"], _SESSIONS["pose"]
        pose_dir = Path(config.CKPTS_DIR) / "support" / "pose"
        det_path = pose_dir / "yolox_l.onnx"
        pose_path = pose_dir / "dw-ll_ucoco_384.onnx"
        if not det_path.is_file() or not pose_path.is_file():
            raise RuntimeError(
                f"Krea pose extraction requires {det_path} and {pose_path}"
            )
        import onnxruntime as ort

        providers = _onnx_providers()
        _SESSIONS["det"] = ort.InferenceSession(str(det_path), providers=providers)
        _SESSIONS["pose"] = ort.InferenceSession(str(pose_path), providers=providers)
        return _SESSIONS["det"], _SESSIONS["pose"]


def extract_openpose(image: Image.Image, target_width: int, target_height: int) -> Image.Image:
    """Extract a rendered RGB OpenPose skeleton map of size ``(target_width, target_height)``."""
    _ensure_engine_on_path()
    from models.wan.scail.scail_pose_draw import (
        draw_bodypose_augmentation,
        draw_facepose,
        draw_handpose,
    )
    from models.wan.scail.scail_pose_dwpose_onnxdet import inference_detector
    from models.wan.scail.scail_pose_dwpose_onnxpose import inference_pose

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    src_h, src_w = rgb.shape[:2]
    if src_h <= 0 or src_w <= 0:
        return Image.new("RGB", (target_width, target_height), (0, 0, 0))

    # IDEA-Research DWPose ONNX runners expect BGR HxWx3 arrays matching cv2.imread.
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    det_sess, pose_sess = _get_sessions()
    det_boxes = inference_detector(det_sess, bgr)
    keypoints, scores = inference_pose(pose_sess, det_boxes, bgr)

    final_canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    if keypoints is None or len(keypoints) == 0:
        return Image.fromarray(final_canvas, mode="RGB")

    keypoints_info = np.concatenate((keypoints, scores[..., None]), axis=-1)
    neck = np.mean(keypoints_info[:, [5, 6]], axis=1)
    neck[:, 2] = np.logical_and(
        keypoints_info[:, 5, 2] > _SCORE_THRESHOLD,
        keypoints_info[:, 6, 2] > _SCORE_THRESHOLD,
    ).astype(keypoints_info.dtype)
    new_keypoints_info = np.insert(keypoints_info, 17, neck, axis=1)
    new_keypoints_info[:, _OPENPOSE_IDX] = new_keypoints_info[:, _MMPOSE_IDX]

    norm_kpts = new_keypoints_info[..., :2].copy()
    norm_kpts[..., 0] /= float(src_w)
    norm_kpts[..., 1] /= float(src_h)
    kpt_scores = new_keypoints_info[..., 2]

    for person_idx in range(norm_kpts.shape[0]):
        person_kpts = norm_kpts[person_idx]
        person_scores = kpt_scores[person_idx]

        # 18 OpenPose body joints
        body_cand = person_kpts[:18].copy()
        body_sub = np.array(
            [[i if person_scores[i] > _SCORE_THRESHOLD else -1 for i in range(18)]],
            dtype=np.int32,
        )

        # Mask low-confidence hands & face to (0, 0) so draw_*pose ignores them (`> eps`)
        hands = [
            np.where(person_scores[92:113, None] > _SCORE_THRESHOLD, person_kpts[92:113], 0.0),
            np.where(person_scores[113:134, None] > _SCORE_THRESHOLD, person_kpts[113:134], 0.0),
        ]
        face = np.where(person_scores[24:92, None] > _SCORE_THRESHOLD, person_kpts[24:92], 0.0)

        canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
        canvas = draw_bodypose_augmentation(canvas, body_cand, body_sub, drop_aug=False, shift_aug=False)
        canvas = draw_handpose(canvas, hands)
        canvas = draw_facepose(canvas, [face], optimized_face=False)
        final_canvas = np.maximum(final_canvas, canvas)

    return Image.fromarray(final_canvas, mode="RGB")
