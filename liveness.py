"""
Blink-based liveness check for SARAS face login.

A printed photo or a still image on a phone cannot blink. The browser sends
a short burst of frames (about 3 seconds); for each frame we measure the
Eye Aspect Ratio (EAR) from the 68-point dlib landmarks that
face_recognition already ships with. A blink is an open -> closed -> open
pattern in the EAR values.

Limits (be honest about them in the report/demo): a video replay of the
real person blinking can still pass. Blink detection stops photos, not
videos or 3D masks.
"""

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import face_recognition
except Exception:  # pragma: no cover - handled at runtime
    face_recognition = None


def eye_aspect_ratio(eye: Sequence[Tuple[float, float]]) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)  (Soukupova & Cech, 2016)."""
    p = np.asarray(eye, dtype=np.float64)
    if p.shape != (6, 2):
        return 0.0
    vertical_1 = np.linalg.norm(p[1] - p[5])
    vertical_2 = np.linalg.norm(p[2] - p[4])
    horizontal = np.linalg.norm(p[0] - p[3])
    if horizontal <= 0:
        return 0.0
    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


def detect_blinks(
    ears: Sequence[Optional[float]],
    closed_ratio: float = 0.75,
    reopen_ratio: float = 0.90,
    min_open_ear: float = 0.18,
) -> Dict[str, Any]:
    """
    Count blinks in a sequence of EAR values (None = no usable face).

    Thresholds are relative to the person's own open-eye EAR (baseline),
    because EAR differs between people and camera angles.
    """
    valid = [e for e in ears if e is not None]
    if not valid:
        return {"blinks": 0, "baseline": 0.0, "min_ear": 0.0}

    baseline = float(np.percentile(valid, 80))
    min_ear = float(min(valid))

    if baseline < min_open_ear:
        # Eyes never clearly open (or landmarks unreliable): no decision.
        return {"blinks": 0, "baseline": baseline, "min_ear": min_ear}

    closed_threshold = baseline * closed_ratio
    open_threshold = baseline * reopen_ratio

    blinks = 0
    seen_open = False
    in_blink = False

    for ear in ears:
        if ear is None:
            continue
        if not in_blink:
            if ear >= open_threshold:
                seen_open = True
            elif ear <= closed_threshold and seen_open:
                in_blink = True
        else:
            if ear >= open_threshold:
                blinks += 1
                in_blink = False

    return {"blinks": blinks, "baseline": baseline, "min_ear": min_ear}


class BlinkLivenessChecker:
    def __init__(
        self,
        resize_width: int = 320,
        min_face_frames: Optional[int] = None,
        closed_ratio: Optional[float] = None,
    ) -> None:
        self.resize_width = resize_width
        self.min_face_frames = int(
            min_face_frames if min_face_frames is not None
            else os.getenv("SARAS_LIVENESS_MIN_FRAMES", "8")
        )
        self.closed_ratio = float(
            closed_ratio if closed_ratio is not None
            else os.getenv("SARAS_BLINK_RATIO", "0.75")
        )

    @property
    def available(self) -> bool:
        return face_recognition is not None

    def _frame_ear(self, frame_bgr: np.ndarray) -> Tuple[Optional[float], int]:
        """Return (average EAR of both eyes, number of faces) for one frame."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return None, 0

        working = frame_bgr
        height, width = working.shape[:2]
        if self.resize_width and width > self.resize_width:
            scale = self.resize_width / float(width)
            working = cv2.resize(working, (self.resize_width, int(height * scale)))

        rgb = cv2.cvtColor(working, cv2.COLOR_BGR2RGB)
        landmarks = face_recognition.face_landmarks(rgb)

        if len(landmarks) != 1:
            return None, len(landmarks)

        face = landmarks[0]
        left = face.get("left_eye")
        right = face.get("right_eye")
        if not left or not right:
            return None, 1

        ear = (eye_aspect_ratio(left) + eye_aspect_ratio(right)) / 2.0
        return ear, 1

    def check(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        if not self.available:
            return {"live": False, "reason": "unavailable",
                    "message": "Liveness engine (face_recognition) is not available."}

        ears: List[Optional[float]] = []
        max_faces = 0
        for frame in frames:
            ear, face_count = self._frame_ear(frame)
            ears.append(ear)
            max_faces = max(max_faces, face_count)

        face_frames = sum(1 for e in ears if e is not None)
        result = detect_blinks(ears, closed_ratio=self.closed_ratio)

        # Index of the frame with eyes most open: best for recognition.
        best_index = None
        if face_frames:
            best_index = max(
                (i for i, e in enumerate(ears) if e is not None),
                key=lambda i: ears[i],
            )

        base = {
            "frames": len(frames),
            "face_frames": face_frames,
            "blinks": result["blinks"],
            "baseline_ear": round(result["baseline"], 3),
            "min_ear": round(result["min_ear"], 3),
            "best_frame_index": best_index,
        }

        if max_faces > 1:
            return {**base, "live": False, "reason": "multiple_faces",
                    "message": "More than one face in view. Only one person please."}

        if face_frames < self.min_face_frames:
            return {**base, "live": False, "reason": "no_face",
                    "message": "Keep your face centered in the camera."}

        if result["blinks"] < 1:
            return {**base, "live": False, "reason": "no_blink",
                    "message": "No blink detected. Please blink naturally once."}

        return {**base, "live": True, "reason": "ok", "message": "Liveness confirmed."}
