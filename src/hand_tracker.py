from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class TrackedHand:
    landmarks: list[Landmark]
    handedness: str
    score: float


HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
)

FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)


def ensure_model_file(model_path: Path, model_url: str) -> Path:
    """Ensure the MediaPipe hand_landmarker.task bundle exists locally."""
    model_path = Path(model_path)
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(model_url, str(model_path))
    return model_path


class HandTracker:
    """Real-time hand tracker using the modern MediaPipe Tasks HandLandmarker API."""

    def __init__(
        self,
        model_path: Path,
        model_url: str,
        max_hands: int = 2,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
    ) -> None:
        resolved_model = ensure_model_file(model_path, model_url)

        base_options = mp.tasks.BaseOptions(model_asset_path=str(resolved_model))
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._start_time = time.perf_counter()
        self._last_timestamp_ms = 0

    def _next_timestamp_ms(self) -> int:
        elapsed_ms = int((time.perf_counter() - self._start_time) * 1000)
        ts = max(elapsed_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = ts
        return ts

    def process(self, frame_bgr: np.ndarray) -> list[TrackedHand]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())

        hands: list[TrackedHand] = []
        if result.hand_landmarks:
            for idx, lm_list in enumerate(result.hand_landmarks):
                landmarks = [Landmark(lm.x, lm.y, lm.z) for lm in lm_list]
                handedness = "Unknown"
                score = 0.0
                if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                    cat = result.handedness[idx][0]
                    handedness = cat.category_name or "Unknown"
                    score = float(cat.score or 0.0)
                hands.append(TrackedHand(landmarks=landmarks, handedness=handedness, score=score))

        # Sort deterministically left-to-right by wrist X coordinate
        hands.sort(key=lambda h: h.landmarks[0].x if h.landmarks else 0.0)
        return hands

    @staticmethod
    def draw_hands(frame_bgr: np.ndarray, hands: list[TrackedHand]) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        for hand in hands:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand.landmarks]
            for start_idx, end_idx in HAND_CONNECTIONS:
                if start_idx < len(pts) and end_idx < len(pts):
                    cv2.line(frame_bgr, pts[start_idx], pts[end_idx], (255, 215, 70), 2, cv2.LINE_AA)
            for idx, (px, py) in enumerate(pts):
                if idx in FINGERTIP_INDICES:
                    cv2.circle(frame_bgr, (px, py), 8, (0, 230, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame_bgr, (px, py), 9, (255, 255, 255), 1, cv2.LINE_AA)
                else:
                    cv2.circle(frame_bgr, (px, py), 4, (80, 240, 140), -1, cv2.LINE_AA)
        return frame_bgr

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
