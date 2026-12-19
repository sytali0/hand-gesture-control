from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum

from src.hand_tracker import Landmark, TrackedHand


class GestureType(Enum):
    NONE = "NONE"
    POINT = "POINT"
    TWO_FINGERS = "TWO_FINGERS"
    PINCH_INDEX = "PINCH_INDEX"
    PINCH_MIDDLE = "PINCH_MIDDLE"
    PINCH_RING = "PINCH_RING"
    VOLUME_PINCH = "VOLUME_PINCH"
    FIST = "FIST"
    OPEN_PALM = "OPEN_PALM"
    FOUR_FINGERS = "FOUR_FINGERS"
    THUMBS_UP = "THUMBS_UP"
    ROCK = "ROCK"


GESTURE_LABELS_TR: dict[GestureType, str] = {
    GestureType.NONE: "El Algılanmadı / Nötr",
    GestureType.POINT: "İşaret Parmağı",
    GestureType.TWO_FINGERS: "İki Parmak (Seç / Kaydır)",
    GestureType.PINCH_INDEX: "Sol Tık (Baş+İşaret)",
    GestureType.PINCH_MIDDLE: "Çift Tık / Dosya Aç (Baş+Orta)",
    GestureType.PINCH_RING: "Sağ Tık (Baş+Yüzük)",
    GestureType.VOLUME_PINCH: "Ses Ayarı (Baş↔İşaret)",
    GestureType.FIST: "Yumruk (Sessiz Onayı)",
    GestureType.OPEN_PALM: "Açık El (Temizle Onayı)",
    GestureType.FOUR_FINGERS: "Dört Parmak (Mod Değiştir)",
    GestureType.THUMBS_UP: "Başparmak Yukarı (OCR Oku)",
    GestureType.ROCK: "Zoom Hareketi (İşaret+Serçe)",
}


@dataclass(frozen=True)
class HandAnalysis:
    hand: TrackedHand
    fingers: dict[str, bool]
    palm_scale: float
    thumb_index_ratio: float
    thumb_middle_ratio: float
    thumb_ring_ratio: float
    index_tip: tuple[float, float]
    gesture: GestureType


def _dist(a: Landmark, b: Landmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _is_finger_extended(lm: list[Landmark], tip_idx: int, pip_idx: int) -> bool:
    wrist = lm[0]
    tip_d = _dist(lm[tip_idx], wrist)
    pip_d = _dist(lm[pip_idx], wrist)
    return tip_d > pip_d * 1.12 and lm[tip_idx].y < lm[pip_idx].y + 0.025


def _is_thumb_extended(lm: list[Landmark], palm_scale: float) -> bool:
    # Mirror- and handedness-invariant geometric check relative to pinky MCP (17) and index MCP (5)
    tip_to_pinky = _dist(lm[4], lm[17])
    ip_to_pinky = _dist(lm[3], lm[17])
    tip_to_index_mcp = _dist(lm[4], lm[5])
    return tip_to_pinky > ip_to_pinky * 1.15 and tip_to_index_mcp > palm_scale * 0.45


def analyze_hand(
    hand: TrackedHand,
    pinch_ratio_threshold: float = 0.38,
    volume_mode: bool = False,
) -> HandAnalysis:
    lm = hand.landmarks
    palm_scale = max(_dist(lm[0], lm[9]), 1e-4)

    fingers = {
        "thumb": _is_thumb_extended(lm, palm_scale),
        "index": _is_finger_extended(lm, 8, 6),
        "middle": _is_finger_extended(lm, 12, 10),
        "ring": _is_finger_extended(lm, 16, 14),
        "pinky": _is_finger_extended(lm, 20, 18),
    }

    ti_ratio = _dist(lm[4], lm[8]) / palm_scale
    tm_ratio = _dist(lm[4], lm[12]) / palm_scale
    tr_ratio = _dist(lm[4], lm[16]) / palm_scale

    gesture = _classify(
        lm,
        fingers,
        ti_ratio,
        tm_ratio,
        tr_ratio,
        pinch_ratio_threshold,
        volume_mode,
    )

    return HandAnalysis(
        hand=hand,
        fingers=fingers,
        palm_scale=palm_scale,
        thumb_index_ratio=ti_ratio,
        thumb_middle_ratio=tm_ratio,
        thumb_ring_ratio=tr_ratio,
        index_tip=(lm[8].x, lm[8].y),
        gesture=gesture,
    )


def _classify(
    lm: list[Landmark],
    fingers: dict[str, bool],
    ti_ratio: float,
    tm_ratio: float,
    tr_ratio: float,
    pinch_threshold: float,
    volume_mode: bool,
) -> GestureType:
    thumb = fingers["thumb"]
    idx = fingers["index"]
    mid = fingers["middle"]
    ring = fingers["ring"]
    pinky = fingers["pinky"]

    # Check pinch gestures FIRST (before OPEN_PALM / FOUR_FINGERS) because during a real
    # pinch the thumb and pinched finger stay raised above the palm MCP joints.
    # Requiring tip.y < mcp.y prevents curled fingers resting near the thumb from misfiring.
    if not volume_mode:
        index_raised = lm[8].y < lm[5].y - 0.01
        middle_raised = lm[12].y < lm[9].y - 0.01
        ring_raised = lm[16].y < lm[13].y - 0.01

        if tm_ratio < pinch_threshold and middle_raised and (idx or ring or pinky):
            return GestureType.PINCH_MIDDLE
        if tr_ratio < pinch_threshold and ring_raised and (idx or mid or pinky):
            return GestureType.PINCH_RING
        if ti_ratio < pinch_threshold and index_raised and (mid or ring or pinky):
            return GestureType.PINCH_INDEX
        if (
            ti_ratio < pinch_threshold * 0.75
            and index_raised
            and (not mid)
            and (not ring)
            and (not pinky)
            and tm_ratio > pinch_threshold * 1.15
        ):
            return GestureType.PINCH_INDEX

    # High-priority discrete poses
    if thumb and idx and mid and ring and pinky:
        return GestureType.OPEN_PALM
    if (not thumb) and idx and mid and ring and pinky:
        return GestureType.FOUR_FINGERS
    if idx and pinky and (not mid) and (not ring):
        return GestureType.ROCK

    # Volume pinch mode: thumb+index distance controls volume while middle/ring/pinky are curled
    if volume_mode and (not mid) and (not ring) and (not pinky):
        if idx:
            return GestureType.VOLUME_PINCH
        if thumb and not idx:
            return GestureType.THUMBS_UP
        return GestureType.FIST

    if thumb and (not idx) and (not mid) and (not ring) and (not pinky):
        return GestureType.THUMBS_UP
    if (not thumb) and (not idx) and (not mid) and (not ring) and (not pinky):
        return GestureType.FIST
    if idx and mid and (not ring) and (not pinky):
        return GestureType.TWO_FINGERS
    if idx and (not mid) and (not ring) and (not pinky):
        return GestureType.POINT

    return GestureType.NONE


class GestureStabilizer:
    """Rolling majority vote filter to prevent single-frame gesture flicker."""

    def __init__(self, window_size: int = 3) -> None:
        self.window_size = max(1, window_size)
        self._buffer: deque[GestureType] = deque(maxlen=self.window_size)

    def update(self, gesture: GestureType) -> GestureType:
        self._buffer.append(gesture)
        if not self._buffer:
            return GestureType.NONE
        counts = Counter(self._buffer)
        most_common_gesture, _ = counts.most_common(1)[0]
        return most_common_gesture

    def reset(self) -> None:
        self._buffer.clear()
