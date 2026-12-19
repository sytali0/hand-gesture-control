from __future__ import annotations

import pytest

from src.gesture_recognizer import GestureStabilizer, GestureType, analyze_hand
from src.hand_tracker import Landmark, TrackedHand


def make_hand(
    thumb_open: bool = False,
    index_open: bool = False,
    middle_open: bool = False,
    ring_open: bool = False,
    pinky_open: bool = False,
    pinch_target: str | None = None,
    thumb_index_dist_scale: float | None = None,
    scale: float = 1.0,
    mirrored: bool = False,
    origin: tuple[float, float] = (0.5, 0.7),
) -> TrackedHand:
    """Build a realistic synthetic 21-landmark hand for unit testing."""
    ox, oy = origin
    sign = -1.0 if mirrored else 1.0

    def pt(dx: float, dy: float) -> Landmark:
        return Landmark(ox + dx * scale * sign, oy + dy * scale, 0.0)

    lm: list[Landmark] = [Landmark(0.0, 0.0, 0.0) for _ in range(21)]

    # Wrist (0) and palm MCPs (5, 9, 13, 17)
    lm[0] = pt(0.0, 0.0)
    lm[5] = pt(-0.04, -0.14)
    lm[9] = pt(0.00, -0.15)
    lm[13] = pt(0.04, -0.14)
    lm[17] = pt(0.08, -0.12)

    # Thumb chain (1..4)
    lm[1] = pt(-0.05, -0.04)
    lm[2] = pt(-0.08, -0.08)
    if thumb_open:
        lm[3] = pt(-0.11, -0.12)
        lm[4] = pt(-0.16, -0.15)
    else:
        lm[3] = pt(-0.04, -0.11)
        lm[4] = pt(0.01, -0.12)

    def set_finger(mcp: int, pip: int, dip: int, tip: int, x_base: float, is_open: bool, y_mcp: float) -> None:
        if is_open:
            lm[pip] = pt(x_base, y_mcp - 0.06)
            lm[dip] = pt(x_base, y_mcp - 0.11)
            lm[tip] = pt(x_base, y_mcp - 0.16)
        else:
            lm[pip] = pt(x_base, y_mcp - 0.04)
            lm[dip] = pt(x_base, y_mcp - 0.01)
            lm[tip] = pt(x_base, y_mcp + 0.02)

    set_finger(5, 6, 7, 8, -0.04, index_open, -0.14)
    set_finger(9, 10, 11, 12, 0.00, middle_open, -0.15)
    set_finger(13, 14, 15, 16, 0.04, ring_open, -0.14)
    set_finger(17, 18, 19, 20, 0.08, pinky_open, -0.12)

    # Adjust thumb & target tip to touch for pinch tests
    if pinch_target == "index":
        lm[4] = pt(-0.04, -0.22)
        lm[8] = pt(-0.04, -0.23)
    elif pinch_target == "middle":
        lm[4] = pt(0.00, -0.23)
        lm[12] = pt(0.00, -0.24)
    elif pinch_target == "ring":
        lm[4] = pt(0.04, -0.22)
        lm[16] = pt(0.04, -0.23)

    if thumb_index_dist_scale is not None:
        # Place thumb tip at desired palm_scale * thumb_index_dist_scale from index tip
        palm = 0.15
        lm[8] = pt(-0.04, -0.30)
        lm[4] = pt(-0.04 - palm * thumb_index_dist_scale, -0.30)

    return TrackedHand(landmarks=lm, handedness="Left" if mirrored else "Right", score=0.99)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (dict(index_open=True), GestureType.POINT),
        (dict(index_open=True, middle_open=True), GestureType.TWO_FINGERS),
        (dict(thumb_open=True, index_open=True, middle_open=True, ring_open=True, pinky_open=True), GestureType.OPEN_PALM),
        (dict(index_open=True, middle_open=True, ring_open=True, pinky_open=True), GestureType.FOUR_FINGERS),
        (dict(), GestureType.FIST),
        (dict(thumb_open=True), GestureType.THUMBS_UP),
        (dict(index_open=True, pinky_open=True), GestureType.ROCK),
        (dict(middle_open=True, ring_open=True, pinky_open=True, pinch_target="index"), GestureType.PINCH_INDEX),
        (dict(index_open=True, ring_open=True, pinky_open=True, pinch_target="middle"), GestureType.PINCH_MIDDLE),
        (dict(index_open=True, middle_open=True, pinky_open=True, pinch_target="ring"), GestureType.PINCH_RING),
    ],
)
def test_discrete_gesture_classification(kwargs, expected):
    hand = make_hand(**kwargs)
    analysis = analyze_hand(hand, pinch_ratio_threshold=0.38, volume_mode=False)
    assert analysis.gesture == expected


def test_volume_pinch_ratio_and_classification():
    hand = make_hand(thumb_open=True, index_open=True, thumb_index_dist_scale=1.1)
    analysis = analyze_hand(hand, volume_mode=True)
    assert analysis.gesture == GestureType.VOLUME_PINCH
    assert 0.9 < analysis.thumb_index_ratio < 1.3


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.8])
def test_scale_invariance(scale):
    hand = make_hand(middle_open=True, ring_open=True, pinky_open=True, pinch_target="index", scale=scale)
    assert analyze_hand(hand).gesture == GestureType.PINCH_INDEX

    palm = make_hand(thumb_open=True, index_open=True, middle_open=True, ring_open=True, pinky_open=True, scale=scale)
    assert analyze_hand(palm).gesture == GestureType.OPEN_PALM


@pytest.mark.parametrize("mirrored", [False, True])
def test_mirror_invariance_for_thumb(mirrored):
    thumbs_up = make_hand(thumb_open=True, mirrored=mirrored)
    assert analyze_hand(thumbs_up).gesture == GestureType.THUMBS_UP
    four_fingers = make_hand(index_open=True, middle_open=True, ring_open=True, pinky_open=True, mirrored=mirrored)
    assert analyze_hand(four_fingers).gesture == GestureType.FOUR_FINGERS


def test_gesture_stabilizer_filters_single_frame_spike():
    st = GestureStabilizer(window_size=3)
    assert st.update(GestureType.FIST) == GestureType.FIST
    assert st.update(GestureType.FIST) == GestureType.FIST
    assert st.update(GestureType.POINT) == GestureType.FIST
    assert st.update(GestureType.POINT) == GestureType.POINT
