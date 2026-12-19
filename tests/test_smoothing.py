from __future__ import annotations

import math

from src.smoothing import AdaptivePointSmoother, ScalarSmoother


def test_adaptive_point_smoother_first_point_exact():
    s = AdaptivePointSmoother(min_alpha=0.18, max_alpha=0.75, speed_scale=0.08)
    assert s.update(0.5, 0.4) == (0.5, 0.4)


def test_adaptive_point_smoother_damps_small_jitter():
    s = AdaptivePointSmoother(min_alpha=0.18, max_alpha=0.75, speed_scale=0.08)
    s.update(0.5, 0.5)
    sx, sy = s.update(0.505, 0.496)
    # Small move should stay much closer to previous than to new point
    assert abs(sx - 0.5) < abs(0.505 - 0.5) * 0.4
    assert abs(sy - 0.5) < abs(0.496 - 0.5) * 0.4


def test_adaptive_point_smoother_responds_fast_to_large_jump():
    s = AdaptivePointSmoother(min_alpha=0.18, max_alpha=0.75, speed_scale=0.08)
    s.update(0.2, 0.2)
    sx, sy = s.update(0.8, 0.2)
    # Large jump uses max_alpha=0.75 -> moves 75% of the way immediately
    assert math.isclose(sx, 0.2 + 0.75 * 0.6, rel_tol=1e-4)
    assert math.isclose(sy, 0.2, abs_tol=1e-6)


def test_adaptive_point_smoother_reset():
    s = AdaptivePointSmoother()
    s.update(0.1, 0.1)
    s.reset()
    assert s.update(0.9, 0.8) == (0.9, 0.8)


def test_scalar_smoother_converges_and_resets():
    s = ScalarSmoother(alpha=0.5)
    assert s.update(0.0) == 0.0
    assert math.isclose(s.update(100.0), 50.0)
    assert math.isclose(s.update(100.0), 75.0)
    s.reset()
    assert s.update(20.0) == 20.0
