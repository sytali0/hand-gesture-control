from __future__ import annotations

import math


class AdaptivePointSmoother:
    """Speed-adaptive exponential smoothing for 2D coordinates.

    Low speed uses a small alpha to suppress hand jitter; fast motion ramps
    alpha toward max_alpha to minimize cursor/drawing lag.
    """

    def __init__(
        self,
        min_alpha: float = 0.18,
        max_alpha: float = 0.75,
        speed_scale: float = 0.08,
    ) -> None:
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.speed_scale = max(speed_scale, 1e-6)
        self._prev_x: float | None = None
        self._prev_y: float | None = None

    def update(self, x: float, y: float) -> tuple[float, float]:
        if self._prev_x is None or self._prev_y is None:
            self._prev_x = x
            self._prev_y = y
            return x, y

        dist = math.hypot(x - self._prev_x, y - self._prev_y)
        factor = min(1.0, dist / self.speed_scale)
        alpha = self.min_alpha + (self.max_alpha - self.min_alpha) * factor

        sx = self._prev_x + alpha * (x - self._prev_x)
        sy = self._prev_y + alpha * (y - self._prev_y)
        self._prev_x = sx
        self._prev_y = sy
        return sx, sy

    def reset(self) -> None:
        self._prev_x = None
        self._prev_y = None


class ScalarSmoother:
    """Simple exponential moving average for scalar values (volume, zoom)."""

    def __init__(self, alpha: float = 0.30) -> None:
        self.alpha = max(0.0, min(1.0, alpha))
        self._value: float | None = None

    def update(self, value: float) -> float:
        if self._value is None:
            self._value = value
            return value
        self._value = self._value + self.alpha * (value - self._value)
        return self._value

    def reset(self) -> None:
        self._value = None
