from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Stroke:
    points: list[tuple[int, int]] = field(default_factory=list)
    color: tuple[int, int, int] = (255, 220, 0)
    thickness: int = 6
    is_eraser: bool = False


class AirCanvas:
    """Layered air-writing canvas with stroke history, undo, glow overlay, and OCR export."""

    def __init__(
        self,
        width: int,
        height: int,
        default_color: tuple[int, int, int] = (255, 220, 0),
        brush_thickness: int = 6,
        eraser_thickness: int = 36,
        glow_enabled: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.color = default_color
        self.brush_thickness = brush_thickness
        self.eraser_thickness = eraser_thickness
        self.eraser_active = False
        self.glow_enabled = glow_enabled

        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self._strokes: list[Stroke] = []
        self._current_stroke: Stroke | None = None

    def set_color(self, color_bgr: tuple[int, int, int]) -> None:
        self.color = color_bgr
        self.eraser_active = False

    def set_eraser(self, enabled: bool) -> None:
        self.eraser_active = enabled

    def set_thickness(self, px: int) -> None:
        self.brush_thickness = max(2, int(px))

    def _draw_segment(
        self,
        target: np.ndarray,
        p1: tuple[int, int],
        p2: tuple[int, int],
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        cv2.line(target, p1, p2, color, thickness, cv2.LINE_AA)

    def add_point(self, x: int, y: int) -> None:
        x = max(0, min(self.width - 1, int(x)))
        y = max(0, min(self.height - 1, int(y)))

        if self._current_stroke is None:
            color = (0, 0, 0) if self.eraser_active else self.color
            thickness = self.eraser_thickness if self.eraser_active else self.brush_thickness
            self._current_stroke = Stroke(
                points=[(x, y)],
                color=color,
                thickness=thickness,
                is_eraser=self.eraser_active,
            )
            cv2.circle(self.canvas, (x, y), max(1, thickness // 2), color, -1, cv2.LINE_AA)
            return

        last_x, last_y = self._current_stroke.points[-1]
        if math.hypot(x - last_x, y - last_y) < 2.0:
            return

        self._current_stroke.points.append((x, y))
        self._draw_segment(
            self.canvas,
            (last_x, last_y),
            (x, y),
            self._current_stroke.color,
            self._current_stroke.thickness,
        )

    def end_stroke(self) -> None:
        if self._current_stroke is not None:
            if self._current_stroke.points:
                self._strokes.append(self._current_stroke)
            self._current_stroke = None

    def _rebuild_canvas(self) -> None:
        self.canvas.fill(0)
        for stroke in self._strokes:
            self._render_stroke(self.canvas, stroke, stroke.color)

    def _render_stroke(
        self,
        target: np.ndarray,
        stroke: Stroke,
        color: tuple[int, int, int],
        thickness_override: int | None = None,
    ) -> None:
        thickness = thickness_override if thickness_override is not None else stroke.thickness
        pts = stroke.points
        if len(pts) == 1:
            cv2.circle(target, pts[0], max(1, thickness // 2), color, -1, cv2.LINE_AA)
            return
        for i in range(1, len(pts)):
            cv2.line(target, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)

    def undo(self) -> bool:
        self.end_stroke()
        if not self._strokes:
            return False
        self._strokes.pop()
        self._rebuild_canvas()
        return True

    def clear(self) -> None:
        self._strokes.clear()
        self._current_stroke = None
        self.canvas.fill(0)

    def has_content(self) -> bool:
        return bool(np.any(self.canvas > 0))

    def overlay_on(self, frame_bgr: np.ndarray) -> np.ndarray:
        if not self.has_content():
            return frame_bgr

        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        mask = gray > 8
        out = frame_bgr.copy()

        if self.glow_enabled:
            glow = cv2.GaussianBlur(self.canvas, (15, 15), 0)
            out = cv2.addWeighted(out, 1.0, glow, 0.55, 0)

        out[mask] = self.canvas[mask]
        return out

    def render_for_ocr(self, padding: int = 48) -> np.ndarray | None:
        """Render strokes as crisp black ink on pure white background for OCR."""
        all_strokes = list(self._strokes)
        if self._current_stroke is not None and self._current_stroke.points:
            all_strokes.append(self._current_stroke)
        if not all_strokes:
            return None

        white_img = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
        for stroke in all_strokes:
            if stroke.is_eraser:
                self._render_stroke(white_img, stroke, (255, 255, 255), thickness_override=stroke.thickness)
            else:
                ink_thickness = max(stroke.thickness + 2, 7)
                self._render_stroke(white_img, stroke, (0, 0, 0), thickness_override=ink_thickness)

        gray = cv2.cvtColor(white_img, cv2.COLOR_BGR2GRAY)
        dark_coords = np.column_stack(np.where(gray < 200))
        if dark_coords.size == 0:
            return None

        y_min, x_min = dark_coords.min(axis=0)
        y_max, x_max = dark_coords.max(axis=0)

        x1 = max(0, int(x_min) - padding)
        y1 = max(0, int(y_min) - padding)
        x2 = min(self.width, int(x_max) + padding)
        y2 = min(self.height, int(y_max) + padding)

        cropped = white_img[y1:y2, x1:x2]
        # Slight dilation strengthens thin strokes for better OCR accuracy
        kernel = np.ones((2, 2), np.uint8)
        cropped = cv2.erode(cropped, kernel, iterations=1)

        ch, cw = cropped.shape[:2]
        if ch < 96:
            scale = 96.0 / max(ch, 1)
            cropped = cv2.resize(
                cropped,
                (max(1, int(cw * scale)), max(1, int(ch * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
        return cropped

    def save_png(self, output_dir: Path) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = output_dir / f"yazi_{timestamp}.png"
        ocr_img = self.render_for_ocr(padding=36)
        img_to_save = ocr_img if ocr_img is not None else self.canvas
        cv2.imwrite(str(out_path), img_to_save)
        return out_path
