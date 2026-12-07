"""车道线检测与自车横向偏移估计模块。"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from myfsd.types import LaneResult


class LaneDetector:
    """基于颜色过滤 + Canny 边缘 + 霍夫变换与时序平滑的轻量级车道线检测器。"""

    def __init__(self, smoothing: float = 0.35) -> None:
        self.smoothing = float(np.clip(smoothing, 0.05, 1.0))
        self._prev_left: Optional[np.ndarray] = None
        self._prev_right: Optional[np.ndarray] = None

    @staticmethod
    def _build_roi_mask(h: int, w: int) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.uint8)
        polygon = np.array(
            [
                [
                    (int(w * 0.04), h),
                    (int(w * 0.96), h),
                    (int(w * 0.65), int(h * 0.54)),
                    (int(w * 0.35), int(h * 0.54)),
                ]
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, polygon, 255)
        return mask

    @staticmethod
    def _average_lines(
        segments: List[Tuple[float, float, float]], y_bottom: int, y_top: int
    ) -> Optional[np.ndarray]:
        if not segments:
            return None
        weights = np.array([w for _, _, w in segments], dtype=np.float64)
        slopes = np.array([m for m, _, _ in segments], dtype=np.float64)
        intercepts = np.array([b for _, b, _ in segments], dtype=np.float64)
        mean_m = float(np.average(slopes, weights=weights))
        mean_b = float(np.average(intercepts, weights=weights))
        if abs(mean_m) < 1e-3:
            return None
        x_bottom = (y_bottom - mean_b) / mean_m
        x_top = (y_top - mean_b) / mean_m
        return np.array([x_bottom, y_bottom, x_top, y_top], dtype=np.float64)

    def _smooth(self, current: Optional[np.ndarray], prev: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if current is None:
            return prev
        if prev is None:
            return current
        return self.smoothing * current + (1.0 - self.smoothing) * prev

    def detect(self, image_bgr: np.ndarray) -> LaneResult:
        h, w = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        # 白色 + 黄色车道线颜色掩膜
        white_mask = cv2.inRange(hsv, np.array([0, 0, 185]), np.array([180, 65, 255]))
        yellow_mask = cv2.inRange(hsv, np.array([15, 70, 120]), np.array([38, 255, 255]))
        color_mask = cv2.bitwise_or(white_mask, yellow_mask)

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.bitwise_or(cv2.GaussianBlur(gray, (5, 5), 0), color_mask)
        edges = cv2.Canny(enhanced, 60, 150)

        roi_edges = cv2.bitwise_and(edges, self._build_roi_mask(h, w))
        raw_lines = cv2.HoughLinesP(
            roi_edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=32,
            minLineLength=max(24, w // 22),
            maxLineGap=max(18, w // 20),
        )

        left_candidates: List[Tuple[float, float, float]] = []
        right_candidates: List[Tuple[float, float, float]] = []

        if raw_lines is not None:
            for line in raw_lines.reshape(-1, 4):
                x1, y1, x2, y2 = map(float, line)
                dx = x2 - x1
                dy = y2 - y1
                if abs(dx) < 1e-3:
                    continue
                slope = dy / dx
                # 过滤近似水平干扰线
                if abs(slope) < 0.35 or abs(slope) > 4.5:
                    continue
                length = float(np.hypot(dx, dy))
                intercept = y1 - slope * x1
                mid_x = 0.5 * (x1 + x2)
                if slope < 0 and mid_x < w * 0.58:
                    left_candidates.append((slope, intercept, length))
                elif slope > 0 and mid_x > w * 0.42:
                    right_candidates.append((slope, intercept, length))

        y_bottom = h - 1
        y_top = int(h * 0.58)
        cur_left = self._average_lines(left_candidates, y_bottom, y_top)
        cur_right = self._average_lines(right_candidates, y_bottom, y_top)

        self._prev_left = self._smooth(cur_left, self._prev_left) if cur_left is not None else None
        self._prev_right = self._smooth(cur_right, self._prev_right) if cur_right is not None else None

        def _clip_line(arr: Optional[np.ndarray]) -> Optional[Tuple[int, int, int, int]]:
            if arr is None:
                return None
            return (
                int(np.clip(arr[0], -w, w * 2)),
                int(np.clip(arr[1], 0, h - 1)),
                int(np.clip(arr[2], -w, w * 2)),
                int(np.clip(arr[3], 0, h - 1)),
            )

        left_line = _clip_line(self._prev_left)
        right_line = _clip_line(self._prev_right)

        confidence = 0.0
        lane_center_x: Optional[float] = None
        if left_line is not None and right_line is not None:
            # 使用前瞻点（车道线中上部）计算目标车道中心
            left_x_look = 0.4 * left_line[0] + 0.6 * left_line[2]
            right_x_look = 0.4 * right_line[0] + 0.6 * right_line[2]
            lane_center_x = 0.5 * (left_x_look + right_x_look)
            confidence = 1.0
        elif left_line is not None:
            left_x_look = 0.4 * left_line[0] + 0.6 * left_line[2]
            lane_center_x = left_x_look + w * 0.24
            confidence = 0.55
        elif right_line is not None:
            right_x_look = 0.4 * right_line[0] + 0.6 * right_line[2]
            lane_center_x = right_x_look - w * 0.24
            confidence = 0.55

        lateral_offset_norm = 0.0
        if lane_center_x is not None:
            # 正值表示目标中心在画面右侧，需要向右转向
            lateral_offset_norm = float(np.clip((lane_center_x - w * 0.5) / (w * 0.35), -1.0, 1.0))

        return LaneResult(
            left_line=left_line,
            right_line=right_line,
            lane_center_x=lane_center_x,
            lateral_offset_norm=lateral_offset_norm,
            confidence=confidence,
        )
