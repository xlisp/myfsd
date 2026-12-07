"""FSD 实时 HUD 渲染器：叠加检测框、车道走廊、预测转向弧线、状态与遥测仪表。"""

from __future__ import annotations

import math
from typing import Tuple

import cv2
import numpy as np

from myfsd.types import ControlCommand, PerceptionOutput


def _state_color(state: str) -> Tuple[int, int, int]:
    if state == "AEB_STOP":
        return (40, 40, 240)  # 红
    if state == "FOLLOWING":
        return (0, 195, 255)  # 橙黄
    if state == "FSD_POLICY":
        return (235, 165, 40)  # 蓝青
    return (70, 220, 90)  # 绿


def render_hud(
    image_bgr: np.ndarray,
    perception: PerceptionOutput,
    command: ControlCommand,
    fps: float,
    source_name: str = "",
) -> np.ndarray:
    """在 BGR 帧上绘制 FSD 驾驶感知与控制 HUD。"""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]

    # 1. 可行驶区域与神经车道线掩膜（TwinLiteNet / YOLOPv2 / FSDNet）
    if perception.lane.drivable_mask is not None:
        raw_da = perception.lane.drivable_mask
        overlay = canvas.copy()
        if raw_da.shape[:2] == (h, w):
            overlay[raw_da > 0.5] = (40, 200, 75)
        else:
            mask = cv2.resize(raw_da, (w, int(h * 0.8)))
            roi = overlay[int(h * 0.2) :, :]
            roi[mask > 0.5] = (40, 200, 75)
        cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0.0, canvas)

    if perception.lane.lane_mask is not None:
        ll = perception.lane.lane_mask
        if ll.shape[:2] != (h, w):
            ll = cv2.resize(ll, (w, h), interpolation=cv2.INTER_NEAREST)
        overlay = canvas.copy()
        overlay[ll > 0.5] = (40, 90, 255)
        cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0.0, canvas)

    # 2. 车道走廊与左右车道线
    lane = perception.lane
    if lane.left_line is not None and lane.right_line is not None:
        lx1, ly1, lx2, ly2 = lane.left_line
        rx1, ry1, rx2, ry2 = lane.right_line
        poly = np.array([[lx1, ly1], [lx2, ly2], [rx2, ry2], [rx1, ry1]], dtype=np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly], (120, 210, 60))
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0.0, canvas)

    if lane.left_line is not None:
        x1, y1, x2, y2 = lane.left_line
        cv2.line(canvas, (x1, y1), (x2, y2), (0, 255, 170), 3)
    if lane.right_line is not None:
        x1, y1, x2, y2 = lane.right_line
        cv2.line(canvas, (x1, y1), (x2, y2), (0, 255, 170), 3)

    # 3. 预测轨迹弧线（根据转向角绘制自车前方行驶路径）
    pts = []
    for i in range(1, 14):
        t = i / 13.0
        py = int(h - t * (h * 0.38))
        px = int(w * 0.5 + command.steering_norm * (w * 0.26) * (t**1.6))
        pts.append([px, py])
    if len(pts) >= 2:
        cv2.polylines(
            canvas,
            [np.array(pts, dtype=np.int32)],
            isClosed=False,
            color=_state_color(command.state),
            thickness=3,
        )

    # 4. 目标检测框与距离标注
    for det in perception.detections:
        x1, y1, x2, y2 = det.bbox
        color = (40, 60, 255) if det.in_ego_path else (255, 190, 40)
        thickness = 3 if det.in_ego_path else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        dist_str = f" {det.distance_m:.1f}m" if det.distance_m is not None else ""
        tag = f"{det.label} {det.score:.2f}{dist_str}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(canvas, tag, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)

    # 5. 顶部半透明状态条
    top_h = 56
    bar = canvas.copy()
    cv2.rectangle(bar, (0, 0), (w, top_h), (18, 22, 28), -1)
    cv2.addWeighted(bar, 0.72, canvas, 0.28, 0.0, canvas)

    st_color = _state_color(command.state)
    cv2.putText(
        canvas,
        f"MYFSD [PyTorch:{perception.device.upper()}]  STATE: {command.state}",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        st_color,
        2,
        cv2.LINE_AA,
    )
    info_line = (
        f"FPS: {fps:4.1f} | INF: {perception.inference_ms:5.1f}ms | "
        f"OBJ: {len(perception.detections)} | SPD: {command.target_speed_kmh:4.1f} km/h"
    )
    if source_name:
        info_line += f" | SRC: {source_name[:22]}"
    cv2.putText(
        canvas,
        info_line,
        (12, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (225, 232, 240),
        1,
        cv2.LINE_AA,
    )

    # 6. 右下角方向盘 + 油门/刹车微仪表
    panel_w, panel_h = 188, 92
    px0, py0 = max(0, w - panel_w - 10), max(top_h + 6, h - panel_h - 10)
    panel = canvas.copy()
    cv2.rectangle(panel, (px0, py0), (px0 + panel_w, py0 + panel_h), (18, 22, 28), -1)
    cv2.addWeighted(panel, 0.72, canvas, 0.28, 0.0, canvas)

    # 方向盘圆环
    cx, cy, r = px0 + 42, py0 + 46, 26
    cv2.circle(canvas, (cx, cy), r, (190, 200, 210), 2, cv2.LINE_AA)
    angle_rad = math.radians(command.steering_deg * 2.5 - 90.0)
    sx = int(cx + r * 0.85 * math.cos(angle_rad))
    sy = int(cy + r * 0.85 * math.sin(angle_rad))
    cv2.line(canvas, (cx, cy), (sx, sy), st_color, 3, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"{command.steering_deg:+5.1f}d",
        (px0 + 14, py0 + 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (220, 225, 230),
        1,
        cv2.LINE_AA,
    )

    # 油门条（绿）与刹车条（红）
    bx = px0 + 84
    bar_w = 90
    cv2.putText(canvas, "THR", (bx, py0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 210, 220), 1)
    cv2.rectangle(canvas, (bx, py0 + 32), (bx + bar_w, py0 + 44), (60, 65, 72), -1)
    cv2.rectangle(canvas, (bx, py0 + 32), (bx + int(bar_w * command.throttle), py0 + 44), (60, 220, 90), -1)

    cv2.putText(canvas, "BRK", (bx, py0 + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 210, 220), 1)
    cv2.rectangle(canvas, (bx, py0 + 68), (bx + bar_w, py0 + 80), (60, 65, 72), -1)
    cv2.rectangle(canvas, (bx, py0 + 68), (bx + int(bar_w * command.brake), py0 + 80), (50, 60, 240), -1)

    return canvas
