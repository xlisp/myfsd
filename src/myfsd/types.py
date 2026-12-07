"""MyFSD 核心数据结构定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class FramePacket:
    """摄像头采集的单帧数据包。"""

    frame_id: int
    timestamp: float
    image_bgr: np.ndarray  # H x W x 3, uint8, BGR
    source_name: str = ""


@dataclass
class Detection:
    """单个目标检测结果。"""

    label: str
    class_id: int
    score: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    distance_m: Optional[float] = None
    in_ego_path: bool = False


@dataclass
class LaneResult:
    """车道线与自车偏移估计结果。"""

    left_line: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2)
    right_line: Optional[Tuple[int, int, int, int]] = None
    lane_center_x: Optional[float] = None
    lateral_offset_norm: float = 0.0  # [-1, 1], 负值表示车辆偏左（需向右修）
    confidence: float = 0.0
    drivable_mask: Optional[np.ndarray] = None  # H x W float32 in [0, 1] 或 uint8
    lane_mask: Optional[np.ndarray] = None  # H x W float32 in [0, 1]（神经车道线分割掩膜）


@dataclass
class PolicyPrediction:
    """PyTorch 端到端 FSDNet 策略输出。"""

    steering_norm: float  # [-1, 1]
    throttle: float  # [0, 1]
    brake: float  # [0, 1]
    drivable_mask: Optional[np.ndarray] = None  # H x W float32 in [0, 1]


@dataclass
class PerceptionOutput:
    """单帧完整感知结果。"""

    detections: List[Detection] = field(default_factory=list)
    lane: LaneResult = field(default_factory=LaneResult)
    policy: Optional[PolicyPrediction] = None
    inference_ms: float = 0.0
    device: str = "cpu"


@dataclass
class ControlCommand:
    """规划与控制模块输出的车辆控制指令。"""

    steering_norm: float  # [-1.0, 1.0]，负值左转，正值右转
    steering_deg: float
    throttle: float  # [0.0, 1.0]
    brake: float  # [0.0, 1.0]
    target_speed_kmh: float
    state: str  # CRUISING | FOLLOWING | AEB_STOP | LANE_KEEP
    lead_distance_m: Optional[float] = None
    reason: str = ""
