"""统一 PyTorch 感知管线：融合目标检测、车道线分析与端到端 FSDNet 策略网络。"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np

from myfsd.config import PerceptionConfig
from myfsd.types import Detection, PerceptionOutput

from .detector import TorchObjectDetector, select_torch_device
from .fsdnet import FSDNetInference
from .lane import LaneDetector


class PerceptionPipeline:
    """整合所有视觉感知子模块，输出结构化 PerceptionOutput。"""

    def __init__(self, config: PerceptionConfig) -> None:
        self.config = config
        self.device = select_torch_device(config.device)

        self.detector: Optional[TorchObjectDetector] = None
        if config.detector_enabled:
            self.detector = TorchObjectDetector(
                device=str(self.device),
                pretrained=config.detector_pretrained,
                score_threshold=config.score_threshold,
                road_classes_only=config.road_classes_only,
            )

        self.lane_detector = LaneDetector()

        self.fsdnet: Optional[FSDNetInference] = None
        if config.fsdnet_checkpoint:
            self.fsdnet = FSDNetInference(config.fsdnet_checkpoint, self.device)

        self._frame_counter = 0
        self._cached_detections: List[Detection] = []

    def process(self, image_bgr: np.ndarray) -> PerceptionOutput:
        t0 = time.perf_counter()
        self._frame_counter += 1

        step = max(1, int(self.config.detect_every_n_frames))
        if self.detector is not None and (self._frame_counter == 1 or self._frame_counter % step == 0):
            self._cached_detections = self.detector.detect(image_bgr)

        lane_res = self.lane_detector.detect(image_bgr)

        policy_pred = None
        if self.fsdnet is not None:
            policy_pred = self.fsdnet.predict(image_bgr)
            if policy_pred.drivable_mask is not None:
                lane_res.drivable_mask = policy_pred.drivable_mask

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PerceptionOutput(
            detections=list(self._cached_detections),
            lane=lane_res,
            policy=policy_pred,
            inference_ms=elapsed_ms,
            device=str(self.device),
        )
