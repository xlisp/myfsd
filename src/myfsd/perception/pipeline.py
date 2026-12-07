"""统一 PyTorch 感知管线：支持 SSDLite、开源 TwinLiteNet、开源 YOLOPv2 与自训练 FSDNet。"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np

from myfsd.config import PerceptionConfig
from myfsd.types import Detection, LaneResult, PerceptionOutput

from .detector import TorchObjectDetector, select_torch_device
from .fsdnet import FSDNetInference
from .lane import LaneDetector
from .twinlitenet import TwinLiteNetInference, estimate_offset_from_drivable_mask
from .yolopv2 import YOLOPv2Inference


class PerceptionPipeline:
    """整合所有视觉感知子模块，输出结构化 PerceptionOutput。"""

    def __init__(self, config: PerceptionConfig) -> None:
        self.config = config
        self.device = select_torch_device(config.device)

        self.yolopv2: Optional[YOLOPv2Inference] = None
        if config.yolopv2_checkpoint:
            self.yolopv2 = YOLOPv2Inference(
                config.yolopv2_checkpoint,
                device=self.device,
                conf_threshold=config.score_threshold,
            )

        self.twinlitenet: Optional[TwinLiteNetInference] = None
        if config.twinlitenet_checkpoint:
            self.twinlitenet = TwinLiteNetInference(config.twinlitenet_checkpoint, self.device)

        self.detector: Optional[TorchObjectDetector] = None
        # 若已加载三合一 YOLOPv2，默认不再重复跑 SSDLite，避免冗余计算
        if config.detector_enabled and self.yolopv2 is None:
            self.detector = TorchObjectDetector(
                device=str(self.device),
                pretrained=config.detector_pretrained,
                score_threshold=config.score_threshold,
                road_classes_only=config.road_classes_only,
                weights_path=config.detector_weights,
            )

        self.lane_detector = LaneDetector()

        self.fsdnet: Optional[FSDNetInference] = None
        if config.fsdnet_checkpoint:
            self.fsdnet = FSDNetInference(config.fsdnet_checkpoint, self.device)

        self._frame_counter = 0
        self._cached_detections: List[Detection] = []
        self._cached_da_mask: Optional[np.ndarray] = None
        self._cached_ll_mask: Optional[np.ndarray] = None

    def process(self, image_bgr: np.ndarray) -> PerceptionOutput:
        t0 = time.perf_counter()
        self._frame_counter += 1
        step = max(1, int(self.config.detect_every_n_frames))
        should_run_heavy = self._frame_counter == 1 or self._frame_counter % step == 0

        if self.yolopv2 is not None:
            if should_run_heavy:
                dets, da_mask, ll_mask = self.yolopv2.predict(image_bgr)
                self._cached_detections = dets
                self._cached_da_mask = da_mask
                self._cached_ll_mask = ll_mask
        else:
            if self.detector is not None and should_run_heavy:
                self._cached_detections = self.detector.detect(image_bgr)
            if self.twinlitenet is not None and should_run_heavy:
                da_mask, ll_mask = self.twinlitenet.predict(image_bgr)
                self._cached_da_mask = da_mask
                self._cached_ll_mask = ll_mask

        lane_res: LaneResult
        if self._cached_da_mask is not None:
            center_x, offset, conf = estimate_offset_from_drivable_mask(self._cached_da_mask)
            lane_res = LaneResult(
                lane_center_x=center_x if conf > 0.0 else None,
                lateral_offset_norm=offset,
                confidence=conf,
                drivable_mask=self._cached_da_mask,
                lane_mask=self._cached_ll_mask,
            )
            # 当神经分割在室内/无道路画面未检出明显路面时，保留经典车道线作为补充
            if conf == 0.0:
                fallback = self.lane_detector.detect(image_bgr)
                lane_res.left_line = fallback.left_line
                lane_res.right_line = fallback.right_line
                lane_res.lane_center_x = fallback.lane_center_x
                lane_res.lateral_offset_norm = fallback.lateral_offset_norm
                lane_res.confidence = fallback.confidence
        else:
            lane_res = self.lane_detector.detect(image_bgr)

        policy_pred = None
        if self.fsdnet is not None:
            policy_pred = self.fsdnet.predict(image_bgr)
            if policy_pred.drivable_mask is not None and lane_res.drivable_mask is None:
                lane_res.drivable_mask = policy_pred.drivable_mask

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PerceptionOutput(
            detections=list(self._cached_detections),
            lane=lane_res,
            policy=policy_pred,
            inference_ms=elapsed_ms,
            device=str(self.device),
        )
