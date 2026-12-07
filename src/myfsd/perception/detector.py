"""基于 PyTorch / torchvision 的实时道路目标检测器（SSDLite320-MobileNetV3）。"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

from myfsd.types import Detection

logger = logging.getLogger(__name__)

# COCO 数据集常见类别名称（道路相关类别重点标注）
COCO_ROAD_CLASSES: Dict[int, str] = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    6: "bus",
    7: "train",
    8: "truck",
    10: "traffic_light",
    11: "fire_hydrant",
    13: "stop_sign",
    14: "parking_meter",
    17: "cat",
    18: "dog",
}

# 用于单目相机粗略测距的经验物理高度（单位：米）
APPROX_OBJECT_HEIGHT_M: Dict[str, float] = {
    "person": 1.65,
    "bicycle": 1.15,
    "car": 1.50,
    "motorcycle": 1.20,
    "bus": 3.10,
    "train": 3.50,
    "truck": 2.80,
    "traffic_light": 0.90,
    "stop_sign": 0.75,
    "dog": 0.55,
    "cat": 0.30,
}


def select_torch_device(preferred: str = "auto") -> torch.device:
    """根据配置与硬件环境自动选择 PyTorch 推理设备。"""
    pref = (preferred or "auto").lower()
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TorchObjectDetector:
    """PyTorch 轻量级目标检测器（默认 SSDLite320 MobileNetV3-Large，适合边缘 CPU/GPU 实时运行）。"""

    def __init__(
        self,
        device: str = "auto",
        pretrained: bool = True,
        score_threshold: float = 0.45,
        road_classes_only: bool = True,
        weights_path: str = "",
    ) -> None:
        self.device = select_torch_device(device)
        self.score_threshold = float(score_threshold)
        self.road_classes_only = bool(road_classes_only)
        self._categories: List[str] = []

        if weights_path:
            self.model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self._categories = list(SSDLite320_MobileNet_V3_Large_Weights.DEFAULT.meta.get("categories", []))
        else:
            weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            if weights is not None:
                self._categories = list(weights.meta.get("categories", []))
            try:
                self.model = ssdlite320_mobilenet_v3_large(weights=weights)
            except Exception as exc:
                if pretrained:
                    logger.warning(
                        "下载/加载预训练权重失败（%s），将回退为随机初始化结构（请检查网络或手动放入缓存）。",
                        exc,
                    )
                    self.model = ssdlite320_mobilenet_v3_large(weights=None)
                else:
                    raise

        self.model.to(self.device)
        self.model.eval()
        logger.info(
            "PyTorch 目标检测器已就绪: SSDLite320-MobileNetV3 (device=%s, pretrained=%s, local=%s)",
            self.device,
            pretrained,
            bool(weights_path),
        )

    def _class_name(self, class_id: int) -> str:
        if class_id in COCO_ROAD_CLASSES:
            return COCO_ROAD_CLASSES[class_id]
        if 0 <= class_id < len(self._categories):
            return str(self._categories[class_id])
        return f"cls_{class_id}"

    @staticmethod
    def _estimate_distance_m(label: str, box_h: int, frame_h: int) -> Optional[float]:
        if box_h <= 4 or frame_h <= 0:
            return None
        real_h = APPROX_OBJECT_HEIGHT_M.get(label, 1.50)
        # 假设普通广角镜头等效垂直焦距约 0.95 * frame_h
        focal_px = frame_h * 0.95
        dist = (real_h * focal_px) / float(box_h)
        return round(float(np.clip(dist, 1.0, 120.0)), 1)

    @staticmethod
    def _is_in_ego_path(bbox: Tuple[int, int, int, int], frame_w: int, frame_h: int) -> bool:
        x1, _, x2, y2 = bbox
        cx = 0.5 * (x1 + x2)
        # 越靠近图像底部，自车通道水平范围越宽（透视梯形）
        depth_ratio = np.clip(y2 / max(1.0, float(frame_h)), 0.0, 1.0)
        half_corridor = frame_w * (0.14 + 0.16 * depth_ratio)
        return abs(cx - frame_w * 0.5) <= half_corridor and y2 >= frame_h * 0.35

    @torch.inference_mode()
    def detect(self, image_bgr: np.ndarray) -> List[Detection]:
        """对单帧 BGR 图像执行 PyTorch 目标检测。"""
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(self.device)

        outputs = self.model([tensor])[0]
        boxes = outputs["boxes"].detach().cpu().numpy()
        labels = outputs["labels"].detach().cpu().numpy()
        scores = outputs["scores"].detach().cpu().numpy()

        results: List[Detection] = []
        for box, cls_id, score in zip(boxes, labels, scores):
            score_f = float(score)
            cls_i = int(cls_id)
            if score_f < self.score_threshold:
                continue
            if self.road_classes_only and cls_i not in COCO_ROAD_CLASSES:
                continue

            x1 = int(np.clip(box[0], 0, w - 1))
            y1 = int(np.clip(box[1], 0, h - 1))
            x2 = int(np.clip(box[2], 0, w - 1))
            y2 = int(np.clip(box[3], 0, h - 1))
            if x2 <= x1 or y2 <= y1:
                continue

            label = self._class_name(cls_i)
            dist = self._estimate_distance_m(label, y2 - y1, h)
            in_path = self._is_in_ego_path((x1, y1, x2, y2), w, h)
            results.append(
                Detection(
                    label=label,
                    class_id=cls_i,
                    score=score_f,
                    bbox=(x1, y1, x2, y2),
                    distance_m=dist,
                    in_ego_path=in_path,
                )
            )

        return results
