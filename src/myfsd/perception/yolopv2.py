"""
YOLOPv2 TorchScript (.pt) 三合一全景驾驶感知推理封装（MIT License）。
单个官方 yolopv2.pt 同时输出：交通目标检测 + 可行驶区域分割 + 车道线分割。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple, Union

import cv2
import numpy as np
import torch
from torchvision.ops import nms

from myfsd.types import Detection

from .detector import TorchObjectDetector

logger = logging.getLogger(__name__)


def _letterbox(
    image: np.ndarray, new_shape: int = 640, stride: int = 32
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    h, w = image.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    dw = (new_shape - new_w) % stride
    dh = (new_shape - new_h) % stride
    pad_w = dw // 2
    pad_h = dh // 2

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = pad_h, dh - pad_h
    left, right = pad_w, dw - pad_w
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, scale, (pad_w, pad_h)


def _split_for_trace_model(pred: List[torch.Tensor], anchor_grid: List[torch.Tensor]) -> torch.Tensor:
    z = []
    strides = [8, 16, 32]
    for i in range(3):
        bs, _, ny, nx = pred[i].shape
        p = pred[i].view(bs, 3, 85, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
        y = p.sigmoid()
        yv, xv = torch.meshgrid(
            torch.arange(ny, device=p.device),
            torch.arange(nx, device=p.device),
            indexing="ij",
        )
        grid = torch.stack((xv, yv), 2).view((1, 1, ny, nx, 2)).float()
        y[..., 0:2] = (y[..., 0:2] * 2.0 - 0.5 + grid) * strides[i]
        y[..., 2:4] = (y[..., 2:4] * 2.0) ** 2 * anchor_grid[i].to(p.device)
        z.append(y.view(bs, -1, 85))
    return torch.cat(z, 1)


class YOLOPv2Inference:
    """加载官方 TorchScript `yolopv2.pt` 执行单次前向三任务推理。"""

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: torch.device,
        img_size: int = 640,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> None:
        self.device = device
        self.img_size = int(img_size)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"未找到 YOLOPv2 权重文件: {self.checkpoint_path}（可运行 `myfsd download yolopv2` 一键下载）"
            )

        self.model = torch.jit.load(str(self.checkpoint_path), map_location=self.device)
        self.model = self.model.to(self.device)
        self.model.eval()
        logger.info("已加载开源 TorchScript YOLOPv2: %s (device=%s)", self.checkpoint_path, self.device)

    @torch.inference_mode()
    def predict(self, image_bgr: np.ndarray) -> Tuple[List[Detection], np.ndarray, np.ndarray]:
        orig_h, orig_w = image_bgr.shape[:2]
        padded, scale, (pad_w, pad_h) = _letterbox(image_bgr, new_shape=self.img_size)
        inp_h, inp_w = padded.shape[:2]

        rgb = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
        tensor = torch.from_numpy(rgb).unsqueeze(0).to(self.device, dtype=torch.float32).div_(255.0)

        (pred_raw, anchor_grid), seg, ll = self.model(tensor)
        pred = _split_for_trace_model(pred_raw, anchor_grid)[0]

        # 过滤低置信度框
        obj_conf = pred[:, 4]
        cls_conf, cls_ids = pred[:, 5:].max(dim=1)
        scores = obj_conf * cls_conf
        keep = scores >= self.conf_threshold

        detections: List[Detection] = []
        if keep.any():
            filt = pred[keep]
            filt_scores = scores[keep]
            filt_cls = cls_ids[keep]

            # xywh -> xyxy
            boxes = torch.empty((filt.shape[0], 4), device=filt.device)
            boxes[:, 0] = filt[:, 0] - filt[:, 2] * 0.5
            boxes[:, 1] = filt[:, 1] - filt[:, 3] * 0.5
            boxes[:, 2] = filt[:, 0] + filt[:, 2] * 0.5
            boxes[:, 3] = filt[:, 1] + filt[:, 3] * 0.5

            nms_idx = nms(boxes, filt_scores, self.iou_threshold)
            boxes_np = boxes[nms_idx].cpu().numpy()
            scores_np = filt_scores[nms_idx].cpu().numpy()
            cls_np = filt_cls[nms_idx].cpu().numpy()

            for box, sc, cid in zip(boxes_np, scores_np, cls_np):
                x1 = int(np.clip((box[0] - pad_w) / scale, 0, orig_w - 1))
                y1 = int(np.clip((box[1] - pad_h) / scale, 0, orig_h - 1))
                x2 = int(np.clip((box[2] - pad_w) / scale, 0, orig_w - 1))
                y2 = int(np.clip((box[3] - pad_h) / scale, 0, orig_h - 1))
                if x2 <= x1 or y2 <= y1:
                    continue
                label = "car"
                dist = TorchObjectDetector._estimate_distance_m(label, y2 - y1, orig_h)
                in_path = TorchObjectDetector._is_in_ego_path((x1, y1, x2, y2), orig_w, orig_h)
                detections.append(
                    Detection(
                        label=label,
                        class_id=int(cid),
                        score=float(sc),
                        bbox=(x1, y1, x2, y2),
                        distance_m=dist,
                        in_ego_path=in_path,
                    )
                )

        # 解析可行驶区域与车道线掩膜并裁剪去 padding
        da_full = seg[:, :, pad_h : inp_h - pad_h, pad_w : inp_w - pad_w]
        da_bin = da_full.argmax(dim=1)[0].byte().cpu().numpy()
        da_mask = cv2.resize(da_bin, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST).astype(np.float32)

        ll_full = ll[:, :, pad_h : inp_h - pad_h, pad_w : inp_w - pad_w]
        ll_bin = (ll_full[0, 0] > 0.5).byte().cpu().numpy()
        ll_mask = cv2.resize(ll_bin, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST).astype(np.float32)

        return detections, da_mask, ll_mask
