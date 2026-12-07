"""PyTorch 端到端多任务驾驶网络 FSDNet（共享视觉编码器 + 驾驶策略头 + 可行驶区域分割头）。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from myfsd.types import PolicyPrediction

logger = logging.getLogger(__name__)


class ConvBNAct(nn.Module):
    """标准轻量级卷积块：Conv2d + BatchNorm2d + SiLU。"""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FSDNet(nn.Module):
    """
    轻量级 PyTorch 多任务端到端自动驾驶网络：
    - 输入: (B, 3, H, W)，默认 160x320 RGB 归一化张量
    - 输出1 (policy): (B, 3) -> [steering_norm ∈ [-1, 1], throttle ∈ [0, 1], brake ∈ [0, 1]]
    - 输出2 (drivable_logits): (B, 1, H/4, W/4) -> 可行驶区域语义分割 logits
    """

    def __init__(self, input_size: Tuple[int, int] = (160, 320)) -> None:
        super().__init__()
        self.input_size = input_size  # (H, W)

        # 共享主干编码器（轻量化设计，适合在 ARM CPU / 边缘 GPU 上实时推理）
        self.stage1 = nn.Sequential(
            ConvBNAct(3, 24, kernel_size=5, stride=2),  # 1/2
            ConvBNAct(24, 32, kernel_size=3, stride=2),  # 1/4
        )
        self.stage2 = nn.Sequential(
            ConvBNAct(32, 48, kernel_size=3, stride=2),  # 1/8
            ConvBNAct(48, 64, kernel_size=3, stride=1),
        )
        self.stage3 = nn.Sequential(
            ConvBNAct(64, 96, kernel_size=3, stride=2),  # 1/16
            ConvBNAct(96, 128, kernel_size=3, stride=1),
        )

        # 驾驶策略头（端到端横向转向 + 纵向油门/刹车）
        self.policy_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(64, 3),
        )

        # 轻量级可行驶区域分割解码头（FPN 风格多尺度融合至 1/4 分辨率）
        self.lat_s3 = nn.Conv2d(128, 32, kernel_size=1)
        self.lat_s2 = nn.Conv2d(64, 32, kernel_size=1)
        self.lat_s1 = nn.Conv2d(32, 32, kernel_size=1)
        self.seg_head = nn.Sequential(
            ConvBNAct(32, 32, kernel_size=3, stride=1),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f1 = self.stage1(x)  # 1/4
        f2 = self.stage2(f1)  # 1/8
        f3 = self.stage3(f2)  # 1/16

        raw_policy = self.policy_head(f3)
        steering = torch.tanh(raw_policy[:, 0:1])
        throttle = torch.sigmoid(raw_policy[:, 1:2])
        brake = torch.sigmoid(raw_policy[:, 2:3])
        policy = torch.cat([steering, throttle, brake], dim=1)

        p3 = F.interpolate(self.lat_s3(f3), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        p2 = p3 + self.lat_s2(f2)
        p2_up = F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        p1 = p2_up + self.lat_s1(f1)
        drivable_logits = self.seg_head(p1)

        return {
            "policy": policy,
            "drivable_logits": drivable_logits,
        }


class FSDMultiTaskLoss(nn.Module):
    """FSDNet 多任务联合损失函数（转向权重更高，可选融合可行驶区域分割损失）。"""

    def __init__(self, steer_weight: float = 2.0, seg_weight: float = 0.5) -> None:
        super().__init__()
        self.steer_weight = float(steer_weight)
        self.seg_weight = float(seg_weight)
        self.smooth_l1 = nn.SmoothL1Loss()
        self.bce_logits = nn.BCEWithLogitsLoss()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target_policy: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_policy = outputs["policy"]
        steer_loss = self.smooth_l1(pred_policy[:, 0], target_policy[:, 0])
        long_loss = self.smooth_l1(pred_policy[:, 1:], target_policy[:, 1:])
        total = self.steer_weight * steer_loss + long_loss

        metrics = {
            "steer_loss": float(steer_loss.detach().item()),
            "long_loss": float(long_loss.detach().item()),
            "seg_loss": 0.0,
        }

        if target_mask is not None:
            logits = outputs["drivable_logits"]
            if target_mask.shape[-2:] != logits.shape[-2:]:
                target_mask = F.interpolate(target_mask, size=logits.shape[-2:], mode="nearest")
            seg_loss = self.bce_logits(logits, target_mask)
            total = total + self.seg_weight * seg_loss
            metrics["seg_loss"] = float(seg_loss.detach().item())

        metrics["total_loss"] = float(total.detach().item())
        return total, metrics


def preprocess_for_fsdnet(image_bgr: np.ndarray, input_size: Tuple[int, int] = (160, 320)) -> torch.Tensor:
    """将 BGR 图像裁剪下半视野并缩放为 FSDNet 输入张量 (1, 3, H, W)。"""
    h, _ = image_bgr.shape[:2]
    # 截取道路视野（去掉顶部 20% 无关天空区域）
    crop = image_bgr[int(h * 0.2) :, :]
    resized = cv2.resize(crop, (input_size[1], input_size[0]), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (rgb - mean) / std
    tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0)
    return tensor


class FSDNetInference:
    """FSDNet 推理封装器，支持权重加载与实时单帧预测。"""

    def __init__(self, checkpoint_path: Union[str, Path], device: torch.device) -> None:
        self.device = device
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"未找到 FSDNet 权重文件: {self.checkpoint_path}")

        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        input_size = tuple(ckpt.get("input_size", (160, 320))) if isinstance(ckpt, dict) else (160, 320)
        self.model = FSDNet(input_size=input_size).to(self.device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state_dict)
        self.model.eval()
        logger.info("已加载 PyTorch FSDNet 策略权重: %s (device=%s)", self.checkpoint_path, self.device)

    @torch.inference_mode()
    def predict(self, image_bgr: np.ndarray) -> PolicyPrediction:
        tensor = preprocess_for_fsdnet(image_bgr, self.model.input_size).to(self.device)
        out = self.model(tensor)
        policy = out["policy"][0].detach().cpu().numpy()
        mask_prob = torch.sigmoid(out["drivable_logits"][0, 0]).detach().cpu().numpy()
        return PolicyPrediction(
            steering_norm=float(policy[0]),
            throttle=float(policy[1]),
            brake=float(policy[2]),
            drivable_mask=mask_prob,
        )
