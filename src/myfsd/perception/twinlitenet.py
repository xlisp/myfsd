"""
TwinLiteNet (MIT License, Copyright (c) 2023 Chế Quang Huy)
基于 BDD100K 预训练的超轻量 PyTorch 双任务道路感知网络：同时输出可行驶区域分割与车道线分割。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class PAM_Module(nn.Module):
    """空间位置注意力模块（Position Attention Module）。"""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.chanel_in = in_dim
        self.query_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        proj_query = self.query_conv(x).view(b, -1, w * h).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(b, -1, w * h)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(b, -1, w * h)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1)).view(b, c, h, w)
        return self.gamma * out + x


class CAM_Module(nn.Module):
    """通道注意力模块（Channel Attention Module）。"""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.chanel_in = in_dim
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        proj_query = x.view(b, c, -1)
        proj_key = x.view(b, c, -1).permute(0, 2, 1)
        energy = torch.bmm(proj_query, proj_key)
        energy_new = torch.max(energy, -1, keepdim=True)[0].expand_as(energy) - energy
        attention = self.softmax(energy_new)
        proj_value = x.view(b, c, -1)
        out = torch.bmm(attention, proj_value).view(b, c, h, w)
        return self.gamma * out + x


class UPx2(nn.Module):
    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.deconv = nn.ConvTranspose2d(n_in, n_out, 2, stride=2, padding=0, output_padding=0, bias=False)
        self.bn = nn.BatchNorm2d(n_out, eps=1e-3)
        self.act = nn.PReLU(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.deconv(x)))


class CBR(nn.Module):
    def __init__(self, n_in: int, n_out: int, k_size: int, stride: int = 1) -> None:
        super().__init__()
        padding = int((k_size - 1) / 2)
        self.conv = nn.Conv2d(n_in, n_out, (k_size, k_size), stride=stride, padding=(padding, padding), bias=False)
        self.bn = nn.BatchNorm2d(n_out, eps=1e-3)
        self.act = nn.PReLU(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class C(nn.Module):
    def __init__(self, n_in: int, n_out: int, k_size: int, stride: int = 1) -> None:
        super().__init__()
        padding = int((k_size - 1) / 2)
        self.conv = nn.Conv2d(n_in, n_out, (k_size, k_size), stride=stride, padding=(padding, padding), bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class CDilated(nn.Module):
    def __init__(self, n_in: int, n_out: int, k_size: int, stride: int = 1, d: int = 1) -> None:
        super().__init__()
        padding = int((k_size - 1) / 2) * d
        self.conv = nn.Conv2d(
            n_in, n_out, (k_size, k_size), stride=stride, padding=(padding, padding), bias=False, dilation=d
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class BR(nn.Module):
    def __init__(self, n_out: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(n_out, eps=1e-3)
        self.act = nn.PReLU(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(x))


class DownSamplerB(nn.Module):
    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        n = int(n_out / 5)
        n1 = n_out - 4 * n
        self.c1 = C(n_in, n, 3, 2)
        self.d1 = CDilated(n, n1, 3, 1, 1)
        self.d2 = CDilated(n, n, 3, 1, 2)
        self.d4 = CDilated(n, n, 3, 1, 4)
        self.d8 = CDilated(n, n, 3, 1, 8)
        self.d16 = CDilated(n, n, 3, 1, 16)
        self.bn = nn.BatchNorm2d(n_out, eps=1e-3)
        self.act = nn.PReLU(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out1 = self.c1(x)
        d1 = self.d1(out1)
        d2 = self.d2(out1)
        d4 = self.d4(out1)
        d8 = self.d8(out1)
        d16 = self.d16(out1)

        add1 = d2
        add2 = add1 + d4
        add3 = add2 + d8
        add4 = add3 + d16
        combine = torch.cat([d1, add1, add2, add3, add4], 1)
        return self.act(self.bn(combine))


class DilatedParllelResidualBlockB(nn.Module):
    def __init__(self, n_in: int, n_out: int, add: bool = True) -> None:
        super().__init__()
        n = max(int(n_out / 5), 1)
        n1 = max(n_out - 4 * n, 1)
        self.c1 = C(n_in, n, 1, 1)
        self.d1 = CDilated(n, n1, 3, 1, 1)
        self.d2 = CDilated(n, n, 3, 1, 2)
        self.d4 = CDilated(n, n, 3, 1, 4)
        self.d8 = CDilated(n, n, 3, 1, 8)
        self.d16 = CDilated(n, n, 3, 1, 16)
        self.bn = BR(n_out)
        self.add = add

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out1 = self.c1(x)
        d1 = self.d1(out1)
        d2 = self.d2(out1)
        d4 = self.d4(out1)
        d8 = self.d8(out1)
        d16 = self.d16(out1)

        add1 = d2
        add2 = add1 + d4
        add3 = add2 + d8
        add4 = add3 + d16
        combine = torch.cat([d1, add1, add2, add3, add4], 1)
        if self.add:
            combine = x + combine
        return self.bn(combine)


class InputProjectionA(nn.Module):
    def __init__(self, sampling_times: int) -> None:
        super().__init__()
        self.pool = nn.ModuleList([nn.AvgPool2d(3, stride=2, padding=1) for _ in range(sampling_times)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for pool in self.pool:
            x = pool(x)
        return x


class ESPNet_Encoder(nn.Module):
    def __init__(self, p: int = 5, q: int = 3) -> None:
        super().__init__()
        self.level1 = CBR(3, 16, 3, 2)
        self.sample1 = InputProjectionA(1)
        self.sample2 = InputProjectionA(2)

        self.b1 = CBR(16 + 3, 19, 3)
        self.level2_0 = DownSamplerB(16 + 3, 64)
        self.level2 = nn.ModuleList([DilatedParllelResidualBlockB(64, 64) for _ in range(p)])
        self.b2 = CBR(128 + 3, 131, 3)

        self.level3_0 = DownSamplerB(128 + 3, 128)
        self.level3 = nn.ModuleList([DilatedParllelResidualBlockB(128, 128) for _ in range(q)])
        self.b3 = CBR(256, 32, 3)
        self.sa = PAM_Module(32)
        self.sc = CAM_Module(32)
        self.conv_sa = CBR(32, 32, 3)
        self.conv_sc = CBR(32, 32, 3)
        self.classifier = CBR(32, 32, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out0 = self.level1(x)
        inp1 = self.sample1(x)
        inp2 = self.sample2(x)

        out0_cat = self.b1(torch.cat([out0, inp1], 1))
        out1_0 = self.level2_0(out0_cat)
        out1 = out1_0
        for layer in self.level2:
            out1 = layer(out1)

        out1_cat = self.b2(torch.cat([out1, out1_0, inp2], 1))
        out2_0 = self.level3_0(out1_cat)
        out2 = out2_0
        for layer in self.level3:
            out2 = layer(out2)

        out2_cat = self.b3(torch.cat([out2_0, out2], 1))
        out_sa = self.conv_sa(self.sa(out2_cat))
        out_sc = self.conv_sc(self.sc(out2_cat))
        return self.classifier(out_sa + out_sc)


class TwinLiteNet(nn.Module):
    """TwinLiteNet 双分支解码器：输出 (drivable_area_logits, lane_line_logits)。"""

    def __init__(self, p: int = 2, q: int = 3) -> None:
        super().__init__()
        self.encoder = ESPNet_Encoder(p, q)

        self.up_1_1 = UPx2(32, 16)
        self.up_2_1 = UPx2(16, 8)
        self.up_1_2 = UPx2(32, 16)
        self.up_2_2 = UPx2(16, 8)

        self.classifier_1 = UPx2(8, 2)
        self.classifier_2 = UPx2(8, 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(x)
        da = self.classifier_1(self.up_2_1(self.up_1_1(feat)))
        ll = self.classifier_2(self.up_2_2(self.up_1_2(feat)))
        return da, ll


def estimate_offset_from_drivable_mask(
    drivable_mask: np.ndarray,
) -> Tuple[float, float, float]:
    """
    根据可行驶区域二值/概率掩膜计算前瞻区域道路中心与横向偏移量。
    返回: (lane_center_x, lateral_offset_norm, confidence)
    """
    h, w = drivable_mask.shape[:2]
    y_start, y_end = int(h * 0.58), int(h * 0.88)
    band = drivable_mask[y_start:y_end, :] > 0.5
    area_ratio = float(band.mean()) if band.size > 0 else 0.0
    if area_ratio < 0.03:
        return w * 0.5, 0.0, 0.0

    _, xs = np.where(band)
    center_x = float(xs.mean())
    offset = float(np.clip((center_x - w * 0.5) / (w * 0.35), -1.0, 1.0))
    confidence = float(np.clip(area_ratio * 2.5, 0.3, 1.0))
    return center_x, offset, confidence


class TwinLiteNetInference:
    """TwinLiteNet 推理封装：加载官方 BDD100K 权重并实时输出可行驶区域与车道线掩膜。"""

    INPUT_WIDTH = 640
    INPUT_HEIGHT = 360

    def __init__(self, checkpoint_path: Union[str, Path], device: torch.device) -> None:
        self.device = device
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"未找到 TwinLiteNet 权重文件: {self.checkpoint_path}（可运行 `myfsd download twinlitenet` 一键下载）"
            )

        self.model = TwinLiteNet().to(self.device)
        raw_state = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        if isinstance(raw_state, dict) and "state_dict" in raw_state:
            raw_state = raw_state["state_dict"]
        # 兼容 DataParallel 保存的 "module." 前缀
        cleaned_state = {
            (k[7:] if k.startswith("module.") else k): v for k, v in raw_state.items()
        }
        self.model.load_state_dict(cleaned_state, strict=True)
        self.model.eval()
        logger.info("已加载开源 PyTorch TwinLiteNet (BDD100K): %s (device=%s)", self.checkpoint_path, self.device)

    @torch.inference_mode()
    def predict(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """返回与原图同尺寸的 (drivable_mask, lane_mask)，float32 取值 {0.0, 1.0}。"""
        orig_h, orig_w = image_bgr.shape[:2]
        resized = cv2.resize(image_bgr, (self.INPUT_WIDTH, self.INPUT_HEIGHT), interpolation=cv2.INTER_LINEAR)
        rgb = np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1))
        tensor = torch.from_numpy(rgb).unsqueeze(0).to(self.device, dtype=torch.float32).div_(255.0)

        da_logits, ll_logits = self.model(tensor)
        da_bin = da_logits.argmax(dim=1)[0].byte().cpu().numpy()
        ll_bin = ll_logits.argmax(dim=1)[0].byte().cpu().numpy()

        da_mask = cv2.resize(da_bin, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        ll_mask = cv2.resize(ll_bin, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        return da_mask, ll_mask
