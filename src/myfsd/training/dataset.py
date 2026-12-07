"""PyTorch 驾驶行为数据集加载器（支持数据增强：水平翻转同步取反转向角、亮度抖动）。"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from myfsd.perception.fsdnet import preprocess_for_fsdnet


class DrivingDataset(Dataset):
    """
    从指定目录读取 labels.csv 及对应图片：
    CSV 列格式: image_path,steering,throttle,brake
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        input_size: Tuple[int, int] = (160, 320),
        augment: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.input_size = input_size
        self.augment = augment
        self.samples: List[Tuple[Path, float, float, float]] = []

        csv_path = self.data_dir / "labels.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"未找到标注文件: {csv_path}")

        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                img_path = self.data_dir / row["image_path"]
                if not img_path.exists():
                    continue
                steer = float(row["steering"])
                throttle = float(row["throttle"])
                brake = float(row["brake"])
                self.samples.append((img_path, steer, throttle, brake))

        if not self.samples:
            raise ValueError(f"数据集为空，未在 {self.data_dir} 中找到有效图像样本。")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path, steer, throttle, brake = self.samples[idx]
        image = cv2.imread(str(img_path))
        if image is None:
            raise RuntimeError(f"读取图像失败: {img_path}")

        if self.augment:
            # 50% 概率水平翻转并同步取反转向角
            if random.random() < 0.5:
                image = cv2.flip(image, 1)
                steer = -steer
            # 轻度亮度/对比度扰动以增强光照鲁棒性
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-12.0, 12.0)
            image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        tensor = preprocess_for_fsdnet(image, self.input_size).squeeze(0)
        target = torch.tensor([steer, throttle, brake], dtype=torch.float32)
        return {"image": tensor, "policy": target}
