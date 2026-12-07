"""PyTorch FSDNet 端到端驾驶模型训练管线。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple, Union

import torch
from torch.utils.data import DataLoader, random_split

from myfsd.perception.detector import select_torch_device
from myfsd.perception.fsdnet import FSDMultiTaskLoss, FSDNet

from .dataset import DrivingDataset

logger = logging.getLogger(__name__)


def train_fsdnet(
    data_dir: Union[str, Path],
    output_checkpoint: Union[str, Path] = "checkpoints/fsdnet.pt",
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: str = "auto",
    input_size: Tuple[int, int] = (160, 320),
    val_ratio: float = 0.2,
) -> Dict[str, float]:
    """训练 PyTorch FSDNet 并保存最优权重。"""
    torch_device = select_torch_device(device)
    full_dataset = DrivingDataset(data_dir, input_size=input_size, augment=False)
    total_len = len(full_dataset)

    if total_len >= 5 and val_ratio > 0:
        val_len = max(1, int(total_len * val_ratio))
        train_len = total_len - val_len
        train_subset, val_subset = random_split(
            full_dataset,
            [train_len, val_len],
            generator=torch.Generator().manual_seed(42),
        )
        # 为训练集单独启用数据增强
        train_ds_aug = DrivingDataset(data_dir, input_size=input_size, augment=True)
        train_ds = torch.utils.data.Subset(train_ds_aug, train_subset.indices)
        val_ds = val_subset
    else:
        train_ds = DrivingDataset(data_dir, input_size=input_size, augment=True)
        val_ds = None

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True, num_workers=0)
    val_loader = (
        DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False, num_workers=0)
        if val_ds is not None
        else None
    )

    model = FSDNet(input_size=input_size).to(torch_device)
    criterion = FSDMultiTaskLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    out_path = Path(output_checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    last_train_loss = 0.0
    last_val_loss = 0.0

    logger.info(
        "开始训练 PyTorch FSDNet: samples=%d, epochs=%d, batch_size=%d, device=%s",
        total_len,
        epochs,
        batch_size,
        torch_device,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for batch in train_loader:
            images = batch["image"].to(torch_device)
            targets = batch["policy"].to(torch_device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss, _ = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        last_train_loss = running_loss / max(1, steps)

        if val_loader is not None:
            model.eval()
            val_running = 0.0
            val_steps = 0
            with torch.inference_mode():
                for batch in val_loader:
                    images = batch["image"].to(torch_device)
                    targets = batch["policy"].to(torch_device)
                    outputs = model(images)
                    vloss, _ = criterion(outputs, targets)
                    val_running += float(vloss.item())
                    val_steps += 1
            last_val_loss = val_running / max(1, val_steps)
            monitor_loss = last_val_loss
        else:
            last_val_loss = last_train_loss
            monitor_loss = last_train_loss

        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f | lr=%.6f",
            epoch,
            epochs,
            last_train_loss,
            last_val_loss,
            scheduler.get_last_lr()[0],
        )

        if monitor_loss <= best_loss:
            best_loss = monitor_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_size": input_size,
                    "epoch": epoch,
                    "best_loss": best_loss,
                },
                out_path,
            )

    logger.info("训练完成，最优模型权重已保存至: %s (best_loss=%.4f)", out_path, best_loss)
    return {
        "best_loss": best_loss,
        "train_loss": last_train_loss,
        "val_loss": last_val_loss,
    }
