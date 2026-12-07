"""本地摄像头数据采集器：录制道路画面并自动生成伪标注或手动占位 labels.csv。"""

from __future__ import annotations

import csv
import logging
import time
from pathlib import Path
from typing import Union

import cv2

from myfsd.camera import create_camera
from myfsd.config import MyFSDConfig
from myfsd.perception import PerceptionPipeline
from myfsd.planning import DrivingPlanner

logger = logging.getLogger(__name__)


def record_dataset(
    cfg: MyFSDConfig,
    output_dir: Union[str, Path],
    num_frames: int = 200,
    auto_label: bool = True,
) -> Path:
    """
    使用本地摄像头录制训练数据集：
    - 图像保存至 <output_dir>/frames/frame_000001.jpg
    - 标签写入 <output_dir>/labels.csv（开启 auto_label 时使用感知+规划输出作为初始伪标签）
    """
    out = Path(output_dir)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out / "labels.csv"

    pipeline = PerceptionPipeline(cfg.perception) if auto_label else None
    planner = DrivingPlanner(cfg.planner, cfg.control) if auto_label else None

    saved = 0
    last_ts = time.perf_counter()

    with create_camera(cfg.camera) as cam, csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_path", "steering", "throttle", "brake", "timestamp"])

        logger.info("开始录制数据集，目标帧数: %d，输出目录: %s", num_frames, out)
        while saved < num_frames:
            pkt = cam.read()
            if pkt is None:
                logger.warning("摄像头流提前结束，共采集 %d 帧。", saved)
                break

            now = time.perf_counter()
            dt = max(1e-3, now - last_ts)
            last_ts = now

            if auto_label and pipeline is not None and planner is not None:
                perc = pipeline.process(pkt.image_bgr)
                cmd = planner.plan(perc, dt=dt)
                steer, throttle, brake = cmd.steering_norm, cmd.throttle, cmd.brake
            else:
                steer, throttle, brake = 0.0, 0.5, 0.0

            saved += 1
            rel_name = f"frames/frame_{saved:06d}.jpg"
            cv2.imwrite(str(out / rel_name), pkt.image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            writer.writerow([rel_name, f"{steer:.5f}", f"{throttle:.5f}", f"{brake:.5f}", f"{pkt.timestamp:.3f}"])

            if saved % 25 == 0 or saved == num_frames:
                logger.info("已采集 %d / %d 帧", saved, num_frames)

    logger.info("数据采集完成: %s（共 %d 帧）", out, saved)
    return out
