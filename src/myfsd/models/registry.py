"""开源 PyTorch 自动驾驶预训练模型注册表与一键下载器。"""

from __future__ import annotations

import logging
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OpenModelSpec:
    """开源预训练模型元信息。"""

    key: str
    name: str
    task: str
    dataset: str
    license: str
    size_mb: float
    default_filename: str
    url: str
    description: str


MODEL_REGISTRY: Dict[str, OpenModelSpec] = {
    "twinlitenet": OpenModelSpec(
        key="twinlitenet",
        name="TwinLiteNet (BDD100K)",
        task="可行驶区域分割 + 车道线分割",
        dataset="BDD100K",
        license="MIT",
        size_mb=1.8,
        default_filename="twinlitenet_bdd100k.pt",
        url="https://raw.githubusercontent.com/chequanghuy/TwinLiteNet/main/pretrained/best.pth",
        description="超轻量（~0.4M 参数）PyTorch 双任务道路分割网络，极适合边缘 ARM CPU 与实时本地摄像头推理。",
    ),
    "yolopv2": OpenModelSpec(
        key="yolopv2",
        name="YOLOPv2 (TorchScript .pt)",
        task="交通目标检测 + 可行驶区域分割 + 车道线分割（三合一）",
        dataset="BDD100K",
        license="MIT",
        size_mb=149.1,
        default_filename="yolopv2.pt",
        url="https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt",
        description="官方独立 TorchScript .pt 三合一全景驾驶感知模型（推荐 GPU 或降帧 CPU 使用）。",
    ),
    "ssdlite": OpenModelSpec(
        key="ssdlite",
        name="SSDLite320-MobileNetV3-Large (TorchVision)",
        task="道路目标检测（人/车/公交/卡车/红绿灯/停车标志）",
        dataset="COCO",
        license="BSD-3-Clause",
        size_mb=13.4,
        default_filename="ssdlite320_mobilenet_v3_large.pt",
        url="https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
        description="PyTorch 官方轻量级移动端目标检测权重，可在无网环境下作为本地检测权重直接加载。",
    ),
}


def list_open_models() -> List[OpenModelSpec]:
    """返回所有支持一键下载的开源模型清单。"""
    return list(MODEL_REGISTRY.values())


def download_model(
    model_key: str,
    output_dir: Union[str, Path] = "checkpoints",
    filename: Optional[str] = None,
    force: bool = False,
) -> Path:
    """下载指定的开源 PyTorch 预训练模型权重至本地目录。"""
    key = model_key.strip().lower()
    if key not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"未知的模型名称 '{model_key}'，当前支持: {available}")

    spec = MODEL_REGISTRY[key]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_path = out_dir / (filename or spec.default_filename)

    if target_path.exists() and target_path.stat().st_size > 0 and not force:
        logger.info("模型文件已存在，跳过重复下载: %s (%.2f MB)", target_path, target_path.stat().st_size / 1e6)
        return target_path

    # 优先复用 PyTorch Hub 本地缓存，避免重复联网下载
    url_basename = spec.url.rsplit("/", 1)[-1]
    torch_cache_file = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / url_basename
    if not force and torch_cache_file.exists() and torch_cache_file.stat().st_size > 0:
        shutil.copy2(str(torch_cache_file), str(target_path))
        logger.info(
            "已从 PyTorch 本地缓存复用模型权重: %s -> %s (%.2f MB)",
            torch_cache_file,
            target_path,
            target_path.stat().st_size / 1e6,
        )
        return target_path

    tmp_path = target_path.with_suffix(target_path.suffix + ".part")
    logger.info("正在下载开源模型 [%s] (%s, 约 %.1f MB)...", spec.name, spec.license, spec.size_mb)
    logger.info("来源: %s", spec.url)

    req = urllib.request.Request(spec.url, headers={"User-Agent": "MyFSD-Downloader/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out_fh:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            chunk_size = 1024 * 256
            last_pct = -10
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_fh.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_pct + 20 or pct == 100:
                        last_pct = pct
                        logger.info("下载进度: %d%% (%.2f / %.2f MB)", pct, downloaded / 1e6, total / 1e6)
        shutil.move(str(tmp_path), str(target_path))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    logger.info("下载完成: %s (%.2f MB)", target_path, target_path.stat().st_size / 1e6)
    return target_path
