"""YAML 配置管理。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Union

import yaml


@dataclass
class CameraConfig:
    backend: str = "auto"  # auto | libcamera | opencv | synthetic
    source: Union[int, str] = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    rotate: int = 0
    warmup_frames: int = 8


@dataclass
class PerceptionConfig:
    device: str = "auto"  # auto | cpu | cuda | mps
    detector_enabled: bool = True
    detector_pretrained: bool = True
    detector_weights: str = ""  # 可选：本地 SSDLite .pt/.pth 权重路径
    score_threshold: float = 0.45
    road_classes_only: bool = True
    fsdnet_checkpoint: str = ""
    twinlitenet_checkpoint: str = ""  # 可选：开源 TwinLiteNet BDD100K 权重路径（可行驶区域+车道线）
    yolopv2_checkpoint: str = ""  # 可选：开源 YOLOPv2 TorchScript .pt 路径（三合一全景感知）
    detect_every_n_frames: int = 1


@dataclass
class PlannerConfig:
    cruise_speed_kmh: float = 40.0
    safe_distance_m: float = 12.0
    emergency_distance_m: float = 5.0
    steering_smoothing: float = 0.35


@dataclass
class ControlConfig:
    kp: float = 0.85
    ki: float = 0.02
    kd: float = 0.15
    max_steer_deg: float = 35.0


@dataclass
class RuntimeConfig:
    display: str = "web"  # web | headless | window
    web_host: str = "0.0.0.0"
    web_port: int = 8080
    save_video: str = ""
    max_frames: int = 0
    log_interval_frames: int = 30


@dataclass
class MyFSDConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge_dataclass(instance: Any, overrides: Dict[str, Any]) -> None:
    for key, value in overrides.items():
        if hasattr(instance, key) and value is not None:
            setattr(instance, key, value)


def load_config(path: Union[str, Path, None] = None) -> MyFSDConfig:
    """从 YAML 文件加载配置；未传路径时返回默认配置。"""
    cfg = MyFSDConfig()
    if path is None:
        return cfg

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"配置文件格式无效（根节点必须为映射）: {config_path}")

    for section_name, section_obj in (
        ("camera", cfg.camera),
        ("perception", cfg.perception),
        ("planner", cfg.planner),
        ("control", cfg.control),
        ("runtime", cfg.runtime),
    ):
        section_data = raw.get(section_name)
        if isinstance(section_data, dict):
            _merge_dataclass(section_obj, section_data)

    return cfg
