"""开源 PyTorch 自动驾驶预训练模型下载与注册表。"""

from .registry import MODEL_REGISTRY, OpenModelSpec, download_model, list_open_models

__all__ = ["MODEL_REGISTRY", "OpenModelSpec", "download_model", "list_open_models"]
