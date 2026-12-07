"""本地摄像头采集模块。"""

from .capture import (
    BaseCamera,
    LibcameraCapture,
    OpenCVCapture,
    SyntheticRoadCamera,
    create_camera,
    list_available_cameras,
)

__all__ = [
    "BaseCamera",
    "LibcameraCapture",
    "OpenCVCapture",
    "SyntheticRoadCamera",
    "create_camera",
    "list_available_cameras",
]
