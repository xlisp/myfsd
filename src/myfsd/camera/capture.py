"""多后端本地摄像头采集实现（支持 libcamera / OpenCV V4L2 / 视频文件 / 合成道路流）。"""

from __future__ import annotations

import logging
import math
import mmap
import selectors
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from myfsd.config import CameraConfig
from myfsd.types import FramePacket

logger = logging.getLogger(__name__)

_SYSTEM_DIST_PACKAGES = "/usr/lib/python3/dist-packages"


def _import_libcamera() -> Optional[Any]:
    """尝试导入系统级 libcamera Python 绑定（兼容虚拟环境）。"""
    try:
        import libcamera  # type: ignore

        return libcamera
    except ImportError:
        if Path(_SYSTEM_DIST_PACKAGES).exists() and _SYSTEM_DIST_PACKAGES not in sys.path:
            sys.path.append(_SYSTEM_DIST_PACKAGES)
            try:
                import libcamera  # type: ignore

                return libcamera
            except ImportError:
                return None
        return None


def _apply_rotation(frame: np.ndarray, rotate: int) -> np.ndarray:
    rotate = int(rotate) % 360
    if rotate == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotate == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotate == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


class BaseCamera(ABC):
    """摄像头统一抽象基类。"""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._frame_id = 0
        self._opened = False

    @property
    @abstractmethod
    def source_name(self) -> str:
        """返回可读的摄像头来源标识。"""

    @abstractmethod
    def open(self) -> None:
        """打开摄像头并初始化流。"""

    @abstractmethod
    def read(self) -> Optional[FramePacket]:
        """读取一帧图像，失败或流结束时返回 None。"""

    @abstractmethod
    def close(self) -> None:
        """停止采集并释放底层资源。"""

    def __enter__(self) -> "BaseCamera":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class LibcameraCapture(BaseCamera):
    """基于 libcamera 的本地嵌入式摄像头采集后端（适配 Qualcomm/Raspberry Pi 等 Linux 设备）。"""

    def __init__(self, config: CameraConfig) -> None:
        super().__init__(config)
        self._lc: Any = None
        self._cm: Any = None
        self._cam: Any = None
        self._stream: Any = None
        self._allocator: Any = None
        self._selector: Optional[selectors.BaseSelector] = None
        self._mmaps: Dict[int, mmap.mmap] = {}
        self._width = config.width
        self._height = config.height
        self._stride = config.width * 4
        self._pixel_format = "XRGB8888"
        self._cam_id = ""
        self._pending_requests: List[Any] = []

    @property
    def source_name(self) -> str:
        return f"libcamera:{self.config.source} ({self._cam_id})"

    def open(self) -> None:
        if self._opened:
            return
        lc = _import_libcamera()
        if lc is None:
            raise RuntimeError("未找到 libcamera Python 绑定，请改用 opencv 后端或安装 python3-libcamera。")

        self._lc = lc
        self._cm = lc.CameraManager.singleton()
        cameras = self._cm.cameras
        if not cameras:
            raise RuntimeError("libcamera 未检测到任何可用本地摄像头。")

        if isinstance(self.config.source, int):
            if self.config.source < 0 or self.config.source >= len(cameras):
                raise RuntimeError(
                    f"摄像头索引 {self.config.source} 越界，当前共检测到 {len(cameras)} 个 libcamera 摄像头。"
                )
            self._cam = cameras[self.config.source]
        else:
            matches = [c for c in cameras if str(self.config.source) in c.id]
            if not matches:
                raise RuntimeError(f"未找到匹配的 libcamera 摄像头: {self.config.source}")
            self._cam = matches[0]

        self._cam_id = self._cam.id
        self._cam.acquire()

        cam_config = self._cam.generate_configuration([lc.StreamRole.Viewfinder])
        stream_cfg = cam_config.at(0)

        supported = [str(fmt) for fmt in stream_cfg.formats.pixel_formats]
        preferred_formats = ["BGR888", "RGB888", "XRGB8888", "ARGB8888", "XBGR8888", "ABGR8888"]
        chosen_fmt = next((f for f in preferred_formats if f in supported), None)
        if chosen_fmt is not None:
            stream_cfg.pixel_format = lc.PixelFormat(chosen_fmt)

        stream_cfg.size = lc.Size(int(self.config.width), int(self.config.height))
        cam_config.validate()

        self._width = int(stream_cfg.size.width)
        self._height = int(stream_cfg.size.height)
        self._stride = int(stream_cfg.stride)
        self._pixel_format = str(stream_cfg.pixel_format)

        self._cam.configure(cam_config)
        self._stream = stream_cfg.stream
        self._allocator = lc.FrameBufferAllocator(self._cam)
        count = self._allocator.allocate(self._stream)
        if count <= 0:
            self._cam.release()
            raise RuntimeError("libcamera FrameBuffer 分配失败。")

        requests = []
        for fb in self._allocator.buffers(self._stream):
            plane = fb.planes[0]
            mm = mmap.mmap(plane.fd, plane.offset + plane.length, mmap.MAP_SHARED, mmap.PROT_READ)
            self._mmaps[plane.fd] = mm
            req = self._cam.create_request()
            req.add_buffer(self._stream, fb)
            requests.append(req)

        self._selector = selectors.DefaultSelector()
        self._selector.register(self._cm.event_fd, selectors.EVENT_READ)

        self._cam.start()
        for req in requests:
            self._cam.queue_request(req)

        self._opened = True
        logger.info(
            "已打开 libcamera 摄像头 %s (%dx%d, fmt=%s, stride=%d)",
            self._cam_id,
            self._width,
            self._height,
            self._pixel_format,
            self._stride,
        )

        # 丢弃若干初始预热帧，等待自动曝光（AE）与白平衡收敛
        for _ in range(max(0, int(self.config.warmup_frames))):
            self._grab_raw_bgr(timeout=2.0)

    def _decode_plane_to_bgr(self, plane: Any) -> np.ndarray:
        mm = self._mmaps[plane.fd]
        raw = np.frombuffer(mm, dtype=np.uint8, count=plane.length, offset=plane.offset)
        rows = raw.reshape((self._height, self._stride))
        fmt = self._pixel_format.upper()

        if fmt in ("XRGB8888", "ARGB8888"):
            # DRM/V4L2 小端字节序：[B, G, R, X/A]
            px = rows[:, : self._width * 4].reshape((self._height, self._width, 4))
            bgr = px[:, :, :3].copy()
        elif fmt in ("XBGR8888", "ABGR8888"):
            # 小端字节序：[R, G, B, X/A]
            px = rows[:, : self._width * 4].reshape((self._height, self._width, 4))
            bgr = px[:, :, 2::-1].copy()
        elif fmt == "BGR888":
            px = rows[:, : self._width * 3].reshape((self._height, self._width, 3))
            bgr = px.copy()
        elif fmt == "RGB888":
            px = rows[:, : self._width * 3].reshape((self._height, self._width, 3))
            bgr = px[:, :, ::-1].copy()
        else:
            # 兜底按 4 通道解析
            channels = max(3, self._stride // max(1, self._width))
            px = rows[:, : self._width * channels].reshape((self._height, self._width, channels))
            bgr = px[:, :, :3].copy()

        del raw, rows
        return bgr

    def _grab_raw_bgr(self, timeout: float = 3.0) -> Optional[np.ndarray]:
        if not self._opened or self._selector is None:
            return None

        if not self._pending_requests:
            events = self._selector.select(timeout=timeout)
            if not events:
                return None
            self._pending_requests = list(self._cm.get_ready_requests())

        if not self._pending_requests:
            return None

        req = self._pending_requests.pop(0)
        try:
            fb = req.buffers[self._stream]
            plane = fb.planes[0]
            bgr = self._decode_plane_to_bgr(plane)
        finally:
            req.reuse()
            self._cam.queue_request(req)

        return bgr

    def read(self) -> Optional[FramePacket]:
        bgr = self._grab_raw_bgr(timeout=3.0)
        if bgr is None:
            return None

        bgr = _apply_rotation(bgr, self.config.rotate)
        self._frame_id += 1
        return FramePacket(
            frame_id=self._frame_id,
            timestamp=time.time(),
            image_bgr=bgr,
            source_name=self.source_name,
        )

    def close(self) -> None:
        if not self._opened:
            return
        self._opened = False
        self._pending_requests.clear()
        try:
            if self._cam is not None:
                self._cam.stop()
        except Exception:
            logger.debug("libcamera stop 异常已忽略", exc_info=True)

        for mm in self._mmaps.values():
            try:
                mm.close()
            except Exception:
                logger.debug("mmap close 异常已忽略", exc_info=True)
        self._mmaps.clear()

        if self._selector is not None:
            try:
                self._selector.close()
            except Exception:
                pass
            self._selector = None

        self._allocator = None
        try:
            if self._cam is not None:
                self._cam.release()
        except Exception:
            logger.debug("libcamera release 异常已忽略", exc_info=True)
        self._cam = None


class OpenCVCapture(BaseCamera):
    """基于 OpenCV VideoCapture 的采集后端（支持 USB V4L2 摄像头与本地视频文件）。"""

    def __init__(self, config: CameraConfig) -> None:
        super().__init__(config)
        self._cap: Optional[cv2.VideoCapture] = None

    @property
    def source_name(self) -> str:
        return f"opencv:{self.config.source}"

    def open(self) -> None:
        if self._opened:
            return
        src = self.config.source
        if isinstance(src, str) and src.isdigit():
            src = int(src)

        if isinstance(src, int):
            self._cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
            if not self._cap.isOpened():
                self._cap = cv2.VideoCapture(src)
        else:
            self._cap = cv2.VideoCapture(str(src))

        if not self._cap.isOpened():
            raise RuntimeError(f"无法通过 OpenCV 打开视频源: {self.config.source}")

        if isinstance(src, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.config.width))
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.config.height))
            self._cap.set(cv2.CAP_PROP_FPS, int(self.config.fps))

        # 验证能否实际读出首帧
        ret, _ = self._cap.read()
        if not ret:
            self._cap.release()
            self._cap = None
            raise RuntimeError(f"OpenCV 打开视频源 {self.config.source} 成功，但无法读取图像帧。")

        self._opened = True
        logger.info("已打开 OpenCV 视频源: %s", self.config.source)

    def read(self) -> Optional[FramePacket]:
        if not self._opened or self._cap is None:
            return None
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None
        if frame.shape[1] != self.config.width or frame.shape[0] != self.config.height:
            frame = cv2.resize(frame, (int(self.config.width), int(self.config.height)))
        frame = _apply_rotation(frame, self.config.rotate)
        self._frame_id += 1
        return FramePacket(
            frame_id=self._frame_id,
            timestamp=time.time(),
            image_bgr=frame,
            source_name=self.source_name,
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._opened = False


class SyntheticRoadCamera(BaseCamera):
    """合成道路测试源（无需真实道路即可演示车道线、目标跟踪与控制闭环）。"""

    def __init__(self, config: CameraConfig) -> None:
        super().__init__(config)
        self._t = 0.0

    @property
    def source_name(self) -> str:
        return "synthetic:road_sim"

    def open(self) -> None:
        self._opened = True
        self._t = 0.0

    def read(self) -> Optional[FramePacket]:
        if not self._opened:
            return None

        w, h = int(self.config.width), int(self.config.height)
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        horizon = int(h * 0.48)

        # 天空渐变
        frame[:horizon, :] = (210, 170, 125)
        # 地面与柏油路
        frame[horizon:, :] = (55, 85, 50)

        curve_offset = int(math.sin(self._t * 0.45) * w * 0.08)
        vp_x = w // 2 + curve_offset

        road_poly = np.array(
            [
                [int(w * 0.06), h],
                [int(w * 0.94), h],
                [vp_x + int(w * 0.08), horizon],
                [vp_x - int(w * 0.08), horizon],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, [road_poly], (62, 62, 66))

        # 左右白色实线车道线
        cv2.line(frame, (int(w * 0.14), h), (vp_x - int(w * 0.055), horizon + 6), (245, 245, 245), 6)
        cv2.line(frame, (int(w * 0.86), h), (vp_x + int(w * 0.055), horizon + 6), (245, 245, 245), 6)

        # 中间黄色虚线（随时间向前滚动）
        phase = (self._t * 3.0) % 1.0
        for i in range(6):
            f0 = (i + phase) / 6.0
            f1 = min(1.0, f0 + 0.07)
            y0 = int(horizon + 10 + (h - horizon - 10) * (f0**1.5))
            y1 = int(horizon + 10 + (h - horizon - 10) * (f1**1.5))
            x0 = int(vp_x + (w // 2 - vp_x) * (f0**1.5))
            x1 = int(vp_x + (w // 2 - vp_x) * (f1**1.5))
            cv2.line(frame, (x0, y0), (x1, y1), (40, 220, 250), max(2, int(2 + 4 * f0)))

        # 前方模拟车辆（呼吸式远近移动）
        car_scale = 0.75 + 0.25 * math.sin(self._t * 0.6)
        car_w = int(w * 0.14 * car_scale)
        car_h = int(h * 0.13 * car_scale)
        car_cx = vp_x + int(math.sin(self._t * 0.3) * 18)
        car_bottom = int(horizon + (h - horizon) * (0.28 + 0.22 * car_scale))
        x1, y1 = car_cx - car_w // 2, car_bottom - car_h
        x2, y2 = car_cx + car_w // 2, car_bottom
        cv2.rectangle(frame, (x1, y1), (x2, y2), (35, 45, 175), -1)
        cv2.rectangle(
            frame,
            (x1 + car_w // 6, y1 + car_h // 8),
            (x2 - car_w // 6, y1 + car_h // 2),
            (180, 205, 225),
            -1,
        )
        # 尾灯
        cv2.rectangle(frame, (x1 + 3, y2 - car_h // 3), (x1 + car_w // 5, y2 - car_h // 6), (40, 40, 255), -1)
        cv2.rectangle(frame, (x2 - car_w // 5, y2 - car_h // 3), (x2 - 3, y2 - car_h // 6), (40, 40, 255), -1)

        self._t += 1.0 / max(1, int(self.config.fps))
        self._frame_id += 1
        frame = _apply_rotation(frame, self.config.rotate)
        return FramePacket(
            frame_id=self._frame_id,
            timestamp=time.time(),
            image_bgr=frame,
            source_name=self.source_name,
        )

    def close(self) -> None:
        self._opened = False


def list_available_cameras() -> List[Dict[str, Any]]:
    """探测当前主机所有可用的本地摄像头（libcamera 与 OpenCV V4L2）。"""
    found: List[Dict[str, Any]] = []

    lc = _import_libcamera()
    if lc is not None:
        try:
            cm = lc.CameraManager.singleton()
            for idx, cam in enumerate(cm.cameras):
                found.append(
                    {
                        "backend": "libcamera",
                        "source": idx,
                        "name": cam.id,
                    }
                )
        except Exception as exc:
            logger.debug("libcamera 枚举失败: %s", exc)

    # 扫描常见 USB/V4L2 节点（若无 libcamera 或接了外置 USB 摄像头）
    for idx in range(4):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                found.append(
                    {
                        "backend": "opencv",
                        "source": idx,
                        "name": f"/dev/video{idx} ({frame.shape[1]}x{frame.shape[0]})",
                    }
                )
        cap.release()

    return found


def create_camera(config: CameraConfig) -> BaseCamera:
    """根据配置创建最合适的本地摄像头采集对象。"""
    backend = (config.backend or "auto").lower()

    if backend == "synthetic":
        return SyntheticRoadCamera(config)

    if backend == "libcamera":
        return LibcameraCapture(config)

    if backend == "opencv":
        return OpenCVCapture(config)

    if backend != "auto":
        raise ValueError(f"不支持的摄像头后端: {config.backend}")

    # auto 模式：如果是文件路径，直接走 OpenCV
    if isinstance(config.source, str) and not config.source.isdigit() and Path(config.source).exists():
        return OpenCVCapture(config)

    # auto 模式优先检测 libcamera
    lc = _import_libcamera()
    if lc is not None:
        try:
            cm = lc.CameraManager.singleton()
            if cm.cameras:
                logger.info("auto 模式选中 libcamera 后端（检测到 %d 个摄像头）", len(cm.cameras))
                return LibcameraCapture(config)
        except Exception as exc:
            logger.warning("libcamera 探测异常，将尝试回退到 OpenCV: %s", exc)

    logger.info("auto 模式选中 OpenCV V4L2 后端")
    return OpenCVCapture(config)
