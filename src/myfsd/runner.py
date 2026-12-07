"""MyFSD 实时主循环：本地摄像头采集 -> PyTorch 感知 -> 规划控制 -> HUD 渲染与监控输出。"""

from __future__ import annotations

import logging
import signal
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2

from myfsd.camera import create_camera
from myfsd.config import MyFSDConfig
from myfsd.perception import PerceptionPipeline
from myfsd.planning import DrivingPlanner
from myfsd.visualization import MJPEGWebServer, render_hud

logger = logging.getLogger(__name__)


def run_fsd(cfg: MyFSDConfig) -> Dict[str, Any]:
    """启动 MyFSD 实时主循环，返回本次运行的统计摘要。"""
    stop_requested = False

    def _handle_sigint(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        logger.info("收到退出信号 (%s)，正在安全停止 MyFSD...", signum)

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_sigint)
    signal.signal(signal.SIGTERM, _handle_sigint)

    pipeline = PerceptionPipeline(cfg.perception)
    planner = DrivingPlanner(cfg.planner, cfg.control)

    web_server: Optional[MJPEGWebServer] = None
    display_mode = (cfg.runtime.display or "web").lower()
    if display_mode == "web":
        web_server = MJPEGWebServer(host=cfg.runtime.web_host, port=cfg.runtime.web_port)
        web_server.start()

    writer: Optional[cv2.VideoWriter] = None
    frames_processed = 0
    fps_ema = 0.0
    t_start = time.perf_counter()
    last_loop_ts = t_start
    last_state = "INIT"
    last_source = ""

    try:
        with create_camera(cfg.camera) as cam:
            last_source = cam.source_name
            logger.info(
                "MyFSD 已启动 | 摄像头=%s | PyTorch设备=%s | 显示模式=%s",
                cam.source_name,
                pipeline.device,
                display_mode,
            )

            while not stop_requested:
                pkt = cam.read()
                if pkt is None:
                    logger.info("视频流结束或摄像头无新帧，退出主循环。")
                    break

                now = time.perf_counter()
                dt = max(1e-3, now - last_loop_ts)
                last_loop_ts = now
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if frames_processed == 0 else (0.2 * inst_fps + 0.8 * fps_ema)

                perception = pipeline.process(pkt.image_bgr)
                command = planner.plan(perception, dt=dt)
                last_state = command.state

                hud = render_hud(
                    pkt.image_bgr,
                    perception=perception,
                    command=command,
                    fps=fps_ema,
                    source_name=cam.source_name,
                )

                if cfg.runtime.save_video:
                    if writer is None:
                        out_video = Path(cfg.runtime.save_video)
                        out_video.parent.mkdir(parents=True, exist_ok=True)
                        h, w = hud.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(out_video), fourcc, max(5, int(cfg.camera.fps)), (w, h))
                    writer.write(hud)

                if web_server is not None:
                    web_server.update(
                        hud,
                        {
                            "frame_id": pkt.frame_id,
                            "source": cam.source_name,
                            "device": perception.device,
                            "fps": fps_ema,
                            "inference_ms": perception.inference_ms,
                            "detections": len(perception.detections),
                            "lead_distance_m": command.lead_distance_m,
                            "steering_deg": command.steering_deg,
                            "throttle": command.throttle,
                            "brake": command.brake,
                            "target_speed_kmh": command.target_speed_kmh,
                            "state": command.state,
                            "reason": command.reason,
                        },
                    )
                elif display_mode == "window":
                    try:
                        cv2.imshow("MyFSD", hud)
                        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                            break
                    except cv2.error:
                        logger.warning("当前 OpenCV 为无头版本（headless），无法打开 GUI 窗口，已自动切换为 headless 日志模式。")
                        display_mode = "headless"

                frames_processed += 1
                if cfg.runtime.log_interval_frames > 0 and frames_processed % cfg.runtime.log_interval_frames == 0:
                    logger.info(
                        "帧#%d | FPS=%.1f | 推理=%.1fms | 目标=%d | 状态=%s | 转向=%+.1f° | 车速=%.1fkm/h",
                        frames_processed,
                        fps_ema,
                        perception.inference_ms,
                        len(perception.detections),
                        command.state,
                        command.steering_deg,
                        command.target_speed_kmh,
                    )

                if cfg.runtime.max_frames > 0 and frames_processed >= cfg.runtime.max_frames:
                    break
    finally:
        if writer is not None:
            writer.release()
        if web_server is not None:
            web_server.stop()
        if display_mode == "window":
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)

    elapsed = max(1e-3, time.perf_counter() - t_start)
    summary = {
        "frames": frames_processed,
        "elapsed_s": round(elapsed, 2),
        "avg_fps": round(frames_processed / elapsed, 2),
        "last_state": last_state,
        "source": last_source,
        "device": str(pipeline.device),
    }
    logger.info("MyFSD 运行结束: %s", summary)
    return summary
