"""零外部依赖的内置 HTTP + MJPEG 实时 FSD 监控面板（中文界面）。"""

from __future__ import annotations

import json
import logging
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MyFSD 实时感知与控制监控</title>
  <style>
    body {
      margin: 0;
      padding: 20px;
      background: #0d1117;
      color: #e6edf3;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    }
    .wrap { max-width: 1080px; margin: 0 auto; }
    h1 { font-size: 20px; margin: 0 0 12px; color: #58a6ff; }
    .grid { display: grid; grid-template-columns: 2fr 1fr; gap: 16px; align-items: start; }
    @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 10px;
      padding: 14px;
    }
    img.stream { width: 100%; border-radius: 8px; background: #000; display: block; }
    .kv { display: flex; justify-content: space-between; padding: 7px 0; border-bottom: 1px solid #21262d; font-size: 14px; }
    .kv:last-child { border-bottom: none; }
    .k { color: #8b949e; }
    .v { font-weight: 600; color: #f0f6fc; }
    .badge { padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #238636; color: #fff; }
    .badge.warn { background: #d29922; }
    .badge.danger { background: #da3633; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>MyFSD — PyTorch 本地摄像头自动驾驶实时监控</h1>
    <div class="grid">
      <div class="card">
        <img class="stream" src="/stream.mjpg" alt="MyFSD 实时视频流" />
      </div>
      <div class="card">
        <div class="kv"><span class="k">驾驶状态</span><span id="state" class="badge">初始化中</span></div>
        <div class="kv"><span class="k">摄像头来源</span><span id="source" class="v">-</span></div>
        <div class="kv"><span class="k">PyTorch 设备</span><span id="device" class="v">-</span></div>
        <div class="kv"><span class="k">实时帧率</span><span id="fps" class="v">-</span></div>
        <div class="kv"><span class="k">感知耗时</span><span id="inf_ms" class="v">-</span></div>
        <div class="kv"><span class="k">检出目标数</span><span id="det_count" class="v">0</span></div>
        <div class="kv"><span class="k">前方最近距离</span><span id="lead_dist" class="v">-</span></div>
        <div class="kv"><span class="k">转向角</span><span id="steer" class="v">0.0°</span></div>
        <div class="kv"><span class="k">油门 / 刹车</span><span id="pedals" class="v">0% / 0%</span></div>
        <div class="kv"><span class="k">目标车速</span><span id="speed" class="v">0.0 km/h</span></div>
        <div class="kv"><span class="k">决策说明</span><span id="reason" class="v">-</span></div>
      </div>
    </div>
  </div>
  <script>
    async function poll() {
      try {
        const res = await fetch('/api/telemetry');
        if (!res.ok) return;
        const d = await res.json();
        const st = document.getElementById('state');
        st.textContent = d.state || 'RUNNING';
        st.className = 'badge' + (d.state === 'AEB_STOP' ? ' danger' : (d.state === 'FOLLOWING' ? ' warn' : ''));
        document.getElementById('source').textContent = d.source || '-';
        document.getElementById('device').textContent = d.device || '-';
        document.getElementById('fps').textContent = (d.fps ?? 0).toFixed(1) + ' FPS';
        document.getElementById('inf_ms').textContent = (d.inference_ms ?? 0).toFixed(1) + ' ms';
        document.getElementById('det_count').textContent = String(d.detections ?? 0);
        document.getElementById('lead_dist').textContent = d.lead_distance_m != null ? d.lead_distance_m.toFixed(1) + ' m' : '无障碍';
        document.getElementById('steer').textContent = (d.steering_deg ?? 0).toFixed(1) + '°';
        document.getElementById('pedals').textContent = Math.round((d.throttle ?? 0) * 100) + '% / ' + Math.round((d.brake ?? 0) * 100) + '%';
        document.getElementById('speed').textContent = (d.target_speed_kmh ?? 0).toFixed(1) + ' km/h';
        document.getElementById('reason').textContent = d.reason || '-';
      } catch (e) {}
    }
    setInterval(poll, 350);
    poll();
  </script>
</body>
</html>
"""


class MJPEGWebServer:
    """后台运行的轻量级 MJPEG + 遥测 JSON 监控服务。"""

    def __init__(self, host: str = "0.0.0.0", port: int = 8080, jpeg_quality: int = 80) -> None:
        self.host = host
        self.port = int(port)
        self.jpeg_quality = int(jpeg_quality)
        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._latest_jpeg: Optional[bytes] = None
        self._telemetry: Dict[str, Any] = {}
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def update(self, frame_bgr: np.ndarray, telemetry: Dict[str, Any]) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return
        with self._lock:
            self._latest_jpeg = buf.tobytes()
            self._telemetry = dict(telemetry)
        self._frame_event.set()

    def start(self) -> None:
        if self._running:
            return
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # 抑制冗余 HTTP 访问日志

            def do_GET(self) -> None:  # noqa: N802
                if self.path in ("/", "/index.html"):
                    body = _HTML_PAGE.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/api/telemetry":
                    with parent._lock:
                        payload = json.dumps(parent._telemetry, ensure_ascii=False).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path == "/stream.mjpg":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while parent._running:
                            parent._frame_event.wait(timeout=0.5)
                            with parent._lock:
                                jpg = parent._latest_jpeg
                            if jpg is None:
                                time.sleep(0.05)
                                continue
                            self.wfile.write(
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                                + jpg
                                + b"\r\n"
                            )
                            time.sleep(0.03)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)

        self._running = True
        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        logger.info("Web 监控面板已启动: http://%s:%d", self.host, self.port)

    def stop(self) -> None:
        self._running = False
        self._frame_event.set()
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
