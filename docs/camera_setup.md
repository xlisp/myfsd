# 本地摄像头配置与故障排查指南

MyFSD 原生支持多种 Linux 本地摄像头后端，并通过 `configs/default.yaml` 中的 `camera` 字段或命令行参数灵活切换。

---

## 1. 支持的采集后端

| 后端名称 (`backend`) | 适用场景 | 说明 |
| :--- | :--- | :--- |
| `auto`（默认） | 绝大多数设备 | 若 `source` 为本地视频文件路径则使用 OpenCV；否则优先尝试 `libcamera`，不可用时自动回退至 OpenCV V4L2。 |
| `libcamera` | Qualcomm CAMSS、树莓派 CSI、现代 mainline Linux ISP 摄像头 | 通过系统 Python `libcamera` 绑定直接零拷贝 `mmap` 取帧，自动完成像素格式（`XRGB8888`/`XBGR8888`/`RGB888` 等）转换与自动曝光预热。 |
| `opencv` | 标准 USB UVC 摄像头（`/dev/video0`）、本地 `.mp4/.avi` 视频回放 | 基于 `cv2.VideoCapture`（优先 V4L2）。 |
| `synthetic` | 无摄像头或室内调试 | 实时生成包含车道线、弯道与前方移动车辆的合成道路画面。 |

---

## 2. 探测本地摄像头

运行以下命令查看当前设备所有可用摄像头：

```bash
myfsd cameras
```

如果设备配备多个摄像头（例如主摄与广角/长焦），可通过 `--source` 指定序号：

```bash
# 使用第 0 号摄像头
myfsd run --backend libcamera --source 0

# 使用第 1 号摄像头
myfsd run --backend libcamera --source 1
```

---

## 3. 画面方向与分辨率调节

许多手机主板或嵌入式模组的摄像头传感器物理安装方向为竖屏或倒置，可通过 `--rotate`（或配置文件 `camera.rotate`）顺时针校正：

```bash
myfsd run --source 0 --rotate 90 --width 640 --height 480
```

在纯 CPU 边缘设备上，推荐使用 `640x480`（默认）搭配 `--detect-every 2`，兼顾画面清晰度与流畅帧率。

---

## 4. 常见问题排查

### Q1：虚拟环境中找不到 `libcamera` 模块？
`myfsd` 的 `LibcameraCapture` 会自动尝试将系统路径 `/usr/lib/python3/dist-packages` 加入 `sys.path`。请确保：
1. 系统已安装 `python3-libcamera`；
2. 虚拟环境的 Python 主/次版本与系统 `/usr/bin/python3` 一致（例如同为 Python 3.14）。

### Q2：刚启动前几帧画面过曝或偏白？
`libcamera` 软件 ISP（`IPASoft`）需要若干帧完成自动曝光（AE）与自动白平衡收敛。可在 `configs/default.yaml` 中调大 `camera.warmup_frames`（默认 `8`，如光线变化剧烈可设为 `15`）。

### Q3：无桌面环境（SSH 终端）下如何实时看画面？
默认显示模式即为 `web`（`--display web --port 8080`）。启动后在同一局域网任意浏览器访问：

```text
http://<设备IP>:8080
```

即可看到实时叠加 HUD 的视频流与中文遥测状态面板。如完全不需要画面预览，可使用 `--display headless`。
