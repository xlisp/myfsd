# MyFSD — 基于 PyTorch 与本地摄像头的全自动驾驶框架

**MyFSD** 是一个轻量级、模块化、开箱即用的开源自动驾驶（Full Self-Driving, FSD）视觉感知、决策规划、控制与训练框架。项目核心全面基于 **PyTorch** 构建，原生支持**本地摄像头**实时输入（自动适配嵌入式 Linux `libcamera` 传感器与标准 USB V4L2 摄像头），并提供零外部依赖的内置 Web 实时监控面板。

> **安全提示**：本项目仅用于自动驾驶算法学习、桌面/台架仿真与边缘计算实验验证，**严禁直接接入真实载人车辆的线控底盘上路行驶**。

---

## 核心特性

- **PyTorch 驱动的双引擎感知**：
  - **道路目标检测**：集成 `torchvision` 轻量级 `SSDLite320-MobileNetV3-Large`，实时识别行人、车辆、公交、卡车、两轮车、红绿灯与停车标志，并估算目标相对距离与自车通道侵入状态。
  - **端到端多任务驾驶网络 `FSDNet`**：自定义轻量级 PyTorch CNN（共享视觉编码器 + 转向/油门/刹车策略头 + FPN 可行驶区域分割头），支持在本地采集数据后直接训练并加载推理。
  - **车道线与自车偏移分析**：结合颜色过滤、边缘提取、霍夫直线拟合与时序平滑，实时输出车道走廊与横向偏移量。
- **规划与安全控制闭环**：
  - 支持 **AEB 紧急制动**、**STOP 标志停车**、**ACC 自适应跟车**、**弯道自动降速** 与 **离散 PID 车道保持**，可融合 `FSDNet` 端到端转向策略。
- **多后端本地摄像头支持**：
  - `auto` 模式自动优先检测系统 `libcamera`（完美支持 Qualcomm CAMSS / 树莓派等内置 ISP 摄像头），并平滑回退至 OpenCV V4L2 USB 摄像头或本地视频文件。
  - 内置 `synthetic` 合成道路仿真流，无需实车上路即可完整体验感知—规划—控制闭环。
- **实时可视化与无头友好**：
  - 内置多线程 HTTP + MJPEG Web 监控面板（默认 `http://localhost:8080`），无需桌面 GUI 即可在手机/电脑浏览器查看实时 HUD 视频流与遥测数据。
- **完整的数据采集与 PyTorch 训练闭环**：
  - 通过 `myfsd record` 直接用本地摄像头录制训练帧与标注 CSV，再用 `myfsd train` 训练专属的 `FSDNet` 权重。

---

## 目录结构

```text
myfsd/
├── configs/
│   └── default.yaml              # 默认运行配置（摄像头、PyTorch 感知、规划、PID、Web 端口）
├── docs/
│   ├── architecture.md           # 系统架构与 PyTorch FSDNet 模型详解
│   ├── camera_setup.md           # 本地摄像头接入与调试指南（libcamera / V4L2 / 旋转）
│   └── training_guide.md         # 本地摄像头数据采集与 PyTorch 训练指南
├── src/myfsd/
│   ├── camera/                   # 本地摄像头采集后端（libcamera / OpenCV / 合成道路）
│   ├── perception/               # PyTorch 目标检测、车道线检测、FSDNet 多任务网络
│   ├── planning/                 # AEB/ACC 行为规划与 PID 控制器
│   ├── visualization/            # FSD HUD 渲染与内置 MJPEG Web 监控面板
│   ├── training/                 # Dataset、本地摄像头录制器、PyTorch 训练脚本
│   ├── runner.py                 # 实时主循环
│   └── cli.py                    # 统一命令行入口 `myfsd`
├── tests/
│   └── test_myfsd.py             # 单元测试与端到端冒烟测试
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 快速开始

### 1. 环境准备与安装

要求 Python `>= 3.10` 且已安装 PyTorch：

```bash
cd /home/ubuntu/pypro/myfsd

# 安装依赖（若当前虚拟环境已安装 torch / torchvision / opencv，可直接执行下一条安装命令）
pip install -r requirements.txt

# 以可编辑模式安装 myfsd 命令行工具
pip install -e . --no-build-isolation --no-deps
```

### 2. 扫描本地摄像头

```bash
myfsd cameras
```

示例输出：

```text
共检测到 2 个可用本地摄像头：
  - backend=libcamera  source=0  (/base/soc@0/cci@ac15000/i2c-bus@1/camera@10)
  - backend=libcamera  source=1  (/base/soc@0/cci@ac15000/i2c-bus@0/camera@1a)
```

### 3. 启动本地摄像头实时 FSD

```bash
# 默认自动使用本地摄像头 + PyTorch 推理，并启动 Web 监控（http://<设备IP>:8080）
myfsd run -c configs/default.yaml
```

常用参数示例：

```bash
# 指定使用第 1 个摄像头、旋转 90 度、在纯 CPU 上每 2 帧检测一次以提升帧率
myfsd run --source 0 --rotate 90 --detect-every 2 --port 8080

# 加载自己训练好的 PyTorch FSDNet 端到端权重
myfsd run --checkpoint checkpoints/fsdnet.pt

# 无头运行 100 帧并把带 HUD 的结果保存为 mp4 视频
myfsd run --display headless --max-frames 100 --save-video runs/fsd_out.mp4

# 无需真实道路，使用内置合成道路快速演示完整管线
myfsd demo --display web --port 8080
```

### 4. 本地摄像头采集数据并训练 PyTorch FSDNet

```bash
# 1) 使用本地摄像头录制 300 帧并生成初始标注 labels.csv
myfsd record -o recordings/road_01 -n 300

# 2) 使用 PyTorch 训练端到端 FSDNet 模型
myfsd train -d recordings/road_01 -o checkpoints/fsdnet.pt --epochs 15 --batch-size 16

# 3) 加载训练好的权重运行实时 FSD
myfsd run --checkpoint checkpoints/fsdnet.pt
```

---

## 进阶文档

- [系统架构与 PyTorch 模型设计](docs/architecture.md)
- [本地摄像头配置与故障排查](docs/camera_setup.md)
- [数据采集与 PyTorch FSDNet 训练指南](docs/training_guide.md)

---

## 运行测试

```bash
python3 -m unittest discover -s tests -v
```
