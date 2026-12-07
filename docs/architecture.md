# 系统架构与 PyTorch 模型设计

本文介绍 **MyFSD** 的整体数据流、核心模块职责以及 PyTorch 神经网络设计。

---

## 1. 端到端数据流

```text
本地摄像头 (libcamera / V4L2 / 视频 / 仿真)
        │  FramePacket (BGR uint8)
        ▼
┌────────────────────────────────────────────────────────┐
│               PyTorch 感知管线 (PerceptionPipeline)     │
│  ├─ TorchObjectDetector (SSDLite320-MobileNetV3-Large) │
│  ├─ LaneDetector        (车道线拟合 + 横向偏移估计)      │
│  └─ FSDNet (可选)        (端到端策略 + 可行驶区域分割)   │
└────────────────────────────────────────────────────────┘
        │  PerceptionOutput (目标 + 测距 + 车道 + 策略)
        ▼
┌────────────────────────────────────────────────────────┐
│              行为规划与控制 (DrivingPlanner + PID)       │
│  AEB 紧急制动 > STOP 停车 > ACC 跟车 > 策略/车道保持巡航  │
└────────────────────────────────────────────────────────┘
        │  ControlCommand (转向角 / 油门 / 刹车 / 状态)
        ▼
┌────────────────────────────────────────────────────────┐
│               可视化与输出 (HUD + MJPEG Web / MP4)      │
└────────────────────────────────────────────────────────┘
```

---

## 2. PyTorch 视觉感知模型

### 2.1 目标检测：`SSDLite320-MobileNetV3-Large`

- 定义位置：`src/myfsd/perception/detector.py`
- 选型理由：相比 Faster R-CNN，SSDLite320 + MobileNetV3-Large 参数量仅约 3.4M，计算量极低，在 ARM64 CPU 与嵌入式设备上也能保持可观的实时性；在具备 CUDA/MPS GPU 的主机上则可自动加速。
- 道路目标过滤：默认保留 COCO 数据集中与驾驶强相关的类别（行人、自行车、小汽车、摩托车、公交车、火车、卡车、交通信号灯、停车标志、猫/狗等）。
- 单目粗略测距：采用小孔成像近似公式：

  $$\text{distance} \approx \frac{H_{\text{real}} \times f_{\text{px}}}{h_{\text{bbox}}}$$

  其中 $H_{\text{real}}$ 为目标类别的经验高度，$f_{\text{px}} \approx 0.95 \times H_{\text{frame}}$。同时基于透视梯形判断目标是否位于自车行驶走廊内（`in_ego_path`）。

### 2.2 开源 BDD100K 道路感知模型（一键下载 `.pt`）

MyFSD 在 `src/myfsd/models/registry.py` 中内置了开源预训练权重注册表，可通过 `myfsd download` 直接获取并无缝接入感知管线：

- **TwinLiteNet (`twinlitenet_bdd100k.pt`, 1.8 MB, MIT)**：
  - 定义位置：`src/myfsd/perception/twinlitenet.py`
  - 基于 ESPNet 轻量编码器与 PAM/CAM 双注意力机制，输入 `640×360` RGB，一次前向同时输出**可行驶区域分割掩膜**与**车道线分割掩膜**。系统自动基于前瞻高度带的可行驶区域质心计算 `lateral_offset_norm`，送入 PID 转向控制器。
- **YOLOPv2 (`yolopv2.pt`, 149 MB, MIT)**：
  - 定义位置：`src/myfsd/perception/yolopv2.py`
  - 直接通过 `torch.jit.load` 加载官方独立 TorchScript `.pt` 文件，单次前向即可同时输出**交通车辆检测 + 可行驶区域 + 车道线**（加载 YOLOPv2 时管线会自动跳过 SSDLite 避免重复推理）。

### 2.3 端到端多任务网络：`FSDNet`

- 定义位置：`src/myfsd/perception/fsdnet.py`
- 输入尺寸：默认截取图像下半部分 80% 道路视野，缩放至 `(160, 320)` RGB 并按 ImageNet 均值/方差标准化。
- 网络结构：
  1. **共享轻量编码器**：3 个阶段（`stage1` → 1/4，`stage2` → 1/8，`stage3` → 1/16），每层使用 `Conv2d + BatchNorm2d + SiLU`。
  2. **驾驶策略头（`policy_head`）**：全局平均池化 + 两层全连接 + Dropout，输出 3 维控制量：
     - `steering_norm`：经 `tanh` 约束在 `[-1, 1]`；
     - `throttle`：经 `sigmoid` 约束在 `[0, 1]`；
     - `brake`：经 `sigmoid` 约束在 `[0, 1]`。
  3. **可行驶区域分割头（`seg_head`）**：轻量级 FPN 自顶向下融合 `1/16 → 1/8 → 1/4` 特征图，输出单通道分割 logits。
- 多任务联合损失 `FSDMultiTaskLoss`：
  - 转向分支与油门/刹车分支均使用 `SmoothL1Loss`，默认赋予转向 `2.0` 的更高权重；
  - 若数据集提供可行驶区域掩膜标签，自动叠加 `BCEWithLogitsLoss`。

---

## 3. 规划与安全底线控制

- 定义位置：`src/myfsd/planning/planner.py`
- 决策优先级（由高到低）：
  1. **AEB 紧急制动（`AEB_STOP`）**：自车走廊内障碍物距离 `<= emergency_distance_m`（默认 5.0m）时立即输出 `throttle=0, brake=1.0`。
  2. **停车标志响应（`AEB_STOP`）**：检测到近距离 `stop_sign` 时减速停车。
  3. **自适应跟车（`FOLLOWING`）**：前方目标距离介于紧急制动距离与安全距离（默认 12.0m）之间时，按比例降低目标车速与油门并施加平缓制动力。
  4. **策略控制 / 车道保持巡航（`FSD_POLICY` / `LANE_KEEP` / `CRUISING`）**：
     - 横向转向采用离散 PID + EMA 指数平滑，加载 `FSDNet` 时与车道线 PID 加权融合；
     - 弯道角度较大时自动按转向幅度线性降速。
