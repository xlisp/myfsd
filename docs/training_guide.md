# 数据采集与 PyTorch FSDNet 训练指南

除了开箱即用的目标检测与车道保持外，MyFSD 还内置了完整的 **数据采集 → PyTorch 训练 → 模型部署** 闭环，让你可以针对自己的摄像头视角与场景训练专属端到端驾驶模型 `FSDNet`。

---

## 1. 使用本地摄像头录制数据集

```bash
myfsd record -o recordings/session_01 -n 300
```

执行后目录结构如下：

```text
recordings/session_01/
├── frames/
│   ├── frame_000001.jpg
│   ├── frame_000002.jpg
│   └── ...
└── labels.csv
```

`labels.csv` 格式示例：

```csv
image_path,steering,throttle,brake,timestamp
frames/frame_000001.jpg,-0.04210,0.52000,0.00000,1765075201.123
frames/frame_000002.jpg,-0.03850,0.52100,0.00000,1765075201.168
```

- 默认开启自动伪标注（用当前感知+规划模块生成初始控制标签），适合快速验证训练流水线；
- 若你有真实手柄/方向盘/CAN 总线遥测日志，只需按相同列名生成 `labels.csv`（`steering ∈ [-1, 1]`，`throttle ∈ [0, 1]`，`brake ∈ [0, 1]`），即可直接喂给训练器。
- 如需纯采集图像而关闭自动标注，可加参数 `--no-auto-label`。

---

## 2. 训练 PyTorch FSDNet

```bash
myfsd train \
  --data-dir recordings/session_01 \
  --output checkpoints/fsdnet.pt \
  --epochs 20 \
  --batch-size 16 \
  --lr 0.001 \
  --device auto
```

训练特性说明：
- **自动划分训练/验证集**：默认按 80% / 20% 划分，并仅对训练集开启数据增强（50% 随机水平翻转并同步对转向角取反 + 随机亮度/对比度扰动）。
- **优化器与调度器**：`AdamW` + `CosineAnnealingLR` + 梯度裁剪（`max_norm=2.0`）。
- **最优权重保存**：每个 Epoch 结束自动评估验证损失，仅在刷新最佳指标时覆盖保存 checkpoint。

---

## 3. 加载训练权重运行实时 FSD

训练完成后，可通过命令行参数或配置文件加载权重：

```bash
myfsd run --checkpoint checkpoints/fsdnet.pt
```

或在 `configs/default.yaml` 中设置：

```yaml
perception:
  fsdnet_checkpoint: "checkpoints/fsdnet.pt"
```

加载成功后，系统会自动将 `FSDNet` 预测的转向、油门、刹车以及可行驶区域掩膜融入规划器与 HUD 显示中，状态栏会显示为 `FSD_POLICY`（同时仍保留 AEB 紧急防碰撞底线保护）。
