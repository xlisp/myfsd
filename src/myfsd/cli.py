"""MyFSD 命令行接口（中文帮助与统一子命令入口）。"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional

from myfsd.camera import list_available_cameras
from myfsd.config import MyFSDConfig, load_config
from myfsd.models import download_model, list_open_models
from myfsd.runner import run_fsd
from myfsd.training import record_dataset, train_fsdnet


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _apply_common_overrides(cfg: MyFSDConfig, args: argparse.Namespace) -> None:
    if getattr(args, "backend", None):
        cfg.camera.backend = args.backend
    if getattr(args, "source", None) is not None:
        src = args.source
        cfg.camera.source = int(src) if isinstance(src, str) and src.isdigit() else src
    if getattr(args, "width", None):
        cfg.camera.width = args.width
    if getattr(args, "height", None):
        cfg.camera.height = args.height
    if getattr(args, "rotate", None) is not None:
        cfg.camera.rotate = args.rotate
    if getattr(args, "device", None):
        cfg.perception.device = args.device
    if getattr(args, "checkpoint", None):
        cfg.perception.fsdnet_checkpoint = args.checkpoint
    if getattr(args, "twinlitenet", None):
        cfg.perception.twinlitenet_checkpoint = args.twinlitenet
    if getattr(args, "yolopv2", None):
        cfg.perception.yolopv2_checkpoint = args.yolopv2
    if getattr(args, "detector_weights", None):
        cfg.perception.detector_weights = args.detector_weights
    if getattr(args, "no_detector", False):
        cfg.perception.detector_enabled = False
    if getattr(args, "no_pretrained", False):
        cfg.perception.detector_pretrained = False
    if getattr(args, "detect_every", None):
        cfg.perception.detect_every_n_frames = args.detect_every
    if getattr(args, "display", None):
        cfg.runtime.display = args.display
    if getattr(args, "port", None):
        cfg.runtime.web_port = args.port
    if getattr(args, "save_video", None):
        cfg.runtime.save_video = args.save_video
    if getattr(args, "max_frames", None) is not None:
        cfg.runtime.max_frames = args.max_frames


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="myfsd",
        description="MyFSD：基于 PyTorch 与本地摄像头的全自动驾驶感知、规划与控制工具",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="输出调试级日志")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. cameras
    sub.add_parser("cameras", help="扫描并列出当前设备可用的本地摄像头")

    # 2. run
    p_run = sub.add_parser("run", help="使用本地摄像头启动实时 PyTorch FSD 感知与控制")
    p_run.add_argument("-c", "--config", default=None, help="YAML 配置文件路径（默认使用内置配置）")
    p_run.add_argument("--backend", choices=["auto", "libcamera", "opencv", "synthetic"], help="摄像头采集后端")
    p_run.add_argument("--source", help="摄像头索引（如 0）或本地视频文件路径")
    p_run.add_argument("--width", type=int, help="采集宽度（默认 640）")
    p_run.add_argument("--height", type=int, help="采集高度（默认 480）")
    p_run.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], help="顺时针画面旋转角度")
    p_run.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], help="PyTorch 推理设备")
    p_run.add_argument("--checkpoint", help="已训练好的 PyTorch FSDNet 模型权重路径（.pt）")
    p_run.add_argument("--twinlitenet", help="开源 TwinLiteNet 权重路径（可行驶区域+车道线分割 .pt）")
    p_run.add_argument("--yolopv2", help="开源 YOLOPv2 TorchScript 权重路径（三合一全景感知 .pt）")
    p_run.add_argument("--detector-weights", help="本地 SSDLite320 目标检测权重路径（.pt/.pth）")
    p_run.add_argument("--no-detector", action="store_true", help="关闭目标检测器，仅运行车道线/策略网络")
    p_run.add_argument("--no-pretrained", action="store_true", help="不下载检测器预训练权重（离线测试用）")
    p_run.add_argument("--detect-every", type=int, help="每隔 N 帧执行一次目标检测（CPU 提速）")
    p_run.add_argument("--display", choices=["web", "headless", "window"], help="显示输出方式（默认 web）")
    p_run.add_argument("--port", type=int, help="Web 监控服务端口（默认 8080）")
    p_run.add_argument("--save-video", help="将叠加 HUD 后的画面保存为 mp4 视频")
    p_run.add_argument("--max-frames", type=int, help="最大运行帧数（0 表示持续运行）")

    # 3. demo
    p_demo = sub.add_parser("demo", help="使用合成道路仿真流快速体验完整 PyTorch FSD 管线")
    p_demo.add_argument("--display", choices=["web", "headless", "window"], default="web", help="显示方式")
    p_demo.add_argument("--port", type=int, default=8080, help="Web 端口")
    p_demo.add_argument("--max-frames", type=int, default=120, help="演示帧数（默认 120，0 表示持续运行）")
    p_demo.add_argument("--save-video", help="可选：保存演示视频路径")
    p_demo.add_argument("--no-pretrained", action="store_true", help="离线演示，不下载检测预训练权重")

    # 4. record
    p_rec = sub.add_parser("record", help="使用本地摄像头采集驾驶图像并生成训练集 labels.csv")
    p_rec.add_argument("-c", "--config", default=None, help="YAML 配置文件路径")
    p_rec.add_argument("--backend", choices=["auto", "libcamera", "opencv", "synthetic"], help="摄像头后端")
    p_rec.add_argument("--source", help="摄像头索引或视频路径")
    p_rec.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], help="旋转角度")
    p_rec.add_argument("-o", "--output", default="recordings/session_01", help="输出数据集目录")
    p_rec.add_argument("-n", "--num-frames", type=int, default=200, help="采集帧数（默认 200）")
    p_rec.add_argument("--no-auto-label", action="store_true", help="关闭自动伪标注（写入默认直行占位标签）")
    p_rec.add_argument("--no-pretrained", action="store_true", help="自动标注时不下载预训练权重")

    # 5. train
    p_train = sub.add_parser("train", help="使用采集到的数据训练 PyTorch 端到端 FSDNet 模型")
    p_train.add_argument("-d", "--data-dir", required=True, help="包含 labels.csv 的数据集目录")
    p_train.add_argument("-o", "--output", default="checkpoints/fsdnet.pt", help="模型权重保存路径")
    p_train.add_argument("--epochs", type=int, default=10, help="训练轮数（默认 10）")
    p_train.add_argument("--batch-size", type=int, default=16, help="批大小（默认 16）")
    p_train.add_argument("--lr", type=float, default=1e-3, help="学习率（默认 1e-3）")
    p_train.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="训练设备")

    # 6. download
    p_dl = sub.add_parser("download", help="一键下载开源 PyTorch 自动驾驶预训练模型（.pt）")
    p_dl.add_argument(
        "model",
        nargs="?",
        default=None,
        help="要下载的模型名（twinlitenet | yolopv2 | ssdlite | all）",
    )
    p_dl.add_argument("--list", action="store_true", help="列出所有可下载的开源预训练模型")
    p_dl.add_argument("-o", "--output-dir", default="checkpoints", help="模型保存目录（默认 checkpoints）")
    p_dl.add_argument("--force", action="store_true", help="强制重新下载覆盖已有文件")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose)

    if args.command == "cameras":
        cams = list_available_cameras()
        if not cams:
            print("未检测到可用的本地摄像头。可使用 `myfsd demo` 运行合成道路演示。")
            return 1
        print(f"共检测到 {len(cams)} 个可用本地摄像头：")
        for item in cams:
            print(f"  - backend={item['backend']:10s} source={item['source']}  ({item['name']})")
        return 0

    if args.command == "run":
        cfg = load_config(args.config)
        _apply_common_overrides(cfg, args)
        run_fsd(cfg)
        return 0

    if args.command == "demo":
        cfg = load_config(None)
        cfg.camera.backend = "synthetic"
        cfg.runtime.display = args.display
        cfg.runtime.web_port = args.port
        cfg.runtime.max_frames = args.max_frames
        if args.save_video:
            cfg.runtime.save_video = args.save_video
        if args.no_pretrained:
            cfg.perception.detector_pretrained = False
        run_fsd(cfg)
        return 0

    if args.command == "record":
        cfg = load_config(args.config)
        _apply_common_overrides(cfg, args)
        record_dataset(
            cfg=cfg,
            output_dir=args.output,
            num_frames=args.num_frames,
            auto_label=not args.no_auto_label,
        )
        return 0

    if args.command == "train":
        train_fsdnet(
            data_dir=args.data_dir,
            output_checkpoint=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
        )
        return 0

    if args.command == "download":
        specs = list_open_models()
        if args.list or not args.model:
            print("支持一键下载的开源 PyTorch 自动驾驶模型：")
            for sp in specs:
                print(
                    f"  - {sp.key:12s} | {sp.name} | {sp.size_mb:5.1f} MB | {sp.license}\n"
                    f"      任务: {sp.task}（数据集: {sp.dataset}）\n"
                    f"      说明: {sp.description}"
                )
            print("\n用法示例: myfsd download twinlitenet")
            return 0

        targets = [sp.key for sp in specs] if args.model.lower() == "all" else [args.model]
        for key in targets:
            saved = download_model(key, output_dir=args.output_dir, force=args.force)
            print(f"已就绪: {saved}")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
