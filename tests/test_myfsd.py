"""MyFSD 单元测试与端到端冒烟测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from myfsd.camera import SyntheticRoadCamera
from myfsd.config import CameraConfig, MyFSDConfig, load_config
from myfsd.models import MODEL_REGISTRY, list_open_models
from myfsd.perception.fsdnet import FSDMultiTaskLoss, FSDNet, FSDNetInference, preprocess_for_fsdnet
from myfsd.perception.lane import LaneDetector
from myfsd.perception.twinlitenet import TwinLiteNet, estimate_offset_from_drivable_mask
from myfsd.planning import DrivingPlanner
from myfsd.runner import run_fsd
from myfsd.training import DrivingDataset, record_dataset, train_fsdnet
from myfsd.types import Detection, LaneResult, PerceptionOutput
from myfsd.visualization import render_hud


class TestMyFSD(unittest.TestCase):
    def test_load_default_yaml_config(self) -> None:
        cfg_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
        cfg = load_config(cfg_path)
        self.assertEqual(cfg.camera.backend, "auto")
        self.assertEqual(cfg.camera.width, 640)
        self.assertEqual(cfg.runtime.display, "web")

    def test_fsdnet_forward_and_loss(self) -> None:
        model = FSDNet(input_size=(160, 320))
        x = torch.randn(2, 3, 160, 320)
        out = model(x)
        self.assertEqual(tuple(out["policy"].shape), (2, 3))
        self.assertEqual(tuple(out["drivable_logits"].shape), (2, 1, 40, 80))

        # 约束范围检查：steering ∈ [-1, 1], throttle/brake ∈ [0, 1]
        self.assertTrue(bool((out["policy"][:, 0].abs() <= 1.0).all()))
        self.assertTrue(bool((out["policy"][:, 1:] >= 0.0).all()))
        self.assertTrue(bool((out["policy"][:, 1:] <= 1.0).all()))

        loss_fn = FSDMultiTaskLoss()
        target_policy = torch.tensor([[0.1, 0.5, 0.0], [-0.2, 0.3, 0.1]])
        target_mask = torch.ones(2, 1, 40, 80)
        loss, metrics = loss_fn(out, target_policy, target_mask)
        self.assertGreater(float(loss.item()), 0.0)
        self.assertIn("total_loss", metrics)

    def test_open_model_registry_and_twinlitenet_forward(self) -> None:
        specs = list_open_models()
        keys = {s.key for s in specs}
        self.assertTrue({"twinlitenet", "yolopv2", "ssdlite"}.issubset(keys))
        self.assertIn("twinlitenet", MODEL_REGISTRY)

        model = TwinLiteNet()
        x = torch.randn(1, 3, 360, 640)
        da, ll = model(x)
        self.assertEqual(tuple(da.shape), (1, 2, 360, 640))
        self.assertEqual(tuple(ll.shape), (1, 2, 360, 640))

        # 构造偏右的可行驶区域掩膜，验证偏移方向为正（向右修偏）
        mask = np.zeros((480, 640), dtype=np.float32)
        mask[280:430, 320:560] = 1.0
        center_x, offset, conf = estimate_offset_from_drivable_mask(mask)
        self.assertGreater(center_x, 320.0)
        self.assertGreater(offset, 0.0)
        self.assertGreater(conf, 0.3)

    def test_synthetic_camera_and_lane_detector(self) -> None:
        cam = SyntheticRoadCamera(CameraConfig(backend="synthetic", width=640, height=480, fps=30))
        lane_det = LaneDetector()
        with cam:
            pkt = cam.read()
            self.assertIsNotNone(pkt)
            assert pkt is not None
            self.assertEqual(pkt.image_bgr.shape, (480, 640, 3))
            lane = lane_det.detect(pkt.image_bgr)
            self.assertGreater(lane.confidence, 0.0)

    def test_planner_aeb_and_following(self) -> None:
        cfg = MyFSDConfig()
        planner = DrivingPlanner(cfg.planner, cfg.control)

        # 近距离障碍物 -> AEB_STOP
        perc_aeb = PerceptionOutput(
            detections=[
                Detection(
                    label="car",
                    class_id=3,
                    score=0.9,
                    bbox=(260, 250, 380, 420),
                    distance_m=3.5,
                    in_ego_path=True,
                )
            ],
            lane=LaneResult(confidence=1.0, lateral_offset_norm=0.05),
        )
        cmd_aeb = planner.plan(perc_aeb, dt=0.05)
        self.assertEqual(cmd_aeb.state, "AEB_STOP")
        self.assertEqual(cmd_aeb.brake, 1.0)
        self.assertEqual(cmd_aeb.throttle, 0.0)

        # 中距离跟车 -> FOLLOWING
        perc_follow = PerceptionOutput(
            detections=[
                Detection(
                    label="car",
                    class_id=3,
                    score=0.85,
                    bbox=(280, 260, 360, 360),
                    distance_m=9.0,
                    in_ego_path=True,
                )
            ],
            lane=LaneResult(confidence=1.0, lateral_offset_norm=-0.1),
        )
        cmd_follow = planner.plan(perc_follow, dt=0.05)
        self.assertEqual(cmd_follow.state, "FOLLOWING")
        self.assertGreater(cmd_follow.target_speed_kmh, 0.0)

    def test_record_train_and_inference_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "rec"
            ckpt_path = tmp_path / "fsdnet.pt"

            cfg = MyFSDConfig()
            cfg.camera.backend = "synthetic"
            cfg.perception.detector_enabled = False

            record_dataset(cfg, output_dir=data_dir, num_frames=8, auto_label=True)
            ds = DrivingDataset(data_dir)
            self.assertEqual(len(ds), 8)

            metrics = train_fsdnet(
                data_dir=data_dir,
                output_checkpoint=ckpt_path,
                epochs=2,
                batch_size=4,
                device="cpu",
            )
            self.assertTrue(ckpt_path.exists())
            self.assertGreater(metrics["best_loss"], 0.0)

            inf = FSDNetInference(ckpt_path, device=torch.device("cpu"))
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            tensor = preprocess_for_fsdnet(dummy)
            self.assertEqual(tuple(tensor.shape), (1, 3, 160, 320))
            pred = inf.predict(dummy)
            self.assertTrue(-1.0 <= pred.steering_norm <= 1.0)
            self.assertIsNotNone(pred.drivable_mask)

            # 完整主循环集成验证（加载刚训练的权重 + HUD 渲染）
            cfg.perception.fsdnet_checkpoint = str(ckpt_path)
            cfg.runtime.display = "headless"
            cfg.runtime.max_frames = 5
            summary = run_fsd(cfg)
            self.assertEqual(summary["frames"], 5)

            hud = render_hud(dummy, PerceptionOutput(), DrivingPlanner(cfg.planner, cfg.control).plan(PerceptionOutput()), 20.0)
            self.assertEqual(hud.shape, dummy.shape)


if __name__ == "__main__":
    unittest.main()
