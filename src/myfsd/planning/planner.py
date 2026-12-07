"""行为规划、安全防碰撞（AEB/ACC）与 PID 横纵向控制器。"""

from __future__ import annotations

from typing import Optional

import numpy as np

from myfsd.config import ControlConfig, PlannerConfig
from myfsd.types import ControlCommand, Detection, PerceptionOutput


class PIDController:
    """带积分限幅的离散 PID 控制器。"""

    def __init__(self, kp: float, ki: float, kd: float, integral_limit: float = 0.5) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.integral_limit = float(integral_limit)
        self._integral = 0.0
        self._prev_error: Optional[float] = None

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = None

    def step(self, error: float, dt: float) -> float:
        dt = max(1e-3, float(dt))
        self._integral = float(
            np.clip(self._integral + error * dt, -self.integral_limit, self.integral_limit)
        )
        derivative = 0.0 if self._prev_error is None else (error - self._prev_error) / dt
        self._prev_error = error
        return self.kp * error + self.ki * self._integral + self.kd * derivative


class DrivingPlanner:
    """
    结合感知结果（前方目标距离、交通标志、车道偏移与可选 PyTorch FSDNet 端到端策略），
    生成平滑且带安全底线约束的车辆控制指令。
    """

    def __init__(self, planner_cfg: PlannerConfig, control_cfg: ControlConfig) -> None:
        self.planner_cfg = planner_cfg
        self.control_cfg = control_cfg
        self.steer_pid = PIDController(control_cfg.kp, control_cfg.ki, control_cfg.kd)
        self._prev_steer = 0.0

    @staticmethod
    def _find_closest_in_path(detections: list[Detection]) -> Optional[Detection]:
        candidates = [
            d
            for d in detections
            if d.in_ego_path
            and d.distance_m is not None
            and d.label in {"person", "bicycle", "car", "motorcycle", "bus", "truck", "dog"}
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda d: d.distance_m if d.distance_m is not None else 999.0)

    def plan(self, perception: PerceptionOutput, dt: float = 0.05) -> ControlCommand:
        # 1. 横向控制：融合车道线 PID 与（如有）PyTorch FSDNet 端到端转向策略
        lane_steer = self.steer_pid.step(perception.lane.lateral_offset_norm, dt)
        if perception.policy is not None:
            if perception.lane.confidence > 0.5:
                raw_steer = 0.65 * perception.policy.steering_norm + 0.35 * lane_steer
            else:
                raw_steer = perception.policy.steering_norm
        else:
            raw_steer = lane_steer if perception.lane.confidence > 0.0 else 0.0

        raw_steer = float(np.clip(raw_steer, -1.0, 1.0))
        alpha = float(np.clip(self.planner_cfg.steering_smoothing, 0.05, 1.0))
        steer_norm = alpha * raw_steer + (1.0 - alpha) * self._prev_steer
        self._prev_steer = steer_norm
        steer_deg = steer_norm * float(self.control_cfg.max_steer_deg)

        # 2. 纵向控制与安全状态机（AEB 紧急制动 > 停车标志 > ACC 跟车 > 巡航）
        lead = self._find_closest_in_path(perception.detections)
        lead_dist = lead.distance_m if lead is not None else None
        has_stop_sign = any(
            d.label == "stop_sign" and (d.distance_m is None or d.distance_m <= 14.0)
            for d in perception.detections
        )

        cruise = float(self.planner_cfg.cruise_speed_kmh)
        safe_d = float(self.planner_cfg.safe_distance_m)
        emerg_d = float(self.planner_cfg.emergency_distance_m)

        if lead is not None and lead_dist is not None and lead_dist <= emerg_d:
            return ControlCommand(
                steering_norm=steer_norm,
                steering_deg=steer_deg,
                throttle=0.0,
                brake=1.0,
                target_speed_kmh=0.0,
                state="AEB_STOP",
                lead_distance_m=lead_dist,
                reason=f"前方 {lead.label} 距离 {lead_dist:.1f}m，触发 AEB 紧急制动",
            )

        if has_stop_sign:
            return ControlCommand(
                steering_norm=steer_norm,
                steering_deg=steer_deg,
                throttle=0.0,
                brake=0.75,
                target_speed_kmh=0.0,
                state="AEB_STOP",
                lead_distance_m=lead_dist,
                reason="检测到 STOP 停车标志，减速停车",
            )

        if lead is not None and lead_dist is not None and lead_dist <= safe_d:
            ratio = float(np.clip((lead_dist - emerg_d) / max(1.0, safe_d - emerg_d), 0.0, 1.0))
            target_speed = round(cruise * ratio, 1)
            throttle = round(0.35 * ratio, 3)
            brake = round(0.45 * (1.0 - ratio), 3)
            return ControlCommand(
                steering_norm=steer_norm,
                steering_deg=steer_deg,
                throttle=throttle,
                brake=brake,
                target_speed_kmh=target_speed,
                state="FOLLOWING",
                lead_distance_m=lead_dist,
                reason=f"自适应跟车: 前方 {lead.label} ({lead_dist:.1f}m)",
            )

        # 无近距障碍物时，若存在端到端策略则参考其纵向油门/刹车，否则平稳巡航
        if perception.policy is not None:
            throttle = float(np.clip(perception.policy.throttle, 0.0, 1.0))
            brake = float(np.clip(perception.policy.brake, 0.0, 1.0))
            target_speed = round(cruise * max(0.0, throttle - brake), 1)
            state = "FSD_POLICY"
            reason = "PyTorch FSDNet 端到端策略控制"
        else:
            # 弯道降速保护
            curve_factor = max(0.55, 1.0 - 0.45 * abs(steer_norm))
            target_speed = round(cruise * curve_factor, 1)
            throttle = round(0.55 * curve_factor, 3)
            brake = 0.0
            state = "LANE_KEEP" if perception.lane.confidence > 0.0 else "CRUISING"
            reason = "车道保持巡航" if state == "LANE_KEEP" else "自由巡航（未检测到清晰车道线）"

        return ControlCommand(
            steering_norm=steer_norm,
            steering_deg=steer_deg,
            throttle=throttle,
            brake=brake,
            target_speed_kmh=target_speed,
            state=state,
            lead_distance_m=lead_dist,
            reason=reason,
        )
