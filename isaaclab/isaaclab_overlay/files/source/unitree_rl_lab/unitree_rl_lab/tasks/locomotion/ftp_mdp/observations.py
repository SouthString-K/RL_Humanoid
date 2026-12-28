from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def gait_phase(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """sin/cos of the command term's gait clock (frozen while standing)."""
    phase = env.command_manager.get_term(command_name).phase
    return torch.stack([torch.sin(2 * torch.pi * phase), torch.cos(2 * torch.pi * phase)], dim=1)


def feet_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return (sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0).float()


def _imu_rot(env: ManagerBasedRLEnv) -> torch.Tensor | None:
    return getattr(env, "_imu_bias_rot", None)


def projected_gravity_biased(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Projected gravity as seen by an IMU with a small mounting error (see events.sample_imu_bias)."""
    g = env.scene[asset_cfg.name].data.projected_gravity_b
    R = _imu_rot(env)
    return g if R is None else torch.bmm(R, g.unsqueeze(-1)).squeeze(-1)


def base_ang_vel_biased(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    w = env.scene[asset_cfg.name].data.root_ang_vel_b
    R = _imu_rot(env)
    return w if R is None else torch.bmm(R, w.unsqueeze(-1)).squeeze(-1)


def urgency(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Emergency flag (0 / 1) of the velocity command term."""
    return env.command_manager.get_term(command_name).urgency.unsqueeze(1)
