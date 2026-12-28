from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import matrix_from_euler

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def sample_imu_bias(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, max_angle_deg: float = 2.0):
    """Per-episode random IMU mounting error (roll/pitch), read by the *_biased observations."""
    if not hasattr(env, "_imu_bias_rot"):
        env._imu_bias_rot = torch.eye(3, device=env.device).repeat(env.num_envs, 1, 1)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    a = torch.deg2rad(torch.tensor(max_angle_deg, device=env.device))
    euler = torch.zeros(len(env_ids), 3, device=env.device)
    euler[:, :2] = torch.empty(len(env_ids), 2, device=env.device).uniform_(-1.0, 1.0) * a
    env._imu_bias_rot[env_ids] = matrix_from_euler(euler, "XYZ")
