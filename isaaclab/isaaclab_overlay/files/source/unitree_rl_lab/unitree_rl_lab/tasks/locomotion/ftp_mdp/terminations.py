from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def physics_blowup(
    env: ManagerBasedRLEnv,
    max_root_lin_vel: float = 10.0,
    max_joint_vel: float = 100.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reset envs whose simulation diverged, before they poison the PPO batch."""
    asset = env.scene[asset_cfg.name]
    bad = torch.norm(asset.data.root_lin_vel_w, dim=1) > max_root_lin_vel
    bad |= torch.any(torch.abs(asset.data.joint_vel) > max_joint_vel, dim=1)
    bad |= ~torch.isfinite(asset.data.root_pos_w).all(dim=1)
    return bad
