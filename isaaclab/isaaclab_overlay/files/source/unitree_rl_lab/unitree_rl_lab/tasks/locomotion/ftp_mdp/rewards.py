from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse

from .commands import BACKSTEP, SIDESTEP

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _cmd(env: ManagerBasedRLEnv, command_name: str):
    return env.command_manager.get_term(command_name)


def _urgency_scale(env: ManagerBasedRLEnv, command_name: str, urgent_scale: float) -> torch.Tensor:
    """1 normally, `urgent_scale` during an emergency."""
    return 1.0 + (urgent_scale - 1.0) * _cmd(env, command_name).urgency


def _rate(env: ManagerBasedRLEnv, key: str, x: torch.Tensor, min_steps: int = 2) -> torch.Tensor:
    """Finite-difference time derivative over one policy step; previous value is kept on env under `key`.
    Zero for the first `min_steps` steps of an episode (previous value belongs to the last episode)."""
    prev = getattr(env, key, None)
    if prev is None:
        prev = x.clone()
    d = (x - prev) / env.step_dt
    setattr(env, key, x.clone())
    return d * (env.episode_length_buf > min_steps).view(-1, *([1] * (x.dim() - 1)))


def gait_phase_contact(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, stance_ratio: float = 0.55, command_name: str = "base_velocity"
) -> torch.Tensor:
    """+1 per foot whose contact state matches the gait clock (stance <-> contact). Off while standing,
    so in-place turning (non-standing) is still rewarded for stepping. Off while emergency braking:
    catch steps should not follow the clock."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    cmd = _cmd(env, command_name)
    stance = cmd.leg_phase() < stance_ratio
    reward = (~(stance ^ contact)).float().sum(dim=1)
    return reward * (~cmd.standing) * (~cmd.braking)


def stand_still(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """While standing: penalise leg joint motion and any foot in the air."""
    asset = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    qvel = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
    air = (sensor.data.current_contact_time[:, sensor_cfg.body_ids] <= 0).float().sum(dim=1)
    return (0.01 * qvel + air) * _cmd(env, command_name).standing


def joint_deviation_hips_gated(
    env: ManagerBasedRLEnv,
    roll_cfg: SceneEntityCfg,
    yaw_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    vy_scale: float = 0.3,
    wz_scale: float = 0.6,
    min_scale: float = 0.2,
) -> torch.Tensor:
    """L1 hip roll / yaw deviation, relaxed while side-stepping (roll) or turning (yaw):
    those are the joints the gait needs then."""
    asset = env.scene[roll_cfg.name]
    q, q0 = asset.data.joint_pos, asset.data.default_joint_pos
    roll = torch.sum(torch.abs(q[:, roll_cfg.joint_ids] - q0[:, roll_cfg.joint_ids]), dim=1)
    yaw = torch.sum(torch.abs(q[:, yaw_cfg.joint_ids] - q0[:, yaw_cfg.joint_ids]), dim=1)
    cmd = _cmd(env, command_name).command
    k_roll = torch.clamp(1.0 - torch.abs(cmd[:, 1]) / vy_scale, min_scale, 1.0)
    k_yaw = torch.clamp(1.0 - torch.abs(cmd[:, 2]) / wz_scale, min_scale, 1.0)
    return roll * k_roll + yaw * k_yaw


def yaw_acc_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    urgent_scale: float = 1.0,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Squared base yaw acceleration (finite difference over one policy step): stepwise yaw jerks.
    Scaled by `urgent_scale` during an emergency."""
    wz = env.scene[asset_cfg.name].data.root_ang_vel_b[:, 2]
    prev = getattr(env, "_prev_wz", None)
    if prev is None:
        prev = wz.clone()
    acc = (wz - prev) / env.step_dt
    env._prev_wz = wz.clone()
    # first step after a reset compares against the previous episode
    return torch.square(acc) * (env.episode_length_buf > 1) * _urgency_scale(env, command_name, urgent_scale)


# ---------------------------------------------------------------- emergency (S6)
def flat_orientation_l2_u(
    env: ManagerBasedRLEnv, urgent_scale: float = 1.0, command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:  # fmt: skip
    """flat_orientation_l2, scaled by `urgent_scale` during an emergency."""
    return base_mdp.flat_orientation_l2(env, asset_cfg) * _urgency_scale(env, command_name, urgent_scale)


def ang_vel_xy_l2_u(
    env: ManagerBasedRLEnv, urgent_scale: float = 1.0, command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:  # fmt: skip
    """ang_vel_xy_l2, scaled by `urgent_scale` during an emergency."""
    return base_mdp.ang_vel_xy_l2(env, asset_cfg) * _urgency_scale(env, command_name, urgent_scale)


def action_rate_l2_u(env: ManagerBasedRLEnv, urgent_scale: float = 1.0, command_name: str = "base_velocity") -> torch.Tensor:
    """action_rate_l2, scaled by `urgent_scale` during an emergency."""
    return base_mdp.action_rate_l2(env) * _urgency_scale(env, command_name, urgent_scale)


def emergency_react(
    env: ManagerBasedRLEnv, window: float = 0.1, command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:  # fmt: skip
    """Speed still carried along the pre-trigger direction of motion during the first `window` s: react at once."""
    cmd = _cmd(env, command_name)
    v = env.scene[asset_cfg.name].data.root_lin_vel_w[:, :2]
    along = torch.clamp(torch.sum(v * cmd.emg_dir_w, dim=1), min=0.0)
    return along * ((cmd.urgency > 0) & (cmd.emg_elapsed < window))


def emergency_brake_stop(
    env: ManagerBasedRLEnv, ang_weight: float = 0.1, command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:  # fmt: skip
    """While braking: any remaining base motion (stop quickly)."""
    data = env.scene[asset_cfg.name].data
    moving = torch.sum(torch.square(data.root_lin_vel_w[:, :2]), dim=1) + ang_weight * torch.square(data.root_ang_vel_w[:, 2])
    return moving * _cmd(env, command_name).braking


def emergency_track_lin_vel(
    env: ManagerBasedRLEnv, std: float, command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:  # fmt: skip
    """exp tracking of the back-step / side-step command."""
    cmd = _cmd(env, command_name)
    err = torch.sum(torch.square(cmd.command[:, :2] - env.scene[asset_cfg.name].data.root_lin_vel_b[:, :2]), dim=1)
    return torch.exp(-err / std**2) * ((cmd.emg_type == BACKSTEP) | (cmd.emg_type == SIDESTEP))


def emergency_base_lin_acc(
    env: ManagerBasedRLEnv, max_acc: float = 10.0, brake_scale: float = 0.5, command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:  # fmt: skip
    """Squared horizontal base acceleration during an emergency (lighter while braking: room to decelerate).
    Clipped at `max_acc` (pushes / contacts give single-step spikes)."""
    cmd = _cmd(env, command_name)
    acc = _rate(env, "_emg_acc_v", env.scene[asset_cfg.name].data.root_lin_vel_w[:, :2])
    a2 = torch.square(torch.clamp(torch.norm(acc, dim=1), max=max_acc))
    return a2 * cmd.urgency * (1.0 - (1.0 - brake_scale) * cmd.braking.float())


def emergency_base_jerk(
    env: ManagerBasedRLEnv, max_jerk: float = 200.0, command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:  # fmt: skip
    """Squared horizontal base jerk during an emergency: deceleration builds up smoothly instead of a jolt."""
    acc = _rate(env, "_emg_jerk_v", env.scene[asset_cfg.name].data.root_lin_vel_w[:, :2])
    jerk = _rate(env, "_emg_jerk_a", acc, min_steps=3)
    return torch.square(torch.clamp(torch.norm(jerk, dim=1), max=max_jerk)) * _cmd(env, command_name).urgency


def emergency_hand_lin_acc(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, max_acc: float = 20.0, command_name: str = "base_velocity"
) -> torch.Tensor:
    """Squared palm linear acceleration (world), summed over hands, during an emergency: held objects do not swing."""
    acc = _rate(env, "_emg_hand_v", env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids])
    a2 = torch.square(torch.clamp(torch.norm(acc, dim=-1), max=max_acc))
    return torch.sum(a2, dim=1) * _cmd(env, command_name).urgency


def emergency_hand_tilt(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str = "base_velocity"
) -> torch.Tensor:
    """Change of the gravity direction seen in each palm frame since the trigger (~ tilt angle^2, yaw-free):
    a tray stays level, a bottle stays upright."""
    urgent = _cmd(env, command_name).urgency > 0
    q = env.scene[asset_cfg.name].data.body_quat_w[:, asset_cfg.body_ids]
    g = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(q.shape[:-1] + (3,))
    g = quat_apply_inverse(q.reshape(-1, 4), g.reshape(-1, 3)).view(g.shape)
    ref = getattr(env, "_emg_hand_g_ref", None)
    if ref is None:
        ref = g.clone()
    # reference = palm attitude on the last step before the trigger
    env._emg_hand_g_ref = torch.where(urgent.view(-1, 1, 1), ref, g)
    return torch.sum(torch.square(g - env._emg_hand_g_ref), dim=(1, 2)) * urgent
