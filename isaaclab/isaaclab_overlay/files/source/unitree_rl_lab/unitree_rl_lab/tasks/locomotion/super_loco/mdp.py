"""super_loco 观测与奖励（方案 4.2 / 4.6）。

奖励 R = w1 R_tracking + w2 R_agility + w3 R_progress - R_reg：
  R_tracking  标准指数型速度跟踪（vx, vy, wz）
  R_agility   (b) 对激进加速度参考斜坡 v_ref 的跟踪（默认）；(a) 进入 eps 带时的一次性奖励 1 - t_resp / T_w（可切换）
  R_progress  沿指令方向的有效运动，按指令幅值归一化并截断到 [-1, 1]，防止原地抖动刷分
  R_reg       力矩 / 能耗 / 动作变化率等；动作变化率、关节加速度、偏航加速度在转换窗口内乘 window_scale，步态项乘 window_gait_scale
  v3 去漂移（只在转换窗口外非零）：低通速度偏差惩罚、航向保持、路径保持；v3 R_progress 补充：窗口内朝目标速度的逼近率
稳定性（滑移 / 力矩 / 姿态 / 跌倒）不在奖励里，作为 CaT 约束（learning/constraints.py）。
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from ..ftp_mdp.rewards import gait_phase_contact, yaw_acc_l2

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from .commands import TransitionCommand


def _cmd(env, name="base_velocity") -> TransitionCommand:
    return env.command_manager.get_term(name)


# ---------------------------------------------------------------- observations
def prev_command(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """c_{t-1}: the command in effect before the last switch."""
    return _cmd(env, command_name).prev_cmd


def command_delta(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Δc = c_t - c_{t-1}."""
    c = _cmd(env, command_name)
    return c.vel_command_b - c.prev_cmd


def intent(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Short-horizon intent: the command 0.3 s ahead; zero when masked."""
    return _cmd(env, command_name).intent


def intent_mask(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    return _cmd(env, command_name).intent_mask


def velocity_reference(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    return _cmd(env, command_name).v_ref


def heading_error(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Deployable: IMU yaw - yaw integrated from the commanded yaw rate since the last transition window (with IMU drift)."""
    return _cmd(env, command_name).head_err_obs.unsqueeze(1)


def heading_error_true(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    return _cmd(env, command_name).head_err.unsqueeze(1)


def path_error(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Privileged: (along, cross) offset from the commanded path [m], clipped."""
    return _cmd(env, command_name).path_err.clamp(-1.0, 1.0)


def velocity_bias(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Privileged: low-pass (one gait period) velocity error."""
    return _cmd(env, command_name).vel_err_lp


# ---------------------------------------------------------------- rewards
def _vel_yaw(env, asset_cfg=SceneEntityCfg("robot")) -> torch.Tensor:
    d = env.scene[asset_cfg.name].data
    v = quat_apply_inverse(yaw_quat(d.root_quat_w), d.root_lin_vel_w)[:, :2]
    return torch.cat([v, d.root_ang_vel_b[:, 2:3]], dim=1)


def agility_ref_lin(env: ManagerBasedRLEnv, std: float, command_name: str = "base_velocity") -> torch.Tensor:
    """R_agility (b), linear: exp tracking of the aggressive reference ramp."""
    err = torch.sum(torch.square(_cmd(env, command_name).v_ref[:, :2] - _vel_yaw(env)[:, :2]), dim=1)
    return torch.exp(-err / std**2)


def agility_ref_yaw(env: ManagerBasedRLEnv, std: float, command_name: str = "base_velocity") -> torch.Tensor:
    err = torch.square(_cmd(env, command_name).v_ref[:, 2] - _vel_yaw(env)[:, 2])
    return torch.exp(-err / std**2)


def agility_sparse(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """R_agility (a): 1 - t_resp / T_w once, at the step the eps band is reached (and held)."""
    return _cmd(env, command_name).agility_bonus


def velocity_bias_lin(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Persistent planar velocity error (low-passed over a gait period, so the gait sway is not penalised)."""
    return _cmd(env, command_name).vel_err_lp[:, :2].square().sum(1)


def velocity_bias_yaw(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    return _cmd(env, command_name).vel_err_lp[:, 2].square()


def heading_hold(env: ManagerBasedRLEnv, clip: float = 0.5, command_name: str = "base_velocity") -> torch.Tensor:
    return _cmd(env, command_name).head_err.clamp(-clip, clip).square()


def path_hold(env: ManagerBasedRLEnv, clip: float = 0.5, command_name: str = "base_velocity") -> torch.Tensor:
    return _cmd(env, command_name).path_err.norm(dim=1).clamp(max=clip).square()


def approach(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """R_progress, transition part: rate at which the (smoothed) velocity error shrinks inside a window; also pays braking."""
    return _cmd(env, command_name).approach


def progress(env: ManagerBasedRLEnv, min_lin: float = 0.05, min_yaw: float = 0.1, command_name: str = "base_velocity") -> torch.Tensor:
    """R_progress: motion along the commanded direction / commanded magnitude, clipped to [-1, 1];
    averaged over the commanded components (planar, yaw). Zero for a stop command."""
    c = _cmd(env, command_name).vel_command_b
    v = _vel_yaw(env)
    n = c[:, :2].norm(dim=1)
    lin_on = n > min_lin
    lin = torch.clamp((v[:, :2] * c[:, :2]).sum(1) / n.clamp(min=1e-6) ** 2, -1.0, 1.0)
    yaw_on = c[:, 2].abs() > min_yaw
    yaw = torch.clamp(v[:, 2] / torch.where(yaw_on, c[:, 2], torch.ones_like(c[:, 2])), -1.0, 1.0)
    num = lin * lin_on + yaw * yaw_on
    den = lin_on.float() + yaw_on.float()
    return torch.where(den > 0, num / den.clamp(min=1), torch.zeros_like(num))


def _k(env, command_name):
    return _cmd(env, command_name).transition_scale()


def action_rate_l2_w(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    return base_mdp.action_rate_l2(env) * _k(env, command_name)


def joint_acc_l2_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), command_name: str = "base_velocity") -> torch.Tensor:
    return base_mdp.joint_acc_l2(env, asset_cfg) * _k(env, command_name)


def yaw_acc_l2_w(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    return yaw_acc_l2(env) * _k(env, command_name)


def gait_w(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, stance_ratio: float = 0.55, command_name: str = "base_velocity") -> torch.Tensor:
    """Gait-clock contact reward x window scale; off for a zero command (catch steps are not paid)."""
    c = _cmd(env, command_name)
    moving = ~c._in_deadzone(c.vel_command_b)
    return gait_phase_contact(env, sensor_cfg, stance_ratio, command_name) * c.transition_scale(gait=True) * moving
