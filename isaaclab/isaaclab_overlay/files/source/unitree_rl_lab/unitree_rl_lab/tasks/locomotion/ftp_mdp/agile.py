"""S6A agile velocity response: one policy, no skills.

Command "categories" only shape the command sequence (step / stop / reverse / dodge / jitter / combo ...);
the policy never sees them and no reward depends on them. "Fast" is defined once, for every command change,
by a reference velocity `v_ref` that chases the command at the max feasible acceleration `a_max`
(curriculum-controlled). v_ref is a critic-only observation.

Rewards here: v_ref tracking, error-progress shaping, transient-scaled smoothness terms (scale k from
|cmd - v_ref|: 1 in steady state, down to k_min right after a command change), torque-limit penalty.
Gait clock freezes only once the robot has actually settled (zero command + slow + both feet down).
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .commands import LOW, SIDE, SMOOTH, TURN, WALK, GaitVelocityCommand, GaitVelocityCommandCfg
from .rewards import gait_phase_contact, yaw_acc_l2

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

START, STOP, REVERSE, DODGE, JITTER, COMBO = 6, 7, 8, 9, 10, 11
CATEGORY_NAMES = ("walk", "turn", "stand", "low", "smooth", "side", "start", "stop", "reverse", "dodge", "jitter", "combo")


class AgileVelocityCommand(GaitVelocityCommand):
    cfg: AgileVelocityCommandCfg

    def __init__(self, cfg: AgileVelocityCommandCfg, env):
        super().__init__(cfg, env)
        n = self.num_envs
        self._probs = torch.tensor([cfg.category_probs.get(k, 0.0) for k in CATEGORY_NAMES], device=self.device)
        self.v_ref = torch.zeros(n, 3, device=self.device)
        self._return_cmd = torch.zeros(n, 3, device=self.device)
        self._pending_return = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._jitter = torch.zeros(n, 3, device=self.device)
        self.a_max = list(cfg.a_max_init)  # [lin m/s^2, yaw rad/s^2], raised by the curriculum
        self._feet_ids = None
        self._zero_time = torch.zeros(n, device=self.device)  # s the command has been in the stand dead-zone

    # ------------------------------------------------------------ helpers
    def transient_scale(self) -> torch.Tensor:
        """1 in steady state (v_ref caught up with the command), down to k_min right after a command change."""
        c = self.cfg
        d = self.vel_command_b - self.v_ref
        x = torch.maximum(torch.norm(d[:, :2], dim=1) / c.k_lin_scale, torch.abs(d[:, 2]) / c.k_ang_scale)
        return torch.clamp(1.0 - x, c.k_min, 1.0)

    def _both_feet_down(self) -> torch.Tensor:
        sensor = self._env.scene.sensors[self.cfg.sensor_name]
        if self._feet_ids is None:
            self._feet_ids = sensor.find_bodies(self.cfg.feet_body_names)[0]
        return torch.all(sensor.data.current_contact_time[:, self._feet_ids] > 0, dim=1)

    # ------------------------------------------------------------ overrides
    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            env_ids = slice(None)
        self._pending_return[env_ids] = False
        self._jitter[env_ids] = 0.0
        self._zero_time[env_ids] = 0.0
        self.vel_command_b[env_ids] = 0.0  # reverse / dodge read the current command
        out = super().reset(env_ids)
        self.v_ref[env_ids] = 0.0  # robot starts at rest
        self.standing[env_ids] = self._in_deadzone(self.vel_command_b[env_ids])
        return out

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = len(env_ids)
        if n == 0:
            return
        c, r = self.cfg, self.cfg.ranges
        dev = self.device
        u = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)  # noqa: E731
        sgn = lambda: torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)  # noqa: E731
        x_lo, x_hi = r.lin_vel_x
        y_max = max(abs(r.lin_vel_y[0]), abs(r.lin_vel_y[1]))
        w_max = max(abs(r.ang_vel_z[0]), abs(r.ang_vel_z[1]))

        cat = torch.multinomial(self._probs, n, replacement=True)
        cur = self.vel_command_b[env_ids].clone()
        tgt = torch.zeros(n, 3, device=dev)
        # walk / smooth / jitter base: uniform in the current ranges
        walk = torch.stack([u(x_lo, x_hi), u(*r.lin_vel_y), u(*r.ang_vel_z)], dim=1)
        m = (cat == WALK) | (cat == SMOOTH) | (cat == JITTER)
        tgt[m] = walk[m]
        # in-place turn
        m = cat == TURN
        tgt[m, 2] = (sgn() * u(c.turn_min_wz, max(w_max, c.turn_min_wz + 0.05)))[m]
        # low speed, random heading
        m = cat == LOW
        ang, spd = u(-torch.pi, torch.pi), u(*c.low_speed_range)
        tgt[m] = torch.stack([spd * torch.cos(ang), spd * torch.sin(ang), u(-c.stand_ang_threshold, c.stand_ang_threshold)], 1)[m]
        # pure side-step
        m = cat == SIDE
        tgt[m, 1] = (sgn() * u(c.side_min_vy, max(y_max, c.side_min_vy + 0.05)))[m]
        # start: jump to a high speed (mostly forward)
        fwd = torch.rand(n, device=dev) < 0.7
        hi = torch.stack(
            [torch.where(fwd, u(0.5 * x_hi, x_hi), u(x_lo, 0.5 * x_lo)), 0.3 * u(-y_max, y_max), 0.3 * u(-w_max, w_max)], 1
        )
        m = cat == START
        tgt[m] = hi[m]
        # stop: zero (already)
        # reverse: flip the current command; from (near) standing use a negated high-speed sample
        small = (torch.norm(cur[:, :2], dim=1) + 0.3 * torch.abs(cur[:, 2])) < 0.2
        rev = torch.where(small.unsqueeze(1), -hi, -cur)
        m = cat == REVERSE
        tgt[m] = rev[m]
        # dodge: short lateral burst on top of the current command, then back to it
        dodge = cur.clone()
        dodge[:, 1] = sgn() * u(0.5 * y_max, y_max)
        m = cat == DODGE
        tgt[m] = dodge[m]
        # combo: fast forward + sharp turn
        combo = torch.stack([u(0.3, x_hi), torch.zeros(n, device=dev), sgn() * u(0.5 * w_max, w_max)], 1)
        m = cat == COMBO
        tgt[m] = combo[m]
        # a finished dodge returns to the command it interrupted
        ret = self._pending_return[env_ids]
        tgt[ret] = self._return_cmd[env_ids[ret]]
        cat[ret] = WALK

        tgt[:, 0].clamp_(x_lo, x_hi)
        tgt[:, 1].clamp_(-y_max, y_max)
        tgt[:, 2].clamp_(-w_max, w_max)
        tgt[self._in_deadzone(tgt)] = 0.0

        new_dodge = cat == DODGE
        self._return_cmd[env_ids[new_dodge]] = cur[new_dodge]
        self._pending_return[env_ids] = new_dodge
        self._jitter[env_ids] = 0.0
        # hold times: agile segments are short
        hold = self.time_left[env_ids]
        hold = torch.where((cat == START) | (cat == REVERSE) | (cat == COMBO), u(*c.agile_hold_range), hold)
        hold = torch.where(cat == STOP, u(*c.stop_hold_range), hold)
        hold = torch.where(cat == DODGE, u(*c.dodge_hold_range), hold)
        self.time_left[env_ids] = hold

        self.target[env_ids] = tgt
        self.category[env_ids] = cat
        jump = env_ids[cat != SMOOTH]
        self.vel_command_b[jump] = self.target[jump]

    def _update_command(self):
        c, dt = self.cfg, self._env.step_dt
        smooth = self.category == SMOOTH
        if torch.any(smooth):
            step = torch.tensor([c.smooth_lin_acc, c.smooth_lin_acc, c.smooth_ang_acc], device=self.device) * dt
            delta = torch.clamp(self.target - self.vel_command_b, -step, step)
            self.vel_command_b[smooth] += delta[smooth]
            dz = smooth & self._in_deadzone(self.vel_command_b) & self._in_deadzone(self.target)
            self.vel_command_b[dz] = 0.0
        jit = self.category == JITTER
        if torch.any(jit):
            redraw = jit & (torch.rand(self.num_envs, device=self.device) < c.jitter_hz * dt)
            amp = torch.tensor([c.jitter_lin, c.jitter_lin, c.jitter_ang], device=self.device)
            noise = (torch.rand(self.num_envs, 3, device=self.device) * 2.0 - 1.0) * amp
            self._jitter = torch.where(redraw.unsqueeze(1), noise, self._jitter)
            self.vel_command_b[jit] = (self.target + self._jitter)[jit]
        # reference velocity: chase the command at the max feasible acceleration
        a = torch.tensor([self.a_max[0], self.a_max[0], self.a_max[1]], device=self.device) * dt
        self.v_ref += torch.clamp(self.vel_command_b - self.v_ref, -a, a)
        # gait clock freezes once actually settled (an e-stop mid-stride keeps stepping), or at the latest
        # `settle_timeout` s after the command went to zero (else "keep marching" is a stable exploit)
        dz = self._in_deadzone(self.vel_command_b)
        self._zero_time = torch.where(dz, self._zero_time + dt, torch.zeros_like(self._zero_time))
        data = self.robot.data
        settled = (
            (torch.norm(data.root_lin_vel_b[:, :2], dim=1) < c.settle_lin)
            & (torch.abs(data.root_ang_vel_b[:, 2]) < c.settle_ang)
            & self._both_feet_down()
        )
        self.standing = dz & (self.standing | settled | (self._zero_time > c.settle_timeout))


@configclass
class AgileVelocityCommandCfg(GaitVelocityCommandCfg):
    class_type: type = AgileVelocityCommand

    limit_ranges: GaitVelocityCommandCfg.Ranges = MISSING
    category_probs: dict = {
        "walk": 0.125, "turn": 0.10, "stand": 0.125, "low": 0.05, "smooth": 0.05, "side": 0.05,
        "start": 0.10, "stop": 0.10, "reverse": 0.08, "dodge": 0.08, "jitter": 0.08, "combo": 0.06,
    }  # fmt: skip
    agile_hold_range: tuple[float, float] = (0.5, 2.0)
    stop_hold_range: tuple[float, float] = (1.0, 3.0)
    dodge_hold_range: tuple[float, float] = (0.3, 0.6)
    jitter_hz: float = 10.0
    jitter_lin: float = 0.1
    jitter_ang: float = 0.2
    a_max_init: tuple[float, float] = (1.0, 2.0)
    a_max_limit: tuple[float, float] = (2.0, 4.0)
    k_lin_scale: float = 0.5
    k_ang_scale: float = 1.0
    k_min: float = 0.3
    settle_lin: float = 0.15
    settle_ang: float = 0.3
    settle_timeout: float = 0.8
    sensor_name: str = "contact_forces"
    feet_body_names: str = ".*_ankle_roll_link"


# ---------------------------------------------------------------- observations
def velocity_reference(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """v_ref (critic only)."""
    return env.command_manager.get_term(command_name).v_ref


# ---------------------------------------------------------------- rewards
def _cmd(env, command_name):
    return env.command_manager.get_term(command_name)


def _vel_yaw(env, asset_cfg) -> torch.Tensor:
    """(N, 3): planar velocity in the yaw frame + yaw rate."""
    d = env.scene[asset_cfg.name].data
    v = quat_apply_inverse(yaw_quat(d.root_quat_w), d.root_lin_vel_w)[:, :2]
    return torch.cat([v, d.root_ang_vel_b[:, 2:3]], dim=1)


def track_ref_lin_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    err = torch.sum(torch.square(_cmd(env, command_name).v_ref[:, :2] - _vel_yaw(env, asset_cfg)[:, :2]), dim=1)
    return torch.exp(-err / std**2)


def track_ref_yaw_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    err = torch.square(_cmd(env, command_name).v_ref[:, 2] - _vel_yaw(env, asset_cfg)[:, 2])
    return torch.exp(-err / std**2)


def velocity_error_progress(
    env: ManagerBasedRLEnv, max_step: float = 0.05, ang_weight: float = 0.5, command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:  # fmt: skip
    """Potential shaping: how much |cmd - v| shrank this step (against the *current* command, so a command
    jump itself gives nothing). Dense signal while the exp kernels are still ~0 far from the target."""
    cmd = _cmd(env, command_name).command
    v = _vel_yaw(env, asset_cfg)
    prev = getattr(env, "_agile_prev_v", None)
    if prev is None:
        prev = v.clone()
    w = torch.tensor([1.0, 1.0, ang_weight], device=env.device)
    prog = torch.norm((cmd - prev) * w, dim=1) - torch.norm((cmd - v) * w, dim=1)
    env._agile_prev_v = v.clone()
    return torch.clamp(prog, -max_step, max_step) / env.step_dt * (env.episode_length_buf > 1)


def action_rate_l2_k(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    return base_mdp.action_rate_l2(env) * _cmd(env, command_name).transient_scale()


def joint_acc_l2_k(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), command_name: str = "base_velocity"
) -> torch.Tensor:
    return base_mdp.joint_acc_l2(env, asset_cfg) * _cmd(env, command_name).transient_scale()


def ang_vel_xy_l2_k(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), command_name: str = "base_velocity"
) -> torch.Tensor:
    return base_mdp.ang_vel_xy_l2(env, asset_cfg) * _cmd(env, command_name).transient_scale()


def yaw_acc_l2_k(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    return yaw_acc_l2(env) * _cmd(env, command_name).transient_scale()


def gait_phase_contact_k(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, stance_ratio: float = 0.55, command_name: str = "base_velocity"
) -> torch.Tensor:
    """Gait-clock contact reward x transient scale; off for a zero command (catch steps are free, not paid)."""
    c = _cmd(env, command_name)
    moving = ~c._in_deadzone(c.vel_command_b)
    return gait_phase_contact(env, sensor_cfg, stance_ratio, command_name) * c.transient_scale() * moving


def torque_limit_ratio(
    env: ManagerBasedRLEnv, soft_ratio: float = 0.85, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Sum over joints of how far |torque| / effort limit exceeds `soft_ratio` (PD torque before clipping)."""
    d = env.scene[asset_cfg.name].data
    ratio = torch.abs(d.computed_torque[:, asset_cfg.joint_ids]) / d.joint_effort_limits[:, asset_cfg.joint_ids]
    return torch.sum(torch.clamp(ratio - soft_ratio, 0.0, 1.0), dim=1)


# ---------------------------------------------------------------- curriculum
def _ref_ok(env, env_ids, term: str, threshold: float) -> bool:
    if len(env_ids) == 0:
        return False
    w = env.reward_manager.get_term_cfg(term).weight
    r = torch.mean(env.reward_manager._episode_sums[term][env_ids]) / env.max_episode_length_s
    return bool(r > threshold * w)


def agile_lin_levels(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], term: str = "track_ref_lin", threshold: float = 0.7,
    step: float = 0.1, acc_step: float = 0.1, command_name: str = "base_velocity",
) -> torch.Tensor:  # fmt: skip
    """Widen vx / vy ranges and raise the linear a_max while v_ref is tracked well. Returns a_max (lin)."""
    c = _cmd(env, command_name)
    if env.common_step_counter % env.max_episode_length == 0 and _ref_ok(env, env_ids, term, threshold):
        r, L = c.cfg.ranges, c.cfg.limit_ranges
        r.lin_vel_x = (max(r.lin_vel_x[0] - step, L.lin_vel_x[0]), min(r.lin_vel_x[1] + step, L.lin_vel_x[1]))
        r.lin_vel_y = (max(r.lin_vel_y[0] - step, L.lin_vel_y[0]), min(r.lin_vel_y[1] + step, L.lin_vel_y[1]))
        c.a_max[0] = min(c.a_max[0] + acc_step, c.cfg.a_max_limit[0])
    return torch.tensor(c.a_max[0], device=env.device)


def agile_ang_levels(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], term: str = "track_ref_yaw", threshold: float = 0.7,
    step: float = 0.2, acc_step: float = 0.2, command_name: str = "base_velocity",
) -> torch.Tensor:  # fmt: skip
    """Widen the wz range and raise the yaw a_max while v_ref is tracked well. Returns a_max (yaw)."""
    c = _cmd(env, command_name)
    if env.common_step_counter % env.max_episode_length == 0 and _ref_ok(env, env_ids, term, threshold):
        r, L = c.cfg.ranges, c.cfg.limit_ranges
        r.ang_vel_z = (max(r.ang_vel_z[0] - step, L.ang_vel_z[0]), min(r.ang_vel_z[1] + step, L.ang_vel_z[1]))
        c.a_max[1] = min(c.a_max[1] + acc_step, c.cfg.a_max_limit[1])
    return torch.tensor(c.a_max[1], device=env.device)
