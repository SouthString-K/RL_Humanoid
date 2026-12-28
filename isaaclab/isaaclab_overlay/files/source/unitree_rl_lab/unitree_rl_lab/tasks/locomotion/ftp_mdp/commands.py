"""Velocity command with categorical sampling (walk / in-place turn / stand / low speed / smooth)
and a per-env gait phase clock whose period follows the forward speed and freezes while standing.

Optional emergency events (S6, `emergency=True`): at random times the command jumps to brake / back-step /
side-step with `urgency=1`; afterwards it ramps back (smooth category) to the pre-event command."""

from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import MISSING

from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass

WALK, TURN, STAND, LOW, SMOOTH, SIDE = 0, 1, 2, 3, 4, 5
NO_EMG, BRAKE, BACKSTEP, SIDESTEP = -1, 0, 1, 2


class GaitVelocityCommand(UniformVelocityCommand):
    cfg: GaitVelocityCommandCfg

    def __init__(self, cfg: GaitVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.target = torch.zeros(self.num_envs, 3, device=self.device)
        self.category = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.phase = torch.rand(self.num_envs, device=self.device)
        self.standing = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        p = cfg.category_probs
        self._probs = torch.tensor(
            [p["walk"], p["turn"], p["stand"], p["low"], p["smooth"], p.get("side", 0.0)], device=self.device
        )
        # emergency state (all zero / NO_EMG unless cfg.emergency)
        n = self.num_envs
        self.urgency = torch.zeros(n, device=self.device)
        self.emg_type = torch.full((n,), NO_EMG, dtype=torch.long, device=self.device)
        self.emg_elapsed = torch.zeros(n, device=self.device)
        self.emg_duration = torch.zeros(n, device=self.device)
        self.emg_next = torch.full((n,), float("inf"), device=self.device)
        self.emg_dir_w = torch.zeros(n, 2, device=self.device)  # world xy direction of motion at trigger
        self._resume_target = torch.zeros(n, 3, device=self.device)
        self._emg_probs = torch.tensor(cfg.emergency_type_probs, device=self.device)

    @property
    def braking(self) -> torch.Tensor:
        return self.emg_type == BRAKE

    # -- public helpers used by obs / rewards / actions
    def period(self) -> torch.Tensor:
        c = self.cfg
        speed = torch.clamp(torch.abs(self.vel_command_b[:, 0]), 0.0, 1.0)
        return c.period_max - (c.period_max - c.period_min) * speed

    def leg_phase(self) -> torch.Tensor:
        """(N, 2) phase of left / right leg, right is offset by half a cycle."""
        return torch.stack([self.phase, (self.phase + 0.5) % 1.0], dim=1)

    # -- overrides
    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            env_ids = slice(None)
        self.phase[env_ids] = torch.rand_like(self.phase[env_ids])
        self.urgency[env_ids] = 0.0
        self.emg_type[env_ids] = NO_EMG
        if self.cfg.emergency:
            self.emg_next[env_ids] = torch.empty_like(self.emg_next[env_ids]).uniform_(*self.cfg.emergency_interval_range)
        return super().reset(env_ids)

    def compute(self, dt: float):
        super().compute(dt)
        self.phase = torch.where(self.standing, self.phase, (self.phase + dt / self.period()) % 1.0)

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = len(env_ids)
        if n == 0:
            return
        c, r = self.cfg, self.cfg.ranges
        cat = torch.multinomial(self._probs, n, replacement=True)
        tgt = torch.zeros(n, 3, device=self.device)
        u = lambda lo, hi: torch.empty(n, device=self.device).uniform_(lo, hi)  # noqa: E731
        wz_max = max(abs(r.ang_vel_z[0]), abs(r.ang_vel_z[1]))
        # walk / smooth: uniform in the (curriculum-controlled) ranges
        walk = (cat == WALK) | (cat == SMOOTH)
        tgt[:, 0] = torch.where(walk, u(*r.lin_vel_x), tgt[:, 0])
        tgt[:, 1] = torch.where(walk, u(*r.lin_vel_y), tgt[:, 1])
        tgt[:, 2] = torch.where(walk, u(*r.ang_vel_z), tgt[:, 2])
        # in-place turn
        turn = cat == TURN
        sign = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        tgt[:, 2] = torch.where(turn, sign * u(c.turn_min_wz, max(wz_max, c.turn_min_wz + 0.05)), tgt[:, 2])
        # low speed: random heading, small yaw rate
        low = cat == LOW
        ang = u(-torch.pi, torch.pi)
        spd = u(*c.low_speed_range)
        tgt[:, 0] = torch.where(low, spd * torch.cos(ang), tgt[:, 0])
        tgt[:, 1] = torch.where(low, spd * torch.sin(ang), tgt[:, 1])
        tgt[:, 2] = torch.where(low, u(-c.stand_ang_threshold, c.stand_ang_threshold), tgt[:, 2])
        # pure side-step
        side = cat == SIDE
        vy_max = max(abs(r.lin_vel_y[0]), abs(r.lin_vel_y[1]))
        sign = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        tgt[:, 0] = torch.where(side, 0.0, tgt[:, 0])
        tgt[:, 1] = torch.where(side, sign * u(c.side_min_vy, max(vy_max, c.side_min_vy + 0.05)), tgt[:, 1])
        tgt[:, 2] = torch.where(side, 0.0, tgt[:, 2])
        # samples inside the stand dead-zone become exact stand
        tgt[self._in_deadzone(tgt)] = 0.0

        # envs in an emergency keep it; the new command is where they ramp to afterwards
        emg = self.urgency[env_ids] > 0
        self._resume_target[env_ids[emg]] = tgt[emg]
        env_ids, tgt, cat = env_ids[~emg], tgt[~emg], cat[~emg]

        self.target[env_ids] = tgt
        self.category[env_ids] = cat
        # non-smooth envs jump to the new command immediately
        jump = env_ids[cat != SMOOTH]
        self.vel_command_b[jump] = self.target[jump]

    def _update_command(self):
        if self.cfg.emergency:
            self._update_emergency()
        smooth = self.category == SMOOTH
        if torch.any(smooth):
            dt = self._env.step_dt
            step = torch.tensor([self.cfg.smooth_lin_acc, self.cfg.smooth_lin_acc, self.cfg.smooth_ang_acc], device=self.device) * dt
            delta = torch.clamp(self.target - self.vel_command_b, -step, step)
            self.vel_command_b[smooth] += delta[smooth]
            # smooth ramps can pass through the dead-zone: snap to zero there
            dz = smooth & self._in_deadzone(self.vel_command_b)
            if self.cfg.emergency:
                # a ramp starting at zero (post-brake resume) would be snapped back every step (0.01 < 0.05)
                dz &= self._in_deadzone(self.target)
            self.vel_command_b[dz] = 0.0
        self.standing = self._in_deadzone(self.vel_command_b)
        # grace window: right after a trigger the gait clock keeps running so the legs can take catch steps
        self.standing &= ~((self.urgency > 0) & (self.emg_elapsed < self.cfg.emergency_grace_time))

    def _update_emergency(self):
        c, dt = self.cfg, self._env.step_dt
        active = self.urgency > 0
        self.emg_elapsed += dt * active
        # end: urgency off, ramp back to the pre-event (or meanwhile resampled) command
        end = (active & (self.emg_elapsed >= self.emg_duration)).nonzero().flatten()
        if len(end) > 0:
            self.urgency[end] = 0.0
            self.emg_type[end] = NO_EMG
            self.target[end] = self._resume_target[end]
            self.category[end] = SMOOTH
            self.emg_next[end] = torch.empty(len(end), device=self.device).uniform_(*c.emergency_interval_range)
        # start
        self.emg_next -= dt * (self.urgency == 0)
        start = ((self.urgency == 0) & (self.emg_next <= 0)).nonzero().flatten()
        n = len(start)
        if n == 0:
            return
        kind = torch.multinomial(self._emg_probs, n, replacement=True)
        cmd = torch.zeros(n, 3, device=self.device)
        u = lambda lo, hi: torch.empty(n, device=self.device).uniform_(lo, hi)  # noqa: E731
        cmd[:, 0] = torch.where(kind == BACKSTEP, -u(*c.emergency_back_speed), 0.0)
        sign = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        cmd[:, 1] = torch.where(kind == SIDESTEP, sign * u(*c.emergency_side_speed), 0.0)
        v = self.robot.data.root_lin_vel_w[start, :2]
        self.emg_dir_w[start] = v / v.norm(dim=1, keepdim=True).clamp(min=0.1)  # ~0 when (nearly) standing
        self._resume_target[start] = self.target[start]
        self.target[start] = cmd
        self.vel_command_b[start] = cmd  # jump, no ramp
        self.category[start] = WALK
        self.urgency[start] = 1.0
        self.emg_type[start] = kind
        self.emg_elapsed[start] = 0.0
        self.emg_duration[start] = u(*c.emergency_duration_range)

    def _in_deadzone(self, cmd: torch.Tensor) -> torch.Tensor:
        return (torch.norm(cmd[:, :2], dim=1) < self.cfg.stand_lin_threshold) & (
            torch.abs(cmd[:, 2]) < self.cfg.stand_ang_threshold
        )


@configclass
class GaitVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = GaitVelocityCommand

    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING
    """Upper bounds the curriculum may expand `ranges` to."""

    category_probs: dict = {"walk": 0.60, "turn": 0.25, "stand": 0.15, "low": 0.0, "smooth": 0.0}
    turn_min_wz: float = 0.1
    side_min_vy: float = 0.1
    low_speed_range: tuple[float, float] = (0.05, 0.25)
    stand_lin_threshold: float = 0.05
    stand_ang_threshold: float = 0.1
    period_max: float = 0.8
    period_min: float = 0.65
    smooth_lin_acc: float = 0.5
    smooth_ang_acc: float = 1.0

    emergency: bool = False
    """Inject emergency events (brake / back-step / side-step with urgency=1)."""
    emergency_interval_range: tuple[float, float] = (4.0, 10.0)
    """Seconds of normal operation before the next event (after reset / after an event ends)."""
    emergency_duration_range: tuple[float, float] = (1.0, 2.5)
    emergency_type_probs: tuple[float, float, float] = (0.4, 0.3, 0.3)
    """(brake, back-step, side-step)."""
    emergency_back_speed: tuple[float, float] = (0.2, 0.3)
    emergency_side_speed: tuple[float, float] = (0.2, 0.3)
    emergency_grace_time: float = 0.6
    """Seconds after a trigger during which a zero command does not count as standing."""
