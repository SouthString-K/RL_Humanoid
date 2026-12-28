from __future__ import annotations

import torch
from collections.abc import Sequence

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass


SWING, HOLD, REACH = 0, 1, 2

# Arm pose library, left side; right side is mirrored (roll / yaw joints negated).
# shoulder pitch: negative = forward; elbow: positive = bend.
ARM_POSES = {
    "default": {"shoulder_pitch": 0.3, "shoulder_roll": 0.25, "elbow": 0.97, "wrist_roll": 0.15},
    "carry_front": {"shoulder_pitch": -0.5, "shoulder_roll": 0.15, "elbow": 1.2},  # tray / box in front
    "hug_chest": {"shoulder_pitch": -0.3, "shoulder_roll": 0.35, "shoulder_yaw": -0.4, "elbow": 1.5},
    "reach_forward": {"shoulder_pitch": -1.2, "shoulder_roll": 0.1, "elbow": 0.3},
    "raise": {"shoulder_pitch": -1.8, "shoulder_roll": 0.2, "elbow": 0.5},
    "low_tray": {"shoulder_pitch": -0.2, "shoulder_roll": 0.1, "elbow": 1.4, "wrist_pitch": -0.3},
}
# random reach box, left side (radians)
REACH_RANGE = {
    "shoulder_pitch": (-1.8, 0.6),
    "shoulder_roll": (-0.2, 0.8),
    "shoulder_yaw": (-0.6, 0.6),
    "elbow": (0.0, 1.8),
    "wrist_roll": (-0.5, 0.5),
    "wrist_pitch": (-0.5, 0.5),
    "wrist_yaw": (-0.5, 0.5),
}


def _side_value(joint: str, left_value: float) -> float:
    mirrored = joint.startswith("right_") and ("_roll" in joint or "_yaw" in joint)
    return -left_value if mirrored else left_value


def _short(joint: str) -> str:
    return joint.replace("left_", "").replace("right_", "").replace("_joint", "")


class ArmSwingAction(ActionTerm):
    """Zero-dim action term standing in for the external upper-body controller.

    Drives arms (and locked waist roll/pitch). Each env is in one arm mode, re-drawn every
    `mode_time_range` seconds: SWING (default pose + gait-synchronised swing), HOLD (a library pose,
    e.g. carrying, held still) or REACH (random targets inside a safe box). Targets are reached by
    rate-limited interpolation, like a real arm controller. Default config = SWING only (S1-S3).
    """

    cfg: ArmSwingActionCfg

    def __init__(self, cfg: ArmSwingActionCfg, env):
        super().__init__(cfg, env)
        self._joint_ids, self._joint_names = self._asset.find_joints(cfg.joint_names)
        self._hold_ids, _ = self._asset.find_joints(cfg.hold_joint_names)
        self._sp_l = self._asset.find_joints("left_shoulder_pitch_joint")[0][0]
        self._sp_r = self._asset.find_joints("right_shoulder_pitch_joint")[0][0]
        n, j = self.num_envs, len(self._joint_ids)
        self._swing_scale = torch.zeros(n, device=self.device)
        self._swing_hold = torch.zeros(n, device=self.device)
        self._offset = torch.zeros(n, j, device=self.device)
        self._empty = torch.zeros(n, 0, device=self.device)
        p = cfg.mode_probs
        self._mode_probs = torch.tensor([p["swing"], p["hold"], p["reach"]], device=self.device)
        self._mode = torch.zeros(n, dtype=torch.long, device=self.device)
        self._goal = torch.zeros(n, j, device=self.device)
        self._current = torch.zeros(n, j, device=self.device)
        self._rate = torch.ones(n, device=self.device)
        self._mode_timer = torch.zeros(n, device=self.device)
        self._goal_timer = torch.zeros(n, device=self.device)
        default = self._asset.data.default_joint_pos[0, self._joint_ids]
        self._poses = torch.stack(
            [
                torch.tensor(
                    [_side_value(jn, pose.get(_short(jn), 0.0)) for jn in self._joint_names], device=self.device
                )
                for pose in ARM_POSES.values()
            ]
        )
        lo = [min(_side_value(jn, REACH_RANGE[_short(jn)][0]), _side_value(jn, REACH_RANGE[_short(jn)][1])) for jn in self._joint_names]
        hi = [max(_side_value(jn, REACH_RANGE[_short(jn)][0]), _side_value(jn, REACH_RANGE[_short(jn)][1])) for jn in self._joint_names]
        self._reach_lo = torch.tensor(lo, device=self.device)
        self._reach_hi = torch.tensor(hi, device=self.device)
        self._default_arm = default

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._empty

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._empty

    def _new_goal(self, ids: torch.Tensor):
        """Goal for envs `ids` according to their current mode."""
        n = len(ids)
        if n == 0:
            return
        mode = self._mode[ids]
        goal = self._default_arm.expand(n, -1) + self._offset[ids]
        hold = mode == HOLD
        if hold.any():
            k = torch.randint(len(self._poses), (int(hold.sum()),), device=self.device)
            noise = torch.empty(int(hold.sum()), goal.shape[1], device=self.device).uniform_(-self.cfg.hold_noise, self.cfg.hold_noise)
            goal[hold] = self._poses[k] + noise
        reach = mode == REACH
        if reach.any():
            u = torch.rand(int(reach.sum()), goal.shape[1], device=self.device)
            goal[reach] = self._reach_lo + u * (self._reach_hi - self._reach_lo)
        self._goal[ids] = goal
        lo, hi = self.cfg.arm_speed_range
        self._rate[ids] = torch.empty(n, device=self.device).uniform_(lo, hi)
        self._goal_timer[ids] = torch.empty(n, device=self.device).uniform_(*self.cfg.reach_goal_time_range)

    def _new_mode(self, ids: torch.Tensor):
        if len(ids) == 0:
            return
        self._mode[ids] = torch.multinomial(self._mode_probs, len(ids), replacement=True)
        self._mode_timer[ids] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.mode_time_range)
        self._new_goal(ids)

    def _frozen(self) -> torch.Tensor:
        """Arms hold still during an emergency (upper-body controller paused)."""
        cmd = self._env.command_manager.get_term(self.cfg.command_name)
        return cmd.urgency > 0

    def process_actions(self, actions: torch.Tensor):
        # called once per env step: advance mode / goal timers and the rate-limited arm target
        dt = self._env.step_dt * (~self._frozen())
        self._mode_timer -= dt
        self._goal_timer -= dt
        self._new_mode((self._mode_timer <= 0).nonzero().flatten())
        self._new_goal(((self._goal_timer <= 0) & (self._mode == REACH)).nonzero().flatten())
        step = (self._rate * dt).unsqueeze(1)
        self._current += torch.clamp(self._goal - self._current, -step, step)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        lo, hi = self.cfg.swing_scale_range
        self._swing_scale[ids] = torch.empty(len(ids), device=self.device).uniform_(lo, hi)
        o = self.cfg.pose_offset
        self._offset[ids] = torch.empty(len(ids), self._offset.shape[1], device=self.device).uniform_(-o, o)
        self._new_mode(ids)
        # episodes start from the default arm pose (+offset) and move towards the goal
        self._current[ids] = self._default_arm + self._offset[ids]

    def apply_actions(self):
        cmd = self._env.command_manager.get_term(self.cfg.command_name)
        default = self._asset.data.default_joint_pos
        # swing only in SWING mode; amplitude grows with forward speed, zero when standing
        speed = torch.clamp(torch.abs(cmd.command[:, 0]) / self.cfg.full_swing_speed, 0.0, 1.0)
        amp = self.cfg.swing_amplitude * speed * self._swing_scale * (~cmd.standing) * (self._mode == SWING)
        # positive shoulder pitch = arm backward; left arm is back when left leg strikes (phase 0)
        swing = amp * torch.cos(2.0 * torch.pi * cmd.phase)
        # frozen arms keep the swing offset they had (no jump back to the base pose)
        swing = torch.where(self._frozen(), self._swing_hold, swing)
        self._swing_hold = swing
        full = default.clone()
        full[:, self._joint_ids] = self._current
        full[:, self._sp_l] += swing
        full[:, self._sp_r] -= swing
        ids = list(self._joint_ids) + list(self._hold_ids)
        self._asset.set_joint_position_target(full[:, ids], joint_ids=ids)


@configclass
class ArmSwingActionCfg(ActionTermCfg):
    class_type: type = ArmSwingAction
    joint_names: list[str] = [".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"]
    hold_joint_names: list[str] = ["waist_roll_joint", "waist_pitch_joint"]
    command_name: str = "base_velocity"
    swing_amplitude: float = 0.2
    """Peak shoulder-pitch swing [rad] at `full_swing_speed`."""
    full_swing_speed: float = 0.8
    swing_scale_range: tuple[float, float] = (0.0, 0.0)
    """Per-episode random multiplier on the swing (0 = arms static)."""
    pose_offset: float = 0.0
    """Per-episode uniform offset [rad] on every arm joint target (arm-pose robustness)."""
    mode_probs: dict = {"swing": 1.0, "hold": 0.0, "reach": 0.0}
    mode_time_range: tuple[float, float] = (3.0, 6.0)
    """Seconds before an env re-draws its arm mode."""
    reach_goal_time_range: tuple[float, float] = (2.0, 4.0)
    """Seconds between new random targets in REACH mode."""
    arm_speed_range: tuple[float, float] = (0.5, 1.5)
    """Joint-space speed [rad/s] of the rate-limited arm target."""
    hold_noise: float = 0.1


class DelayedJointPositionAction(JointPositionAction):
    """Joint position action with a per-episode random 0/1-step (0/20 ms) delay."""

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._prev = torch.zeros_like(self._processed_actions)
        self._delayed = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        new = self._processed_actions.clone()
        self._processed_actions = torch.where(self._delayed, self._prev, new)
        self._prev = new

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._prev[env_ids] = self._offset[env_ids] if isinstance(self._offset, torch.Tensor) else self._offset
        self._delayed[env_ids] = torch.rand_like(self._delayed[env_ids], dtype=torch.float) < self.cfg.delay_prob


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    delay_prob: float = 0.0
