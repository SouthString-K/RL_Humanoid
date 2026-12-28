"""Left-right mirror augmentation for rsl_rl PPO (RslRlSymmetryCfg.data_augmentation_func).

The mirror maps are built from joint / term names at runtime, so they follow the asset's joint order.
Observation layout handled: each term is a contiguous block of `history * dim` (Isaac Lab flattening).
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

# per-term sign masks (term dim must match)
_VEC_SIGNS = {
    "base_ang_vel": [-1.0, 1.0, -1.0],
    "projected_gravity": [1.0, -1.0, 1.0],
    "velocity_commands": [1.0, -1.0, -1.0],
    "base_lin_vel": [1.0, -1.0, 1.0],
    "gait_phase": [-1.0, -1.0],  # half-cycle shift == swapping the legs
    "v_ref": [1.0, -1.0, -1.0],
}
_IDENTITY_TERMS = {"base_height", "urgency"}
_JOINT_TERMS = {"joint_pos_rel", "joint_vel_rel"}
_SWAP_PAIR_TERMS = {"feet_contact"}  # 2 values: [left, right]


def _mirror_name(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


def _joint_sign(name: str) -> float:
    return -1.0 if ("_roll" in name or "_yaw" in name) else 1.0


def joint_mirror_map(names: list[str], device) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (perm, sign) such that mirrored[:, i] = sign[i] * x[:, perm[i]]."""
    idx = {n: i for i, n in enumerate(names)}
    perm = torch.tensor([idx[_mirror_name(n)] for n in names], device=device)
    sign = torch.tensor([_joint_sign(n) for n in names], device=device)
    return perm, sign


class _Mirror:
    def __init__(self, env):
        u = env.unwrapped
        dev = u.device
        robot = u.scene["robot"]
        self.joint_perm, self.joint_sign = joint_mirror_map(robot.joint_names, dev)
        act_term = u.action_manager.get_term("JointPositionAction")
        self.act_perm, self.act_sign = joint_mirror_map(list(act_term._joint_names), dev)
        self.layout = {}
        om = u.observation_manager
        for group in om.active_terms:
            blocks, start = [], 0
            cfgs = om._group_obs_term_cfgs[group]
            for name, dims, cfg in zip(om.active_terms[group], om.group_obs_term_dim[group], cfgs):
                total = int(torch.tensor(dims).prod())
                hist = max(cfg.history_length, 1)
                blocks.append((name, start, total, total // hist, hist))
                start += total
            self.layout[group] = blocks
        self.dev = dev

    def obs(self, group: str, x: torch.Tensor) -> torch.Tensor:
        y = x.clone()
        for name, start, total, dim, hist in self.layout[group]:
            blk = x[:, start : start + total].view(-1, hist, dim)
            if name in _VEC_SIGNS:
                out = blk * torch.tensor(_VEC_SIGNS[name], device=self.dev)
            elif name in _JOINT_TERMS:
                out = blk[:, :, self.joint_perm] * self.joint_sign
            elif name == "last_action":
                out = blk[:, :, self.act_perm] * self.act_sign
            elif name in _SWAP_PAIR_TERMS:
                out = blk.flip(-1)
            elif name in _IDENTITY_TERMS:
                out = blk
            else:
                raise KeyError(f"symmetry: no mirror rule for observation term '{name}' in group '{group}'")
            y[:, start : start + total] = out.reshape(-1, total)
        return y

    def actions(self, a: torch.Tensor) -> torch.Tensor:
        return a[:, self.act_perm] * self.act_sign


_MIRROR: _Mirror | None = None


def _get(env) -> _Mirror:
    global _MIRROR
    if _MIRROR is None:
        _MIRROR = _Mirror(env)
    return _MIRROR


@torch.no_grad()
def compute_symmetric_states(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    m = _get(env)
    obs_aug = None
    if obs is not None:
        b = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for group in obs.keys():
            obs_aug[group][b:] = m.obs(group, obs[group])
    act_aug = None
    if actions is not None:
        act_aug = torch.cat([actions, m.actions(actions)], dim=0)
    return obs_aug, act_aug
