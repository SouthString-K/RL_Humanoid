"""Left-right mirror augmentation for every super_loco observation group (2D flattened and 3D history groups)."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from ...ftp_mdp.symmetry import joint_mirror_map

_VEL = [1.0, -1.0, -1.0]  # (vx, vy, wz)
_VEC_SIGNS = {
    "base_ang_vel": [-1.0, 1.0, -1.0],
    "projected_gravity": [1.0, -1.0, 1.0],
    "base_lin_vel": [1.0, -1.0, 1.0],
    "gait_phase": [-1.0, -1.0],  # half-cycle shift == swapping the legs
    "velocity_commands": _VEL,
    "prev_command": _VEL,
    "command_delta": _VEL,
    "intent": _VEL,
    "v_ref": _VEL,
    "velocity_bias": _VEL,
    "heading_error": [-1.0],
    "path_error": [1.0, -1.0],  # (along, cross)
}
_IDENTITY = {"base_height", "intent_mask"}
_JOINT = {"joint_pos_rel", "joint_vel_rel"}
_SWAP = {"feet_contact"}


class _Mirror:
    def __init__(self, env):
        u = env.unwrapped
        self.dev = u.device
        robot = u.scene["robot"]
        self.joint_perm, self.joint_sign = joint_mirror_map(robot.joint_names, self.dev)
        act = u.action_manager.get_term("JointPositionAction")
        self.act_perm, self.act_sign = joint_mirror_map(list(act._joint_names), self.dev)
        om = u.observation_manager
        self.layout = {}
        for g in om.active_terms:
            cfgs = om._group_obs_term_cfgs[g]
            blocks, start = [], 0
            for name, dims, cfg in zip(om.active_terms[g], om.group_obs_term_dim[g], cfgs):
                dims = tuple(dims)
                hist = max(cfg.history_length, 1)
                if len(dims) == 2:  # non-flattened history (H, D): concatenated along the last dim
                    blocks.append((name, start, dims[1], hist, True))
                    start += dims[1]
                else:
                    total = int(dims[0])
                    blocks.append((name, start, total // hist, hist, False))
                    start += total
            self.layout[g] = blocks

    def _term(self, name, blk):
        if name in _VEC_SIGNS:
            return blk * torch.tensor(_VEC_SIGNS[name], device=self.dev)
        if name in _JOINT:
            return blk[..., self.joint_perm] * self.joint_sign
        if name == "last_action":
            return blk[..., self.act_perm] * self.act_sign
        if name in _SWAP:
            return blk.flip(-1)
        if name in _IDENTITY:
            return blk
        raise KeyError(f"super_loco symmetry: no mirror rule for observation term '{name}'")

    def obs(self, group: str, x: torch.Tensor) -> torch.Tensor:
        y = x.clone()
        for name, start, dim, hist, is3d in self.layout[group]:
            if is3d:
                y[..., start : start + dim] = self._term(name, x[..., start : start + dim])
            else:
                blk = x[:, start : start + dim * hist].view(-1, hist, dim)
                y[:, start : start + dim * hist] = self._term(name, blk).reshape(-1, dim * hist)
        return y

    def actions(self, a: torch.Tensor) -> torch.Tensor:
        return a[:, self.act_perm] * self.act_sign


_MIRROR: _Mirror | None = None


def get_mirror(env) -> _Mirror:
    global _MIRROR
    if _MIRROR is None:
        _MIRROR = _Mirror(env)
    return _MIRROR


@torch.no_grad()
def compute_symmetric_states(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    m = get_mirror(env)
    obs_aug = None
    if obs is not None:
        b = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for g in obs.keys():
            obs_aug[g][b:] = m.obs(g, obs[g])
    act_aug = None
    if actions is not None:
        act_aug = torch.cat([actions, m.actions(actions)], dim=0)
    return obs_aug, act_aug
