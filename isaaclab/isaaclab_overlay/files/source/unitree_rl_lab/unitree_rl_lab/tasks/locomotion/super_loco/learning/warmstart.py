"""Warm start a SuperLocoActorCritic from the S5b checkpoint (all super_loco runs share this start).

Actor / critic first layers: S5b columns are copied to the same observation terms (term-major history layout);
new inputs (c_{t-1}, Δc, intent, v_ref, encoder latent, contact estimate) get zero weights, so the warm-started
actor reproduces S5b exactly. 15-action variant: last_action blocks are remapped (13 -> 15 per frame), the two
new output rows are zero, their std = `new_std`. Encoder, contact head and Transition Critic start random.
"""

from __future__ import annotations

import torch

S5B_ACTIONS = 13
S5B_POLICY = [("base_ang_vel", 3), ("projected_gravity", 3), ("velocity_commands", 3), ("gait_phase", 2), ("joint_pos_rel", 29), ("joint_vel_rel", 29), ("last_action", 13)]
S5B_CRITIC = [("base_lin_vel", 3), ("base_ang_vel", 3),("projected_gravity", 3), ("velocity_commands", 3), ("gait_phase", 2), ("joint_pos_rel", 29), ("joint_vel_rel", 29), ("last_action", 13), ("feet_contact", 2), ("base_height", 1)]
HIST = 5


def _layout(om, group):
    out, start = {}, 0
    for name, dims, cfg in zip(om.active_terms[group], om.group_obs_term_dim[group], om._group_obs_term_cfgs[group]):
        total = int(torch.tensor(dims).prod())
        h = max(cfg.history_length, 1)
        out[name] = (start, total // h, h)
        start += total
    return out, start


def _column_map(old_terms, new_layout):
    """old column index -> new column index."""
    src, dst, s = [], [], 0
    for name, d in old_terms:
        ns, nd, nh = new_layout[name]
        assert nh == HIST, (name, nh)
        for f in range(HIST):
            for j in range(d):
                src.append(s + f * d + j)
                dst.append(ns + f * nd + j)  # first d columns of each new frame
        s += d * HIST
    return torch.tensor(src), torch.tensor(dst), s


@torch.no_grad()
def warmstart_from_s5b(policy, s5b_path: str, env, new_std: float = 0.3):
    old = torch.load(s5b_path, map_location="cpu", weights_only=False)["model_state_dict"]
    om = env.unwrapped.observation_manager
    sd = policy.state_dict()
    for net, terms, group in (("actor", S5B_POLICY, "policy"), ("critic", S5B_CRITIC, "critic")):
        lay, _ = _layout(om, group)
        src, dst, n_old = _column_map(terms, lay)
        w_old = old[f"{net}.0.weight"]
        assert w_old.shape[1] == n_old, (net, w_old.shape, n_old)
        w = torch.zeros_like(sd[f"{net}.0.weight"])
        w[:, dst] = w_old[:, src].to(w)
        sd[f"{net}.0.weight"] = w
        for k in (f"{net}.0.bias", f"{net}.2.weight", f"{net}.2.bias", f"{net}.4.weight", f"{net}.4.bias"):
            sd[k] = old[k].to(sd[k])
        w6, b6 = old[f"{net}.6.weight"], old[f"{net}.6.bias"]
        sd[f"{net}.6.weight"] = torch.zeros_like(sd[f"{net}.6.weight"])
        sd[f"{net}.6.bias"] = torch.zeros_like(sd[f"{net}.6.bias"])
        sd[f"{net}.6.weight"][: w6.shape[0]] = w6
        sd[f"{net}.6.bias"][: b6.shape[0]] = b6
    std = torch.full_like(sd["std"], new_std)
    std[:S5B_ACTIONS] = old["std"]
    sd["std"] = std
    policy.load_state_dict(sd)
    print(f"[super_loco] warm start from {s5b_path}: actor/critic copied, new inputs zero, std {std.tolist()}")


@torch.no_grad()
def warmstart_from_v2(policy, ckpt_path: str, env) -> dict | None:
    """v2 -> v3: same networks plus the velocity-estimate head; new observation terms are appended at the end of the
    policy / critic groups. Old columns are copied to the same index; new inputs (policy terms, velocity estimate) get
    zero weights, so the warm-started v3 actor reproduces v2 exactly. Returns the checkpoint `infos` (curriculum state)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    old, sd = ck["model_state_dict"], policy.state_dict()
    for k, v in old.items():
        if k in sd and sd[k].shape == v.shape:
            sd[k] = v.to(sd[k])
    lat = policy.latent_dim
    # actor first layer: [policy (old | new), z, contact, vel]
    w_old, w = old["actor.0.weight"], torch.zeros_like(sd["actor.0.weight"])
    p_old = w_old.shape[1] - lat - 2
    p_new = w.shape[1] - lat - 2 - 3
    w[:, :p_old] = w_old[:, :p_old].to(w)
    w[:, p_new : p_new + lat + 2] = w_old[:, p_old:].to(w)
    sd["actor.0.weight"] = w
    # critic first layer: new privileged terms appended at the end
    c_old, c = old["critic.0.weight"], torch.zeros_like(sd["critic.0.weight"])
    c[:, : c_old.shape[1]] = c_old.to(c)
    sd["critic.0.weight"] = c
    policy.load_state_dict(sd)
    print(f"[super_loco] warm start v2 -> v3 from {ckpt_path}: policy obs {p_old} -> {p_new}, critic obs {c_old.shape[1]} -> {c.shape[1]}")
    return ck.get("infos")
