"""VecEnv 包装器：把环境、Transition Critic 和 CaT 连起来（方案 4.3 三个用途中的前两个 / 4.4）。

每步：
  - 把当前部署可得的历史观测交给指令生成器（课程用它查询 Transition Critic，转换标签用它做快照）
  - 收集转换标签 -> PPO 的回放池
  - 自适应约束（CaT）：
        cost_i = relu(x_i - d_i(s))
        d_slip, d_balance 随 Transition Critic 对“当前转换”的预测风险收紧：d(s) = d0 (1 - alpha * R_hat / R_max)
        delta = max_i p_max_i * clip(cost_i / cmax_i, 0, 1)，cmax_i 为代价最大值的滑动平均（CaT）
    平滑类正则在转换窗口内放松的部分在奖励里（mdp.transition_scale）。
每个迭代：推进课程阶段（L1-L4），汇总日志。
"""

from __future__ import annotations

import torch

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

CAT_NAMES = ("fall", "slip", "torque", "balance")


class SuperLocoVecEnvWrapper(RslRlVecEnvWrapper):
    def __init__(self, env, clip_actions=None, cat_cfg: dict | None = None):
        super().__init__(env, clip_actions)
        c = dict(
            d_slip=0.3, d_torque=1.5, d_tilt=0.2, d_angvel=1.5,
            p_max=(1.0, 0.25, 0.1, 0.25), cmax_decay=0.95, risk_alpha=0.4, enabled=True,
        )  # fmt: skip
        c.update(cat_cfg or {})
        self.cat = c
        self.alg = None
        self._last = None
        self._cmax = torch.ones(4, device=self.unwrapped.device)
        self._acc = {}

    @property
    def cmd(self):
        return self.unwrapped.command_manager.get_term("base_velocity")

    def attach(self, alg):
        self.alg = alg
        alg.hooks = self
        self.unwrapped._sl_tc_fn = self._tc_query

    def _tc_query(self, ids, c_cur, cand):
        hist = self.unwrapped._sl_hist[ids]
        p, _, _ = self.alg.policy.tc_predict(hist, c_cur, cand)
        return p

    def _remember(self, obs):
        self._last = obs
        self.unwrapped._sl_hist = obs["hist"]

    def get_observations(self):
        obs = super().get_observations()
        self._remember(obs)
        return obs

    def reset(self):
        obs, extras = super().reset()
        self._remember(obs)
        return obs, extras

    def step(self, actions):
        if self._last is not None:
            self.unwrapped._sl_hist = self._last["hist"]
        obs, rew, dones, extras = super().step(actions)
        tc = extras.pop("sl_tc", None)
        if tc is not None and self.alg is not None:
            self.alg.add_tc_samples(tc)
            self._log("labels_per_step", float(len(tc["success"])))
            self._log("label_success", tc["success"].mean().item())
            ok = tc["success"] > 0.5
            if ok.any():
                self._log("label_t_resp", tc["t_resp"][ok].mean().item())
        x = extras.pop("sl_cstr", None)
        if x is not None and self.cat["enabled"]:
            extras["sl_cat_delta"] = self._cat_delta(x, obs)
        self._remember(obs)
        return obs, rew, dones, extras

    # ------------------------------------------------------------ CaT
    def _cat_delta(self, x: torch.Tensor, obs) -> torch.Tensor:
        c = self.cat
        scale = torch.ones(x.shape[0], device=x.device)
        if self.alg is not None and self.alg.tc_ready:
            tcc = obs["tc_cmd"]
            _, _, risk = self.alg.policy.tc_predict(obs["hist"], tcc[:, :3], tcc[:, 3:])
            scale = 1.0 - c["risk_alpha"] * risk / self.alg.policy.risk_max
            self._log("risk_hat", risk.mean().item())
        d_slip, d_tilt, d_ang = c["d_slip"] * scale, c["d_tilt"] * scale, c["d_angvel"] * scale
        slip, tau, tilt, ang, fall = x.unbind(1)
        balance = torch.maximum((tilt - d_tilt).clamp(min=0) / c["d_tilt"], (ang - d_ang).clamp(min=0) / c["d_angvel"])
        cost = torch.stack([fall, (slip - d_slip).clamp(min=0), (tau - c["d_torque"]).clamp(min=0), balance], 1)
        self._cmax = c["cmax_decay"] * self._cmax + (1 - c["cmax_decay"]) * cost.amax(0).clamp(min=1e-3)
        p_max = torch.tensor(c["p_max"], device=x.device)
        delta = (p_max * (cost / self._cmax).clamp(0, 1)).amax(1)
        for i, k in enumerate(CAT_NAMES):
            self._log(f"viol_{k}", (cost[:, i] > 0).float().mean().item())
        self._log("cat_delta", delta.mean().item())
        return delta

    # ------------------------------------------------------------ logging / curriculum
    def _log(self, k, v):
        s, n = self._acc.get(k, (0.0, 0))
        self._acc[k] = (s + v, n + 1)

    def on_iteration(self, alg) -> dict:
        cmd = self.cmd
        self.unwrapped._sl_tc_ready = alg.tc_ready
        stage = cmd.advance_stage()
        ref_scale = cmd.advance_agility()
        out = {f"sl_{k}": s / max(n, 1) for k, (s, n) in self._acc.items()}
        self._acc = {}
        out["sl_stage"] = float(stage + 1)
        for i, ax in enumerate(("x", "y", "yaw")):
            out[f"sl_ref_scale_{ax}"] = ref_scale[i].item()
            out[f"sl_overshoot_{ax}"] = cmd.over_ema[i].item()
        out["sl_head_err_abs"] = cmd.head_err.abs().mean().item()
        out["sl_path_err_abs"] = cmd.path_err.norm(dim=1).mean().item()
        out["sl_vel_bias_lin"] = cmd.vel_err_lp[:, :2].norm(dim=1).mean().item()
        for st in range(4):
            sc, seen = cmd.stage_score(st)
            out[f"sl_grid_succ_L{st + 1}"] = sc
            out[f"sl_grid_seen_L{st + 1}"] = seen
        out["sl_track_err"] = cmd.track_err_ema.item()
        out["sl_fall_ema"] = cmd.fall_ema.item()
        if "tc_pick_p" in cmd.stats:
            out["sl_tc_pick_p"] = cmd.stats.pop("tc_pick_p")
        return out

    # ------------------------------------------------------------ checkpoint state (curriculum survives a resume)
    def state(self) -> dict:
        return {"cmd": self.cmd.state(), "cmax": self._cmax.cpu(), "tc_ready": bool(self.alg.tc_ready) if self.alg else False}

    def load_state(self, s: dict):
        self.cmd.load_state(s["cmd"])
        self._cmax[:] = s["cmax"].to(self._cmax.device)
        if self.alg is not None:
            self.alg.tc_ready = s["tc_ready"]
        self.unwrapped._sl_tc_ready = s["tc_ready"]
