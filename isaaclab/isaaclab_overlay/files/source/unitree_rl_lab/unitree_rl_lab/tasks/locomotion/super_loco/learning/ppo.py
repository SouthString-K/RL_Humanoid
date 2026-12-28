"""super_loco PPO（方案 4.3 / 4.4）。

在 rsl_rl PPO 上增加：
  1. CaT（Constraints as Terminations）：每步约束违反给出终止概率 delta_t（由 VecEnv 包装器算好放进 extras），
     GAE 中以 (1 - done)(1 - delta_t) 作为“未终止”概率——约束违反 = 以 delta_t 的概率失去未来回报。
  2. Transition Critic 的监督损失：标签来自真实 rollout（回放池），BCE(成功) + MSE(响应时间 / T_w) + MSE(风险 / 3)；
     与 PPO 损失一起回传到共享编码器。
  3. 接触估计头的监督损失（仿真真值）。
  4. 监控：Transition Critic 的 Brier 分数与校准误差 ECE（在最新、尚未训练过的样本上计算），接触估计准确率。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsl_rl.algorithms import PPO

TC_KEYS = ("hist", "c_prev", "c_new", "success", "t_resp", "risk")


class TCReplay:
    """Ring buffer of labelled transitions (GPU)."""

    def __init__(self, capacity: int, hist_shape, device):
        self.cap, self.dev = capacity, device
        self.data = {
            "hist": torch.zeros(capacity, *hist_shape, device=device),
            "c_prev": torch.zeros(capacity, 3, device=device),
            "c_new": torch.zeros(capacity, 3, device=device),
            "success": torch.zeros(capacity, device=device),
            "t_resp": torch.zeros(capacity, device=device),
            "risk": torch.zeros(capacity, device=device),
        }
        self.ptr, self.size, self.fresh = 0, 0, 0
        self.total = 0

    def add(self, s: dict):
        n = len(s["success"])
        if n == 0:
            return
        if n > self.cap:
            s = {k: v[-self.cap :] for k, v in s.items()}
            n = self.cap
        idx = (self.ptr + torch.arange(n, device=self.dev)) % self.cap
        for k in TC_KEYS:
            self.data[k][idx] = s[k].to(self.dev, dtype=self.data[k].dtype)
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)
        self.fresh = min(self.fresh + n, self.cap)
        self.total += n

    def sample(self, b: int):
        idx = torch.randint(0, self.size, (b,), device=self.dev)
        return {k: v[idx] for k, v in self.data.items()}

    def newest(self, b: int):
        b = min(b, self.fresh, self.size)
        idx = (self.ptr - 1 - torch.arange(b, device=self.dev)) % self.cap
        return {k: v[idx] for k, v in self.data.items()}


class SuperLocoPPO(PPO):
    def __init__(
        self,
        policy,
        tc_loss_coef: float = 1.0,
        contact_loss_coef: float = 0.5,
        vel_loss_coef: float = 1.0,
        tc_batch_size: int = 4096,
        tc_buffer_size: int = 100_000,
        tc_ready_min_samples: int = 50_000,
        tc_ready_max_ece: float = 0.1,
        **kwargs,
    ):
        super().__init__(policy, **kwargs)
        self.tc_loss_coef, self.contact_loss_coef, self.vel_loss_coef = tc_loss_coef, contact_loss_coef, vel_loss_coef
        self.tc_batch_size = tc_batch_size
        self.tc_ready_min_samples, self.tc_ready_max_ece = tc_ready_min_samples, tc_ready_max_ece
        self.tc_buffer = TCReplay(tc_buffer_size, policy.hist_shape, self.device)
        self.tc_ready = False
        self.cat_delta = None
        self.hooks = None  # VecEnv wrapper: per-iteration curriculum / logging

    # ------------------------------------------------------------ CaT
    def init_storage(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape):
        super().init_storage(training_type, num_envs, num_transitions_per_env, obs, actions_shape)
        self.cat_delta = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)

    def process_env_step(self, obs, rewards, dones, extras):
        d = extras.get("sl_cat_delta")
        self.cat_delta[self.storage.step] = 0.0 if d is None else d.view(-1, 1).to(self.device)
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs):
        st = self.storage
        last_values = self.policy.evaluate(obs).detach()
        adv = 0
        for t in reversed(range(st.num_transitions_per_env)):
            nv = last_values if t == st.num_transitions_per_env - 1 else st.values[t + 1]
            alive = (1.0 - st.dones[t].float()) * (1.0 - self.cat_delta[t])
            delta = st.rewards[t] + alive * self.gamma * nv - st.values[t]
            adv = delta + alive * self.gamma * self.lam * adv
            st.returns[t] = adv + st.values[t]
        st.advantages = st.returns - st.values
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    # ------------------------------------------------------------ Transition Critic
    def add_tc_samples(self, s: dict):
        self.tc_buffer.add(s)

    def _tc_loss(self, b: dict):
        p = self.policy
        z, cl = p.encode(b["hist"])
        logits = p.tc_logits(z, cl, b["hist"][:, -1], b["c_prev"], b["c_new"])
        l_s = F.binary_cross_entropy_with_logits(logits[:, 0], b["success"])
        l_t = F.mse_loss(torch.sigmoid(logits[:, 1]), b["t_resp"] / p.window)
        l_r = F.mse_loss(torch.sigmoid(logits[:, 2]), b["risk"] / p.risk_max)
        return l_s + l_t + l_r, (l_s, l_t, l_r)

    @torch.no_grad()
    def _tc_calibration(self):
        b = self.tc_buffer.newest(8192)
        if len(b["success"]) < 512:
            return None
        pr, t, r = self.policy.tc_predict(b["hist"], b["c_prev"], b["c_new"])
        y = b["success"]
        brier = ((pr - y) ** 2).mean()
        bins = torch.clamp((pr * 10).long(), 0, 9)
        ece = torch.zeros((), device=self.device)
        for i in range(10):
            m = bins == i
            if m.any():
                ece += m.float().mean() * (pr[m].mean() - y[m].mean()).abs()
        self.tc_buffer.fresh = 0
        return {
            "tc_brier": brier.item(),
            "tc_ece": ece.item(),
            "tc_success_rate": y.mean().item(),
            "tc_t_mae": (t - b["t_resp"]).abs().mean().item(),
            "tc_risk_mae": (r - b["risk"]).abs().mean().item(),
        }

    # ------------------------------------------------------------ update (rsl_rl PPO.update + auxiliary losses)
    def update(self):  # noqa: C901
        cal = self._tc_calibration()
        if cal is not None and not self.tc_ready:
            self.tc_ready = self.tc_buffer.total >= self.tc_ready_min_samples and cal["tc_ece"] < self.tc_ready_max_ece
        sums = {k: 0.0 for k in ("value_function", "surrogate", "entropy", "symmetry", "tc", "tc_bce", "contact", "contact_acc", "vel_est")}
        gen = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        use_tc = self.tc_buffer.size >= self.tc_batch_size
        for obs_b, act_b, tv_b, adv_b, ret_b, old_lp_b, old_mu_b, old_sig_b, _hid, _masks in gen:
            n0 = obs_b.batch_size[0]
            obs_orig = obs_b
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                obs_b, act_b = self.symmetry["data_augmentation_func"](obs=obs_b, actions=act_b, env=self.symmetry["_env"])
                k = int(obs_b.batch_size[0] / n0)
                old_lp_b, tv_b, adv_b, ret_b = old_lp_b.repeat(k, 1), tv_b.repeat(k, 1), adv_b.repeat(k, 1), ret_b.repeat(k, 1)
            self.policy.act(obs_b)
            lp_b = self.policy.get_actions_log_prob(act_b)
            v_b = self.policy.evaluate(obs_b)
            mu_b, sig_b = self.policy.action_mean[:n0], self.policy.action_std[:n0]
            ent_b = self.policy.entropy[:n0]
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sig_b / old_sig_b + 1.0e-5) + (old_sig_b.square() + (old_mu_b - mu_b).square()) / (2.0 * sig_b.square()) - 0.5,
                        axis=-1,
                    ).mean()
                    if kl > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif self.desired_kl / 2.0 > kl > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for g in self.optimizer.param_groups:
                        g["lr"] = self.learning_rate
            ratio = torch.exp(lp_b - torch.squeeze(old_lp_b))
            surr = torch.max(-torch.squeeze(adv_b) * ratio, -torch.squeeze(adv_b) * torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param)).mean()
            if self.use_clipped_value_loss:
                vc = tv_b + (v_b - tv_b).clamp(-self.clip_param, self.clip_param)
                v_loss = torch.max((v_b - ret_b).pow(2), (vc - ret_b).pow(2)).mean()
            else:
                v_loss = (ret_b - v_b).pow(2).mean()
            loss = surr + self.value_loss_coef * v_loss - self.entropy_coef * ent_b.mean()
            # symmetry loss is only logged (augmentation is used for learning)
            if self.symmetry:
                with torch.no_grad():
                    mean_act = self.policy.act_inference(obs_b)
                    _, sym = self.symmetry["data_augmentation_func"](obs=None, actions=mean_act[:n0], env=self.symmetry["_env"])
                    sums["symmetry"] += F.mse_loss(mean_act[n0:], sym[n0:]).item() if mean_act.shape[0] > n0 else 0.0
            # contact estimate (original half of the batch)
            z_o, cl = self.policy.encode(obs_orig[self.policy.hist_group])
            lab = obs_orig["contact_label"]
            l_c = F.binary_cross_entropy_with_logits(cl, lab)
            loss = loss + self.contact_loss_coef * l_c
            # velocity estimate (v3)
            l_v = F.mse_loss(self.policy.vel_head(z_o), obs_orig["vel_label"])
            loss = loss + self.vel_loss_coef * l_v
            sums["vel_est"] += l_v.item()
            sums["contact"] += l_c.item()
            sums["contact_acc"] += ((cl > 0).float() == lab).float().mean().item()
            # Transition Critic
            if use_tc:
                l_tc, (l_s, _, _) = self._tc_loss(self.tc_buffer.sample(self.tc_batch_size))
                loss = loss + self.tc_loss_coef * l_tc
                sums["tc"] += l_tc.item()
                sums["tc_bce"] += l_s.item()
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            sums["value_function"] += v_loss.item()
            sums["surrogate"] += surr.item()
            sums["entropy"] += ent_b.mean().item()
        n = self.num_learning_epochs * self.num_mini_batches
        out = {k: v / n for k, v in sums.items()}
        self.storage.clear()
        if cal is not None:
            out.update(cal)
        out["tc_ready"] = float(self.tc_ready)
        out["tc_buffer"] = float(self.tc_buffer.size)
        if self.hooks is not None:
            out.update(self.hooks.on_iteration(self))
        return out
