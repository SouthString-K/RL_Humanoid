"""super_loco 网络（方案 4.1-4.3）。

  共享状态编码器 E：部署可得的本体感知历史（0.5 s，含上一步动作与步态相位）-> 隐变量 z
  接触估计头：z -> 左右脚着地概率（仿真真值监督；Actor / Transition Critic 只用估计值，真机无需脚底传感器）
  速度估计头（v3）：z -> 机身线速度（仿真真值监督）；估计值作为 Actor 输入，用于发现后退 / 侧移的速度偏差（去漂移）
  Agile Actor：[策略观测（当前指令 c_t、上一条指令 c_{t-1}、Δc、可屏蔽的短时意图）, z, 接触估计] -> 关节位置目标
  Transition Critic Q(s_t, c_{t-1}, c_t)：[z, 接触估计, 最新一帧本体感知, c_{t-1}, c_t, Δc] -> (P_success, T_resp, R_risk)
  PPO 价值 Critic：标准 MLP，使用特权观测，与 Transition Critic 无关。

梯度：Actor 的 PPO 损失和 Transition Critic / 接触估计的监督损失都回传到共享编码器（“共享编码器上的辅助预测损失”）；
Transition Critic 用于课程、约束、导航反馈时一律 no_grad（stop-gradient），Actor 不最大化它的输出。
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.modules import ActorCritic
from rsl_rl.networks import MLP


class SuperLocoActorCritic(ActorCritic):
    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        encoder_hidden_dims=(256, 128),
        latent_dim: int = 64,
        contact_hidden_dims=(64,),
        vel_hidden_dims=(64,),
        tc_hidden_dims=(256, 128),
        hist_group: str = "hist",
        tc_cmd_group: str = "tc_cmd",
        window: float = 1.5,
        risk_max: float = 3.0,
        **kwargs,
    ):
        nn.Module.__init__(self)
        if kwargs:
            print("SuperLocoActorCritic: ignored arguments " + str(list(kwargs)))
        self.obs_groups = obs_groups
        self.hist_group, self.tc_cmd_group = hist_group, tc_cmd_group
        self.window, self.risk_max = window, risk_max
        num_actor_obs = sum(obs[g].shape[-1] for g in obs_groups["policy"])
        num_critic_obs = sum(obs[g].shape[-1] for g in obs_groups["critic"])
        H, F = obs[hist_group].shape[1:]
        self.hist_shape = (H, F)
        self.latent_dim = latent_dim

        self.encoder = MLP(H * F, latent_dim, list(encoder_hidden_dims), activation)
        self.contact_head = MLP(latent_dim, 2, list(contact_hidden_dims), activation)
        self.vel_head = MLP(latent_dim, 3, list(vel_hidden_dims), activation)
        self.actor = MLP(num_actor_obs + latent_dim + 2 + 3, num_actions, list(actor_hidden_dims), activation)
        self.critic = MLP(num_critic_obs, 1, list(critic_hidden_dims), activation)
        self.tc_head = MLP(latent_dim + 2 + F + 9, 3, list(tc_hidden_dims), activation)
        # rsl_rl expects these
        self.actor_obs_normalization = self.critic_obs_normalization = False
        self.actor_obs_normalizer = self.critic_obs_normalizer = nn.Identity()
        self.noise_std_type = noise_std_type
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        else:
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        self.distribution = None
        Normal.set_default_validate_args(False)
        print(f"Encoder: {self.encoder}\nContact head: {self.contact_head}\nVelocity head: {self.vel_head}\nActor: {self.actor}\nCritic: {self.critic}\nTransition Critic: {self.tc_head}")

    # ------------------------------------------------------------ shared encoder
    def encode(self, hist: torch.Tensor):
        z = self.encoder(hist.flatten(1))
        return z, self.contact_head(z)

    def _actor_input(self, obs):
        z, contact_logits = self.encode(obs[self.hist_group])
        pol = torch.cat([obs[g] for g in self.obs_groups["policy"]], dim=-1)
        # the contact / velocity estimates are inputs, trained only by their own supervised losses
        return torch.cat([pol, z, torch.sigmoid(contact_logits).detach(), self.vel_head(z).detach()], dim=-1)

    def act(self, obs, **kwargs):
        self.update_distribution(self._actor_input(obs))
        return self.distribution.sample()

    def act_inference(self, obs):
        return self.actor(self._actor_input(obs))

    def update_normalization(self, obs):
        pass

    # ------------------------------------------------------------ Transition Critic
    def tc_logits(self, z, contact_logits, last_frame, c_prev, c_new):
        x = torch.cat([z, torch.sigmoid(contact_logits).detach(), last_frame, c_prev, c_new, c_new - c_prev], dim=-1)
        return self.tc_head(x)

    def tc_decode(self, logits):
        """-> P_success, T_resp [s], R_risk [0, risk_max]"""
        return torch.sigmoid(logits[..., 0]), self.window * torch.sigmoid(logits[..., 1]), self.risk_max * torch.sigmoid(logits[..., 2])

    @torch.no_grad()
    def tc_predict(self, hist: torch.Tensor, c_prev: torch.Tensor, c_new: torch.Tensor):
        """Stop-gradient query. hist (n, H, F); c_prev (n, 3); c_new (n, 3) or (n, K, 3) candidates."""
        z, cl = self.encode(hist)
        last = hist[:, -1]
        if c_new.dim() == 3:
            K = c_new.shape[1]
            ex = lambda t: t.unsqueeze(1).expand(-1, K, -1).reshape(-1, t.shape[-1])  # noqa: E731
            logits = self.tc_logits(ex(z), ex(cl), ex(last), ex(c_prev), c_new.reshape(-1, 3))
            return tuple(t.view(-1, K) for t in self.tc_decode(logits))
        return self.tc_decode(self.tc_logits(z, cl, last, c_prev, c_new))
