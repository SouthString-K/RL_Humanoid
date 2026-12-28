"""super_loco PPO 配置：SuperLocoActorCritic（共享编码器 + Transition Critic）+ SuperLocoPPO（CaT + 辅助损失）。"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg

from .learning.symmetry import compute_symmetric_states


@configclass
class SuperLocoActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = "SuperLocoActorCritic"
    init_noise_std: float = 1.0
    actor_obs_normalization: bool = False
    critic_obs_normalization: bool = False
    actor_hidden_dims: list[int] = [512, 256, 128]
    critic_hidden_dims: list[int] = [512, 256, 128]
    activation: str = "elu"
    encoder_hidden_dims: list[int] = [256, 128]
    latent_dim: int = 64
    contact_hidden_dims: list[int] = [64]
    vel_hidden_dims: list[int] = [64]
    tc_hidden_dims: list[int] = [256, 128]
    window: float = 1.5
    risk_max: float = 3.0


@configclass
class SuperLocoPPOCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "SuperLocoPPO"
    tc_loss_coef: float = 1.0
    contact_loss_coef: float = 0.5
    vel_loss_coef: float = 1.0
    tc_batch_size: int = 4096
    tc_buffer_size: int = 100_000
    tc_ready_min_samples: int = 50_000
    tc_ready_max_ece: float = 0.1


@configclass
class SuperLoco13PPORunnerCfg(BasePPORunnerCfg):
    experiment_name = "g1_super_loco"
    run_name = "full13"
    max_iterations = 6000
    save_interval = 100
    clip_actions = 5.0
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = SuperLocoActorCriticCfg()
    algorithm = SuperLocoPPOCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(use_data_augmentation=True, data_augmentation_func=compute_symmetric_states),
    )


@configclass
class SuperLoco15PPORunnerCfg(SuperLoco13PPORunnerCfg):
    run_name = "full15"
