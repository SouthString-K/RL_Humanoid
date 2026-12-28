from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg

from unitree_rl_lab.tasks.locomotion.ftp_mdp.symmetry import compute_symmetric_states


@configclass
class S1PPORunnerCfg(BasePPORunnerCfg):
    experiment_name = "g1_ftp_walk"  # shared by all stages so --resume finds the previous stage
    run_name = "s1"
    max_iterations = 3000
    # unbounded Gaussian samples once blew up action_rate (-1e7) and crashed S2; +-5 = +-1.25 rad
    clip_actions = 5.0


@configclass
class S2PPORunnerCfg(S1PPORunnerCfg):
    run_name = "s2"

    def __post_init__(self):
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True, data_augmentation_func=compute_symmetric_states
        )


@configclass
class S3PPORunnerCfg(S2PPORunnerCfg):
    run_name = "s3"
    max_iterations = 6000


@configclass
class S4PPORunnerCfg(S3PPORunnerCfg):
    run_name = "s4"
    max_iterations = 3000


@configclass
class S4bPPORunnerCfg(S4PPORunnerCfg):
    run_name = "s4b"
    max_iterations = 1500


@configclass
class S5PPORunnerCfg(S4bPPORunnerCfg):
    run_name = "s5"
    max_iterations = 3000


@configclass
class S5bPPORunnerCfg(S5PPORunnerCfg):
    run_name = "s5b"
    max_iterations = 1500


@configclass
class S6PPORunnerCfg(S5bPPORunnerCfg):
    run_name = "s6"
    max_iterations = 3000


@configclass
class S6APPORunnerCfg(S5bPPORunnerCfg):
    run_name = "s6a"
    max_iterations = 4000
    save_interval = 100


@configclass
class S6BPPORunnerCfg(S6APPORunnerCfg):
    run_name = "s6b"
