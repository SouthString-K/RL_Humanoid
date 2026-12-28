"""Task registration for super_loco (code lives in tasks/locomotion/super_loco; train with scripts/rsl_rl/train_super_loco.py)."""

import gymnasium as gym

_PKG = "unitree_rl_lab.tasks.locomotion.super_loco"
for _n in ("13", "15"):
    gym.register(
        id=f"Unitree-G1-SuperLoco-{_n}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{_PKG}.env_cfg:SuperLoco{_n}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{_PKG}.agents:SuperLoco{_n}PPORunnerCfg",
        },
    )
