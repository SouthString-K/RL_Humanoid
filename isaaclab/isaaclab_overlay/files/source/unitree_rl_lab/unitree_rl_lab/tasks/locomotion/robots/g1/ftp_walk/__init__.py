import gymnasium as gym

for _stage in ("S1", "S2", "S3", "S4", "S4b", "S5", "S5b", "S6", "S6A", "S6B"):
    gym.register(
        id=f"Unitree-G1-FTP-Walk-{_stage}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{_stage}EnvCfg",
            "play_env_cfg_entry_point": f"{__name__}.env_cfg:PlayEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:{_stage}PPORunnerCfg",
        },
    )
