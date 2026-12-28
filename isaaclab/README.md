# 在 Isaac Lab 中加载 / 评测 / 续训

只想在仿真里看效果或部署，用上一级的 `mujoco_deploy/` 就够了（不需要 GPU）。本目录给需要在 Isaac Lab 里复现训练环境的人。

```
isaaclab/
├── checkpoint/
│   ├── model_2000.pt            # rsl_rl checkpoint：网络权重 + 优化器 + 课程状态（infos["sl_state"]）
│   ├── params/                  # 训练程序自动保存：env.yaml / agent.yaml / env_cfg.py / deploy.yaml（原样，含训练机路径）
│   └── git/unitree_rl_lab.diff  # 训练时 unitree_rl_lab 的 git diff（原样）
└── isaaclab_overlay/
    ├── unitree_rl_lab_tracked_files.patch   # 对上游已有文件的修改（unitree.py 改用 URDF、export_deploy_cfg.py）
    ├── files/                               # 新增源码，按 unitree_rl_lab 仓库内的相对路径存放
    │   ├── scripts/rsl_rl/{train,eval,demo}_super_loco.py
    │   └── source/unitree_rl_lab/unitree_rl_lab/
    │       ├── assets/robots/g1_ftp.py      # G1 29 DoF + Inspire FTP 手（自动生成手指锁定的 URDF）
    │       └── tasks/locomotion/{super_loco, ftp_mdp, robots/g1/ftp_walk, robots/g1/super_loco}
    └── run_scripts/                         # 训练链路的启动脚本 + 导出部署权重的 export_and_trace.py
```

## 1. 环境

| 组件 | 版本 |
|---|---|
| Isaac Sim | 5.1.0 |
| Isaac Lab | 0.47.2（isaaclab_tasks 0.11.6，isaaclab_rl 0.4.4） |
| rsl-rl-lib | 3.0.1 |
| PyTorch | 2.7.0（CUDA 12.8） |
| unitree_rl_lab | 上游 `unitreerobotics/unitree_rl_lab` 提交 `4960b84` + 本目录叠加 |
| 机器人模型 | 上游 `unitreerobotics/unitree_ros` 的 `robots/g1_description/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf` |

## 2. 安装叠加包

下面假设已经按 Isaac Lab 官方文档装好 Isaac Sim 5.1 + Isaac Lab，`OVERLAY` 指向本目录下的 `isaaclab_overlay`。

```bash
git clone https://github.com/unitreerobotics/unitree_rl_lab.git && cd unitree_rl_lab && git checkout 4960b84
```

```bash
git apply $OVERLAY/unitree_rl_lab_tracked_files.patch && cp -r $OVERLAY/files/. .
```

```bash
pip install -e source/unitree_rl_lab
```

```bash
git clone --depth 1 https://github.com/unitreerobotics/unitree_ros.git ../unitree_ros
```

然后把 `source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py` 里的 `UNITREE_ROS_DIR` 改成 `unitree_ros` 的绝对路径。`g1_ftp.py` 第一次导入时会在 `g1_description/` 下生成手指锁定版 URDF（`g1_29dof_ftp_locked_fingers.urdf`）。

注册的任务：`Unitree-G1-SuperLoco-13`（本 checkpoint）、`Unitree-G1-SuperLoco-15`（多腰 roll/pitch，本包不含其权重）。

## 3. 评测

转换矩阵（7 种当前运动状态 × 6 种目标指令，每格 48 个环境；输出 `matrix.json` 和热力图）：

```bash
python scripts/rsl_rl/eval_super_loco.py --task Unitree-G1-SuperLoco-13 --checkpoint /path/to/isaaclab/checkpoint/model_2000.pt --out eval_v3a_13_2000
```

漂移测试（保持指令 10 s，统计航向漂移与横向偏移）：

```bash
python scripts/rsl_rl/eval_super_loco.py --task Unitree-G1-SuperLoco-13 --checkpoint /path/to/model_2000.pt --drift --envs_per_cell 32 --out drift_v3a_13_2000
```

行进中急转扫描（前进速度 × 转向角速度）：

```bash
python scripts/rsl_rl/eval_super_loco.py --task Unitree-G1-SuperLoco-13 --checkpoint /path/to/model_2000.pt --turn_sweep --out turn_v3a_13_2000
```

本 checkpoint 在 Isaac 中的结果（16 env/格）：转换成功率 0.98、跌倒率 0.003、平均响应 0.43 s；
急停 1.2→0 0.67 s / 0.38 m，1.5→0 0.76 s / 0.51 m；1.2 m/s + 2 rad/s 急转实际角速度 1.63 rad/s；
10 s 漂移测试航向变化平均绝对值：前进 0.5 为 5.8°，前进 1.0 为 8.2°，后退 0.5 为 5.2°，左移 0.4 为 7.5°，右移 0.4 为 8.0°。

## 4. 续训

rsl_rl 的 `--resume` 从 `logs/rsl_rl/g1_super_loco/<run>/` 读 checkpoint，先把文件放进去：

```bash
mkdir -p logs/rsl_rl/g1_super_loco/v3a_full13_release && cp /path/to/isaaclab/checkpoint/model_2000.pt logs/rsl_rl/g1_super_loco/v3a_full13_release/
```

```bash
python scripts/rsl_rl/train_super_loco.py --headless --task Unitree-G1-SuperLoco-13 --num_envs 4096 --max_iterations 1000 --run_name v3a_full13_ft --resume --load_run "^v3a_full13_release$" --checkpoint model_2000.pt
```

课程状态（L4 阶段、三轴敏捷倍数 ×2.4、格子成功率统计）随 checkpoint 一起恢复。从 v2 权重热启动 v3 用 `--init_v2 <v2 checkpoint>`。完整训练链路见 `../TRAINING_PARAMS.md` 第 8 节和 `run_scripts/`；脚本里用 `G1_RL_ROOT` 指向包含 `env/`（Python 环境）和 `unitree_rl_lab/` 的工作目录。

## 5. 导出给部署代码

```bash
python $OVERLAY/run_scripts/export_and_trace.py --task Unitree-G1-SuperLoco-13 --checkpoint /path/to/model.pt --out export_v3a
```

会输出 `weights.npz`、`robot.json` 和 `trace.npz`（确定性的 Isaac 金标准轨迹）。拷到 `mujoco_deploy/models/<名字>/` 后：

```bash
python3 tools/make_deploy_config.py models/<名字> && python3 tools/verify_against_isaac.py models/<名字>
```
