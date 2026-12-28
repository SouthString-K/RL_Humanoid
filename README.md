# super_loco v3 · Unitree G1 13 DoF 敏捷运动策略

面向**快速状态切换**（急停、折返、起步、侧移、急转）并**抑制偏航漂移**的 G1 速度跟踪策略。
只控制双腿 12 个关节 + 腰 yaw，手臂由脚本摆动，策略只跟踪速度指令 (vx, vy, wz)，不感知障碍物。

<p>
<img src="media/preview_cylinder.png" width="49%"> <img src="media/preview_walk.png" width="49%">
</p>

| 能力 | 数值（MuJoCo sim2sim，step 指令） |
|---|---|
| 指令范围 | vx −0.8 ~ 1.5 m/s，vy ±0.6 m/s，wz ±2.0 rad/s |
| 急停 1.5 m/s → 0 | 0.74 s / 0.52 m（Isaac 0.76 s / 0.51 m） |
| 急停 1.2 m/s → 0 | 0.64 s / 0.36 m |
| 状态切换平均响应 | 0.34 s |
| 10 s 直行 / 后退 / 侧移的航向漂移 | 1–2° |
| 原地 2 rad/s 实际角速度 | 1.96 rad/s |

## 目录

```
super_loco_v3_13dof/
├── README.md               # 本文件：快速开始
├── TRAINING_PARAMS.md      # 训练参数全表（指令采样、课程、观测、奖励、域随机化、PPO、训练链路）
├── mujoco_deploy/          # ★ 导入即用：MuJoCo 仿真 + 真机部署（纯 numpy 推理，不需要 GPU / Isaac）
│   ├── models/v3a_full13_2000/   # weights.npz（导出的网络权重）、deploy_config.json（关节 / 增益 / 指令参数）
│   ├── sim2sim.py                # 脚本化仿真：walk / cylinder / agility / drift / trace，可录视频
│   ├── deploy.py                 # 键盘遥控（仿真加 --sim；真机走 unitree_sdk2 DDS，同一份代码）
│   ├── cylinder_test.py          # 圆柱（人）避让场景测试
│   └── README.md                 # 部署细节：观测管线、与训练的一致性验证、真机流程与安全保护
├── isaaclab/               # 原始训练产物，用于在 Isaac Lab 中加载 / 评测 / 续训
│   ├── checkpoint/model_2000.pt  # rsl_rl checkpoint（含优化器与课程状态）
│   ├── checkpoint/params/        # 训练时自动保存的 env.yaml / agent.yaml / env_cfg.py / deploy.yaml
│   ├── isaaclab_overlay/         # 叠加到上游 unitree_rl_lab 的源码与补丁、训练脚本
│   └── README.md
└── media/                  # 仿真视频
```

## 快速开始：MuJoCo 仿真（约 5 分钟）

需要 Python ≥ 3.9。

**1. 安装依赖**

```bash
pip install "numpy>=1.24" "mujoco>=3.1" pillow
```

**2. 获取 G1 机器人模型**（Unitree 官方 `unitree_ros`，只需要 `g1_description`），放到 `mujoco_deploy/unitree_ros/`：

```bash
cd mujoco_deploy && git clone --depth 1 https://github.com/unitreerobotics/unitree_ros.git
```

已有 `unitree_ros` 的话，不用重新下载，设置环境变量即可：`export G1_DESC=/你的路径/unitree_ros/robots/g1_description`。

**3. 看走路和圆柱场景**（实时窗口）：

```bash
python3 sim2sim.py --model 13 --cmd-mode step --scenes walk,cylinder --heading-hold --viewer
```

**4. 键盘遥控**（W/A/S/D 平移，Z/C 转向，R/L 原地转 90°，空格停，H 航向保持，Q 连按两次结束）：

```bash
python3 deploy.py --sim --viewer --model 13 --cmd-mode step
```

**5. 无界面跑指标 / 录视频**：

```bash
python3 sim2sim.py --model 13 --cmd-mode step --fast --scenes trace,agility,drift --out logs/metrics.json
```

```bash
MUJOCO_GL=egl python3 sim2sim.py --model 13 --cmd-mode step --fast --scenes walk,cylinder --heading-hold --video logs/demo
```

**6. 校验部署代码与训练一致**（用随包的 Isaac 金标准轨迹逐拍对比，应输出"一致 ✅"）：

```bash
python3 tools/verify_against_isaac.py models/v3a_full13_2000
```

## 在你自己的仿真 / 控制程序里使用

最小用法（每 20 ms 调一次）：

```python
from sl_policy import SuperLocoV3Policy

pol = SuperLocoV3Policy("models/v3a_full13_2000", cmd_mode="step")   # 或 "smooth"
pol.reset()
# st 需要的字段：q / dq（29 维，G1 SDK 电机顺序）、gyro（骨盆机体系角速度）、proj_g（重力投影）、yaw（IMU 偏航）
target_q, cmd_used, action, infer_ms = pol.step(st, (vx, vy, wz))
# target_q：29 维关节目标（SDK 顺序），配合 pol.kp / pol.kd 做 PD；控制频率 50 Hz
```

关键参数（都在 `models/v3a_full13_2000/deploy_config.json`）：

| 项 | 值 |
|---|---|
| 控制频率 | 50 Hz（训练 200 Hz 物理 × 4） |
| 动作 | 13 维：双腿 12 + waist_yaw；目标 = default + 0.25 × clip(a, ±5) |
| PD 增益 | 髋 pitch/roll/yaw 100 / 2，膝 150 / 4，踝 40 / 2，腰 yaw 200 / 5，腰 roll/pitch 500 / 10（锁定），手臂 40 / 1 |
| 观测 | policy 5 帧 × 93 + 本体历史 25 帧 × 79（详见 `mujoco_deploy/README.md` 第 1 节） |
| 推理 | 纯 numpy，CPU 约 2 ms / 次 |

**航向保持（建议打开）**：策略本身在一段指令持续 1.5 s 以上时会自己纠正偏航，但切换瞬间（转弯过冲、短段、停顿）产生的误差会被保留下来。连续多段指令时，用 `--heading-hold`（遥控时按 H）打开外环：它按指令 wz 维护路线航向，在走直线时用 IMU 纠回。圆柱场景里这样做 5/5 次无接触；不开时 2/5 次会蹭到圆柱。

## 在 Isaac Lab 中加载 / 评测 / 续训

见 [`isaaclab/README.md`](isaaclab/README.md)。

## 真机

`mujoco_deploy/deploy.py` 和 `cylinder_test.py` 去掉 `--sim`、加 `--net <网卡名>` 就走真机（unitree_sdk2_python）。
上机流程、安全保护、指令来源检查见 [`mujoco_deploy/README.md`](mujoco_deploy/README.md) 第 4 节。**务必挂保护绳，并先在调试模式下运行。**
