# mujoco_deploy：super_loco v3 · 13 DoF 部署（MuJoCo sim2sim + 真机）

| 别名 | checkpoint | 任务 | 动作 |
|---|---|---|---|
| `--model 13` | `../isaaclab/checkpoint/model_2000.pt`（run `v3a_full13`） | Unitree-G1-SuperLoco-13 | 双腿 12 + waist_yaw = 13；腰 roll/pitch 锁在 0（kp 500 / kd 10） |

机器人模型：MuJoCo 后端从 `unitree_ros/robots/g1_description/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf` 构建。
默认路径是本目录下的 `unitree_ros/`（`git clone --depth 1 https://github.com/unitreerobotics/unitree_ros.git`），也可以用 `--desc` 或环境变量 `G1_DESC` 指定。

v3 是针对偏航漂移的版本（航向误差输入 + 航向保持 / 路径保持 / 速度偏差惩罚 + 速度估计头）。
**真机和仿真共用同一条代码路径**：`deploy.py` / `sim2sim.py` → `g1_core.Controller.run` → `sl_policy.SuperLocoV3Policy.step`，只有后端不同（`RealG1` 走 DDS，`SimG1` 是 MuJoCo 1 kHz 显式 PD + 力矩限幅）。

```
mujoco_deploy/
├── sl_policy.py          # 策略：观测管线 + numpy 网络（含 vel_head）+ 指令 / 步态时钟 / 航向参考 + 手臂脚本（与训练逐项对应）
├── g1_core.py            # 真机 DDS 后端 / MuJoCo 后端（可放圆柱）/ 启动流程 / 安全保护 / 日志 / HeadingHold 外环
├── deploy.py             # 键盘遥控（真机 / 仿真同一入口），自动记录每次状态切换的响应时间
├── cylinder_test.py      # 圆柱（人）避让场景：真机 / 仿真同一入口，记录每个事件的切换与响应时间
├── response.py           # 状态切换 / 响应时间定义（v3 判定带）+ 腿部里程计速度估计
├── sim2sim.py            # MuJoCo 脚本化评测：trace / agility / drift / walk / cylinder，可录视频
├── models/
│   ├── g1_kinematic.xml  # 腿部里程计用的纯运动学模型
│   └── v3a_full13_2000/  # weights.npz, deploy_config.json, robot.json, trace.npz(Isaac 金标准), verification.json
├── tools/
│   ├── check_robot.py          # 上机前只读检查：rt/lowstate、运控模式、rt/lowcmd 上有没有别的发布者（识别 SL03 标签）
│   ├── export_and_trace.py     # 在 Isaac Lab 里跑：导出权重 / 关节参数，并录确定性轨迹（同 ../isaaclab/isaaclab_overlay/run_scripts/）
│   ├── analyze_real.py         # 离线重放遥控日志，重算每次切换的响应时间 / 制动时间与距离
│   ├── make_deploy_config.py   # robot.json(Isaac 序) -> deploy_config.json(SDK 序)
│   ├── make_kinematic_model.py
│   └── verify_against_isaac.py # 用 Isaac 轨迹逐拍对拍部署代码（含航向参考）
└── logs/                 # sim2sim 指标、视频、遥控日志
```

---

## 1. 网络与输入（v3，已从 checkpoint 与 Isaac 环境核实）

| 模块 | 输入 | 结构 | 输出 |
|---|---|---|---|
| encoder | hist：25 帧 × 79，按帧展平（1975） | [256, 128] ELU | z (64) |
| contact_head | z | [64] ELU | 2 → sigmoid = 左/右脚着地概率 |
| **vel_head（v3 新增）** | z | [64] ELU | 3 = 机身线速度估计 |
| actor | [policy(5 帧 × 93), z, contact, vel]（**534**） | [512, 256, 128] ELU | 13 |

**policy 观测**（history 5，按"项"拼接，每项内部最旧→最新；P = 93）：v2 的 92 维 + 末尾 **heading_error (1)**。

| 项 | 维度 | 说明 |
|---|---|---|
| base_ang_vel × 0.2 / projected_gravity / c_t / [sin, cos] 相位 | 3 / 3 / 3 / 2 | 同 v2 |
| joint_pos − default / joint_vel × 0.05（Isaac 关节序） | 29 / 29 | 同 v2 |
| last_action / c_{t−1} / Δc / intent / intent_mask | 13 / 3 / 3 / 3 / 1 | 同 v2（intent 部署恒 0） |
| **heading_error** | 1 | wrap(IMU 偏航 − ψ_ref)，限幅 ±0.5 rad |

**ψ_ref（参考航向）**：切换后 1.5 s 窗口内 ψ_ref = 当前 IMU 偏航（跟随，误差为 0）；窗口外 ψ_ref += c_wz·dt。复位后第一拍也跟随。
即策略只在"同一段指令持续超过 1.5 s"时去纠偏 —— 这是训练的设计，见第 3 节"跨段累积"。

**指令 / 时钟时序**（与 `TransitionCommand._update_command` 一致）：每拍先 `t_since += dt`，切换时 `t_since = 0` → standing（从静止起步时相位置为 0.55 或 0.05，训练各 50%）→ ψ_ref / heading_error → 相位推进 → 组观测 → 推理。
**窗口边界**：Isaac 的 `t_since` 是 float32 累加，75 拍后 = 1.4999992 < 1.5，窗口实际 76 拍；部署用 `t_since < 1.5 + dt/2` 复现（不这样会差一拍，ψ_ref 锚点差 ~0.004 rad）。

动作、手臂摆动、PD 增益、指令限幅与死区与 v2 相同（`deploy_config.json`）。

---

## 2. 与训练的一致性（`tools/verify_against_isaac.py`）

Isaac（v3 源码、单环境、关掉观测噪声 / 域随机化 / IMU 偏航慢漂）录 36 s：前进 0.6 → 1.2 → 急停 → 后退 → 左移 4 s → 右移 4 s → 前进右转 → 原地左转 → 斜走 → 停。
把每拍原始状态（关节、陀螺、重力投影、**IMU 四元数**、指令）喂给部署代码，ψ_ref / t_since 由部署代码自己闭环维护，不从轨迹注入：

| 检查项 | 最大误差 |
|---|---|
| numpy 网络（actor）vs Isaac act_inference | 1.8e−6 |
| vel_head vs Isaac | 6.9e−7 |
| 部署组的 policy / hist 观测 | 5.0e−6 |
| 动作 | 5.0e−6 |
| heading_error 观测（1027 拍非零） | 1.4e−6 |
| ψ_ref | 1.2e−6 |
| t_since | 3.8e−6 |
| 腿部 PD 目标 | 1.3e−6 |
| c_{t−1} 切换逻辑 | 0 |

全部是 float32 舍入级别。已知、可解释的差别（与 v2 相同）：
- 手臂摆动目标只在 7 个切换拍上不同：录轨迹时在 apply 之前改指令的伪影，部署公式与训练相同。
- standing 有 2 拍不同：训练里"站稳"用真值速度 + 脚底接触，部署默认只用 0.8 s 超时（训练里同样存在的路径）；`--settle estimate` 可用接触估计头近似。

速度估计头在 Isaac 里对真值的 RMSE：vx 0.08 / vy 0.06 m/s（MuJoCo 中 0.07 / 0.05）。

---

## 3. MuJoCo sim2sim

```bash
cd mujoco_deploy
```

指标（无视频，`--fast` 不按实时跑）：

```bash
python3 sim2sim.py --model 13 --cmd-mode step --fast --scenes trace,agility,drift --out logs/sim2sim_13_step.json
```

走路 + 圆柱场景录视频（离屏渲染）：

```bash
MUJOCO_GL=egl python3 sim2sim.py --model 13 --cmd-mode step --fast --scenes walk,cylinder --heading-hold --video logs/mujoco_v3a_13
```

实时窗口看圆柱场景：

```bash
python3 sim2sim.py --model 13 --cmd-mode step --scenes cylinder --heading-hold --viewer
```

键盘遥控演练（和真机一样的按键）：

```bash
python3 deploy.py --sim --viewer --model 13
```

### 3.1 场景

- **walk（38 s）**：站立 → 前进 0.6 → 1.0 → 急停 → 后退 0.5 → 停 → 左移 0.35 → 右移 0.35 → 原地左转 180° → 前进 → 弧线右转 → 斜走 → 停。
- **cylinder（35 s）**：宽缝（0.75 m）直走 → 停、左转 90°、侧身过 0.60 m 窄缝（两对圆柱）→ 转回 → 前方有人急停、后退 → 服务生式侧让、等待 → 绕过 → 回原路线（前方绕行车道上还有第二个人）→ 停。
  圆柱按指令链的名义轨迹摆放（部署代码自己的 step/smooth 指令管线 + 0.3 s 一阶滞后），**策略看不到圆柱**，纯靠跟踪精度；间隙按随朝向转动的矩形脚印（半宽 0.225、后 0.125、前 0.20 m）算。圆柱只做可视化和间隙计算，不参与碰撞。

### 3.2 结果（全部场景、两种指令模式都不倒）

| 指标 | MuJoCo（step） | Isaac 评测（v3a_13 @2000） |
|---|---|---|
| 同指令序列速度曲线与 Isaac 的差（RMSE vx / vy / wz） | 0.024 / 0.035 / 0.10 | — |
| 稳态线速度跟踪 RMSE | 0.04–0.08 m/s | — |
| 急停 0.6 → 0 | 0.28 s / 0.10 m | — |
| 急停 1.2 → 0 | 0.64 s / 0.36 m | 0.67 s / 0.38 m |
| 急停 1.5 → 0 | 0.74 s / 0.52 m | 0.76 s / 0.51 m |
| 原地 2 rad/s 实际角速度 | 1.96 | — |
| 10 s 保持的航向变化：后退 0.5 / 左移 0.4 / 右移 0.4 / 前进 0.6 / 前进 1.0 | +1.7° / +1.0° / −1.2° / +1.9° / +1.3° | 平均绝对值 5–8° |
| 同上，横向偏移 | 0.16 / 0.18 / 0.08 / 0.30 / 0.50 m | — |

对比 v2：MuJoCo 中左/右移的偏航是 1–2 °/s（10 s 约 10–20°），v3 降到 10 s 内 1–2°。

**圆柱场景**（最小间隙 < 0 = 脚印与圆柱重叠；每种设置跑 5 个随机种子 = 起步相位的随机选择不同）：

| 指令模式 | 纯开环（只靠策略） | 打开路线航向保持（`--heading-hold` = deploy 的 H 键） |
|---|---|---|
| step | 2/5 次有接触（最差 −0.09 m，撞最后一个人） | **0/5 次接触**，最小间隙 +0.025 ~ +0.061 m |
| smooth | 3/5 次有接触（最差 −0.20 m） | 3/5 次轻蹭（−0.04 m，0.60 m 窄缝处），其余 +0.016 m |

smooth 模式下转向指令按斜坡过渡，左转 90° 实际到 95–98°，进 0.60 m 窄缝（每侧只有 ~14 cm 余量）时已横偏 ~0.1 m。
**真机第一次过窄缝：用 step 模式 + H，或把缝放宽到 ≥ 0.7 m。** 全部设置都不倒。

为什么开环还会偏：长段直行时 v3 自己纠偏很好（上表），但**转弯过冲（左转 90° 实际 94–99°）和短段 / 停顿中的小转动**都发生在 1.5 s 窗口内，ψ_ref 在窗口内跟随实际航向，误差被"重新锚定"后不会再被纠回。多段切换的场景（圆柱场景有 15 段）会累积到 ~10°。
这是训练设计决定的，部署层用 `HeadingHold`（g1_core）补：参考航向按操作者的 wz 指令 / R、L 转身积分（跨段、停下也不丢），走直线时用 IMU 偏航闭环纠回（k = 1，限幅 0.5 rad/s）。它就是导航层的航向闭环，真机和仿真同一份代码。

视频（运行上面的录像命令后生成在 `logs/`；随包附带的两段在 `../media/`）：

| 文件 | 内容 |
|---|---|
| `mujoco_v3a_13_step_hold_walk.mp4` | 走路场景，step，航向保持 |
| `mujoco_v3a_13_step_hold_cylinder.mp4` | 圆柱场景，step，航向保持（无接触） |
| `mujoco_v3a_13_step_walk.mp4` / `..._step_cylinder.mp4` | 纯开环对照（圆柱场景末段撞第二个人） |
| `mujoco_v3a_13_smooth_hold_walk.mp4` / `..._smooth_hold_cylinder.mp4` | 真机默认的 smooth 模式 |

画面顶部：场景段名、指令、实测速度、送进网络的 heading_error、圆柱间隙；蓝点是骨盆轨迹。

`deploy.py --sim` 端到端（按键脚本：起步 → 加速 → 停 → 后退 → 停 → 左移 → 停 → R 右转 90° → H 开航向保持 → 右移 → X 急停）：11 次切换全部 1.5 s 内响应，平均 0.21 s；R 转身 −90° 实际 −87.5°；推理约 2 ms。

---

## 4. 真机

环境：Python + numpy + mujoco + [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python)（含 cyclonedds）。下面用 `<网卡名>` 表示连 G1 的网卡（`ip a` 查看）。

> ⚠️ 全程挂保护绳，旁边有人拿遥控器（SELECT = 立即阻尼）。第一次：smooth 模式、默认保守速度上限；侧移 / 后退 / 多段动作按 H 开航向保持。

### 4.1 上机顺序（每次都按这个来）

**第 0 步：关掉其他控制程序**（别的程序残留的低层指令会覆盖本程序）：

```bash
ps aux | grep -iE "deploy|cylinder|g1_|sdk" | grep -v grep
```

有残留就 `kill <pid>`。

**第 1 步：遥控器进调试模式**：机器人吊起 → L2+B（阻尼）→ L2+R2（调试模式）。

**第 2 步：只读检查（不发任何指令，机器人不会动）**：

```bash
python3 tools/check_robot.py --net <网卡名>
```

第 3 项必须是"没有其他程序在发低层指令 ✓"。运控模式查询在调试模式下也可能返回 `ai`，单凭这一项不能下结论；决定性的是第 3 步里的"PD 跟随偏差"。

**第 3 步：走路（键盘遥控）**：

```bash
python3 deploy.py --net <网卡名> --model 13 --skip-release
```

**或者 圆柱（人）避让场景**（先单个急停场景，速度 ×0.8）：

```bash
python3 cylinder_test.py --net <网卡名> --model 13 --scenario C9_sudden --speed-scale 0.8 --skip-release
```

```bash
python3 cylinder_test.py --net <网卡名> --model 13 --scenario all --speed-scale 0.8 --skip-release
```

真人走过来时手动按空格触发：

```bash
python3 cylinder_test.py --net <网卡名> --model 13 --scenario all --trigger manual --speed-scale 0.8 --skip-release
```

仿真演练（同一程序，换成 `--sim --viewer`）：`python3 deploy.py --sim --viewer --model 13`、`python3 cylinder_test.py --sim --viewer --model 13 --scenario all`。

### 4.2 低层指令来源：保证只有本程序在控制电机

`rt/lowcmd` 是谁发的，部署程序**逐条确认**，不靠推测：

1. **打标签**：本程序发出的每条 `rt/lowcmd` 在 `reserve[0..3]` 写 `[0x534C3033 "SL03", pid, 本次运行随机令牌, 序号]`。
   `reserve` 是 LowCmd_ 的保留字段，计入 CRC、电机驱动不使用（已用 SDK 验证：赋值后 CRC 正确、DDS 序列化 / 反序列化原样保留）。
2. **监听分类**：程序同时订阅 `rt/lowcmd`，每条按标签分为
   - 本程序（魔数 + 本次令牌一致）
   - 另一个 super_loco_v3 部署进程（魔数一致、令牌不同 → 报出它的 pid）
   - 无标签（机载运控 / deploy_g1.py / 其他 SDK 程序）
3. **硬性门槛**（不满足就拒绝继续，进入阻尼）：最近 1 s 内外来指令 = 0，**且**本程序的指令确实在回环里看到（≥ 12.5 条/秒，正常 50 条/秒）。
   检查点：[1/3] 零力矩（状态行实时显示）→ 回默认姿态后 → [2/3] 启动策略前 → 策略运行中每 1 s。终端上会打印明确结论，例如：
   `rt/lowcmd 来源：仅本程序 ✓  本程序(pid 19372, 令牌 bb0016a4) 50 条/秒；外来 0`
   有外来指令时：`rt/lowcmd 来源：✗ 有外来指令 …；无标签来源（机载运控 / deploy_g1.py / 其他 SDK）500 条/秒`，并拒绝继续。
   每次检查都写进日志事件 `cmd_source_check`。
4. **腿部 PD 跟随检查**（决定性的物理证据）：实测力矩 vs kp(q*−q)−kd·dq 的相对偏差。腿真正执行本程序指令时 0.02–0.05，被别的控制器覆盖时 0.4–1.0。回默认姿态后和启动前 > 0.25 拒绝启动；运行中 > 0.4 立即阻尼。

本地验证：回环网卡上用真 DDS 测过，只有本程序时显示"仅本程序 ✓"，另起一个无标签发布者立刻判为外来。

### 4.3 按键与参数

| 按键 | 作用 |
|---|---|
| W / S / A / D | 前 / 后 / 左移 / 右移，同方向再按 +0.1 |
| Z / C | 左 / 右转（叠加 0.5 rad/s，再按 +0.5） |
| R / L | 原地右 / 左转 90°（IMU 闭环） |
| 空格 | 停（smooth 下斜坡减速；step 下阶跃急停） |
| X | 立即阶跃停 |
| H | 开 / 关**路线航向保持**（v3：参考航向跨段保持，转身后自动更新） |
| Q Q | **1.5 s 内连按两次**才结束遥控 → 策略保持站立（方向键无效，状态行显示【已结束遥控】）；G 恢复遥控，Enter 进入阻尼。单按一次只提示（Q 紧挨 W，防误碰） |
| 遥控器 SELECT / Ctrl+C | 立即阻尼 |

常用参数：`--cmd-mode step`、`--vx-max 1.0 --vx-back-max 0.6 --vy-max 0.5 --wz-max 1.5`、`--heading-hold`（启动即开）、`--hold-k 1.0 --hold-max 0.5`、`--swing-scale 0.5`、`--settle estimate`、`--seed N`。

**安全保护**（阈值按 v3 在 MuJoCo 全部场景、step / smooth 实测标定）：
- 倾角 > 50°、lowstate 超时 100 ms、网络输出 NaN、任何异常 → 阻尼（kp=0, kd=8）并保存日志。
- 失稳保护：roll/pitch 角速度 > 1.5 rad/s（正常最大 1.01）或偏航 > 3.0 rad/s（正常最大 2.38）连续 3 拍；
  动作打满 ±5 连续 **8** 拍（`--guard-sat-ticks`；v3 在 1.5 m/s 阶跃急停时正常会打满 3 拍，v2 的"3 拍"阈值会误触发，已改）。
- 启动前躯干倾斜 ≤ 4°（`--start-tilt`）。

**响应时间记录**：每次切换记录 `t_switch / c_prev / c_new / phase / response_time / braking_time / braking_dist`，存 `logs/teleop_*.response.json`；判定带为 v3 训练值
|v_xy − c_xy| ≤ 0.15 + 0.1|c_xy| 且 |wz − c_wz| ≤ 0.3 + 0.15|c_wz|（去掉了 v2 的 +0.15|c_xy|）。

### 4.4 上机前必须确认

1. **IMU 偏航**：v3 的 heading_error 直接用 `rt/lowstate` 骨盆 IMU 四元数的偏航。训练里有每回合 ±0.01 rad/s 的偏航慢漂（约 ±0.6°/s）；静止 10 s 偏航变化 > 5° 先处理 IMU。heading_error 只在窗口外累积、限幅 ±0.5 rad。
2. **腰**：腰 roll/pitch 用 kp 500 / kd 10 锁在 0，与训练 waist_lock 执行器相同。
3. **手部**：Inspire 手指不受控（训练里是固定关节，只保留质量）。
4. **推理耗时**：约 2–4 ms，20 ms 周期内够用。已限制 BLAS 单线程，避免抢占 DDS 回调。笔记本请关闭省电模式（降频会让控制循环偶尔超过 20 ms）。

---

## 5. 重新导出 / 验证（换 checkpoint 时）

在装好叠加包的 Isaac Lab 环境里（见 `../isaaclab/README.md`）：

```bash
python tools/export_and_trace.py --task Unitree-G1-SuperLoco-13 --checkpoint <model.pt> --out models/<名字>
```

然后：

```bash
python3 tools/make_deploy_config.py models/<名字> && python3 tools/verify_against_isaac.py models/<名字>
```

本包只接了 13 DoF；15 DoF（多腰 roll/pitch 动作）需要另外处理动作映射与腰部执行器。
