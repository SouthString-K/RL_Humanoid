"""super_loco v3 策略（v3a_full13 @2000）的部署实现：观测管线 + 网络前向 + 指令/步态时钟/航向参考 + 手臂脚本。

与训练逐项对应（训练代码 = 服务器当前 super_loco 源码 = run 目录 params/env_cfg.py）。相对 v2 的变化（v3）：
  1. policy 观测每帧末尾多 1 维 heading_error（可部署：IMU 偏航 - 参考航向，限幅 ±0.5 rad）
     参考航向 psi_ref：切换后 window(1.5 s) 内跟随实际偏航；窗口外按指令 wz 积分。复位后第一拍也跟随。
  2. 网络多一个速度估计头 vel_head：z -> MLP[64] ELU -> 3（机身线速度估计），其输出作为 actor 输入
  3. 从静止起步时步态相位直接置为 start_phase(0.55) 或 start_phase+0.5（训练各 50%）
  4. 指令时序与训练一致：每拍先 t_since += dt，发生切换时 t_since = 0（v2 部署代码里是先清零后累加，差一拍）

网络（SuperLocoActorCritic v3）
  encoder      : hist(25 帧 x F) 按帧展平 -> MLP[256,128] ELU -> z(64)            F = 79 (13)
  contact_head : z -> MLP[64] ELU -> 2 -> sigmoid = 左右脚着地概率估计
  vel_head     : z -> MLP[64] ELU -> 3 = 机身线速度估计（不过激活）
  actor        : [policy(5 帧 x P), z(64), contact(2), vel(3)] -> MLP[512,256,128] ELU -> 动作 13
                 P = 93 (13)；actor 输入 534
  rsl_rl MLP：Linear-ELU-...-Linear，最后一层无激活；无观测归一化。

policy 观测（每帧，history 5，按"项"拼接：每一项内部 最旧 -> 最新）
  base_ang_vel * 0.2 (3) | projected_gravity (3) | velocity_commands c_t (3) | gait_phase [sin, cos] (2)
  | joint_pos - default (29, Isaac 关节序) | joint_vel * 0.05 (29, Isaac 序) | last_action (13, 已裁剪到 ±5)
  | prev_command c_{t-1} (3) | command_delta c_t - c_{t-1} (3) | intent (3, 部署恒 0) | intent_mask (1, 部署恒 0)
  | heading_error (1)
hist 观测（每帧 F，history 25 = 0.5 s，按"帧"排列；与 v2 相同）
  base_ang_vel * 0.2 (3) | projected_gravity (3) | joint_pos_rel (29) | joint_vel * 0.05 (29) | last_action (13) | [sin, cos] (2)
历史缓冲在第一次写入时用当前帧填满（Isaac Lab CircularBuffer 行为）。

动作：target[动作关节] = default + 0.25 * clip(a, -5, 5)；动作关节 = 双腿 12 + waist_yaw。
手臂（训练 ArmSwingAction 的 SWING 模式）：手臂保持默认姿态，左/右肩 pitch ±= 0.2*clip(|vx|/0.8,0,1)*scale*cos(2πφ)*(非静止)。
腰 roll/pitch 不是动作：目标 0，kp 500 / kd 10（训练的 waist_lock 执行器）。

指令（TransitionCommand）：
  c_t 限幅到 vx[-0.8,1.5] vy[-0.6,0.6] wz[-2,2]，|v_xy|<0.05 且 |wz|<0.1 时置 0（死区）。
  "切换"时 c_{t-1} <- 切换瞬间的 c_t，t_since = 0；段内的小幅变化（摇杆微调）不改 c_{t-1}。
  步态时钟：周期 T = 0.8 - 0.15*clip(|vx|,0,1)；静止(standing)时冻结。
    standing = 死区 & (已 standing | 指令归零超过 0.8 s | 已站稳)；训练里"站稳"用真值速度与脚底接触，部署默认只用 0.8 s 超时，
    可选 settle_mode="estimate"：用接触估计头（双脚着地）+ IMU 偏航角速度近似。
  每拍顺序与 Isaac 一致：更新指令 -> 更新 standing（起步时置相位）-> 航向参考 -> 时钟推进 -> 组观测 -> 推理 -> 下发目标。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

# G1 SDK 电机顺序（rt/lowcmd / rt/lowstate 的 motor index 0..28）
SDK_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]  # fmt: skip

POLICY_HIST, ENC_HIST = 5, 25


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


class MLP:
    """rsl_rl.networks.MLP 的 numpy 版本（Linear 层下标 0,2,4,...；隐藏层 ELU，输出层线性）。"""

    def __init__(self, W: dict, prefix: str):
        self.layers = []
        i = 0
        while f"{prefix}_{i}_weight" in W:
            self.layers.append((W[f"{prefix}_{i}_weight"].astype(np.float32), W[f"{prefix}_{i}_bias"].astype(np.float32)))
            i += 2
        if not self.layers:
            raise KeyError(f"权重里没有 {prefix}")

    @property
    def in_dim(self):
        return self.layers[0][0].shape[1]

    @property
    def out_dim(self):
        return self.layers[-1][0].shape[0]

    def __call__(self, x):
        for k, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if k < len(self.layers) - 1:
                x = elu(x)
        return x


class SuperLocoV3Policy:
    """接口与 g1_core.Controller 兼容：step(state, cmd_target) -> (29 维 SDK 序目标, 实际指令, 动作, 推理 ms)。"""

    def __init__(self, model_dir, cmd_mode="smooth", acc_lin=1.0, acc_ang=2.0, switch_thr=0.09,
                 swing_scale=1.0, settle_mode="timeout", cmd_limits=None, start_phase_mode="random", seed=0):
        self.dir = Path(model_dir)
        C = json.loads((self.dir / "deploy_config.json").read_text())
        self.C = C
        W = dict(np.load(self.dir / "weights.npz"))
        self.enc, self.contact, self.vel_head, self.actor = MLP(W, "encoder"), MLP(W, "contact_head"), MLP(W, "vel_head"), MLP(W, "actor")
        # ---- 关节映射
        self.JN = SDK_JOINTS
        self.isaac = C["isaac_joint_names"]
        self.i2s = np.array([self.JN.index(n) for n in self.isaac])  # Isaac 序 -> SDK 序下标
        self.act_names = C["action_joint_names"]
        self.act_idx = np.array([self.JN.index(n) for n in self.act_names])  # 动作 -> SDK 下标
        self.nA = len(self.act_names)
        self.default = np.array(C["default_q_sdk"], dtype=np.float64)
        self.kp = np.array(C["kp_sdk"], dtype=np.float64)
        self.kd = np.array(C["kd_sdk"], dtype=np.float64)
        self.effort = np.array(C["effort_limit_sdk"], dtype=np.float64)
        self.armature = np.array(C["armature_sdk"], dtype=np.float64)
        self.scale = float(C["action_scale"])
        self.clip = float(C["action_clip"])
        self.dt = float(C["control_dt"])
        g = C["gait_clock"]
        self.T_max, self.T_min = g["period_max"], g["period_min"]
        self.st_lin, self.st_ang, self.settle_timeout = g["stand_lin_threshold"], g["stand_ang_threshold"], g["settle_timeout"]
        self.settle_ang = g["settle_ang"]
        self.window, self.head_clip, self.start_phase = g["window"], g["head_err_clip"], g["start_phase"]
        self.start_phase_mode = start_phase_mode  # random（训练分布）/ fixed（总是 start_phase）
        self.rng = np.random.default_rng(seed)
        lim = cmd_limits or C["cmd_limits"]
        self.lim = np.array([lim["vx"], lim["vy"], lim["wz"]], dtype=np.float64)
        A = C["arm_swing"]
        self.swing_amp, self.swing_full = A["amplitude"], A["full_swing_speed"]
        self.swing_scale = swing_scale
        self.iLS, self.iRS = self.JN.index("left_shoulder_pitch_joint"), self.JN.index("right_shoulder_pitch_joint")
        self.cmd_mode, self.acc = cmd_mode, np.array([acc_lin, acc_lin, acc_ang])
        self.switch_thr = switch_thr
        self.settle_mode = settle_mode
        # ---- 维度自检（与权重形状对应）
        self.P = 3 + 3 + 3 + 2 + 29 + 29 + self.nA + 3 + 3 + 3 + 1 + 1
        self.F = 3 + 3 + 29 + 29 + self.nA + 2
        assert self.enc.in_dim == ENC_HIST * self.F, (self.enc.in_dim, self.F)
        assert self.actor.in_dim == POLICY_HIST * self.P + self.enc.out_dim + 2 + 3, (self.actor.in_dim, self.P)
        assert self.vel_head.out_dim == 3
        assert self.actor.out_dim == self.nA
        self.reset()

    # ------------------------------------------------------------------ 状态
    def reset(self, phase0: float = 0.0):
        self.phase = phase0
        self.standing = True
        self.zero_time = 0.0
        self.cmd = np.zeros(3)        # c_t（送进网络的指令）
        self.prev_cmd = np.zeros(3)   # c_{t-1}
        self.seg_target = np.zeros(3)  # 当前段的目标（判断"切换"用）
        self.t_since = 1e3
        self.last_a = np.zeros(self.nA)
        self.hist_pol = None
        self.hist_enc = None
        self.contact_est = np.zeros(2)
        self.last_obs = None
        self.vel_est = np.zeros(3)
        self.switched = False         # 本拍是否发生了一次"切换"（给响应测量用）
        self._force_stop = False
        self.was_standing = True
        self.started = False          # 本拍是否从静止起步（相位被置为 start_phase）
        self.psi_ref = 0.0
        self.ref_reset = True         # 复位后第一拍参考航向跟随实际偏航
        self.head_err = 0.0

    def deadzone(self, c) -> bool:
        return bool(np.linalg.norm(c[:2]) < self.st_lin and abs(c[2]) < self.st_ang)

    def period(self) -> float:
        return self.T_max - (self.T_max - self.T_min) * min(abs(self.cmd[0]), 1.0)

    # ------------------------------------------------------------------ 指令（对应 TransitionCommand 的切换 / 段内演化）
    def update_command(self, target):
        """对应 TransitionCommand._update_command 的 1)-3)：先 t_since += dt，切换时 t_since = 0。"""
        self.t_since += self.dt
        self.switched = False
        tgt = np.clip(np.asarray(target, dtype=np.float64), self.lim[:, 0], self.lim[:, 1])
        if self.deadzone(tgt):
            tgt = np.zeros(3)
        if self._force_stop:  # X 键 / 急停：不论模式，阶跃到 0（一次切换）
            self._force_stop = False
            self.switched = True
            self.prev_cmd = self.cmd.copy()
            self.cmd = np.zeros(3)
            self.seg_target = np.zeros(3)
            self.t_since = 0.0
            return
        d = tgt - self.seg_target
        mag = np.linalg.norm(d[:2]) + 0.5 * abs(d[2])
        if mag >= self.switch_thr:
            self.switched = True  # 一次"切换"：c_{t-1} <- 当前 c_t
            self.prev_cmd = self.cmd.copy()
            self.seg_target = tgt.copy()
            self.t_since = 0.0
            if self.cmd_mode == "step":
                self.cmd = tgt.copy()
        elif mag > 0:  # 段内小幅变化（摇杆微调）：不算切换，c_{t-1} 不变
            self.seg_target = tgt.copy()
            if self.cmd_mode == "step":
                self.cmd = tgt.copy()
        if self.cmd_mode == "smooth":  # 训练 SMOOTH 段：从旧指令按 0.5-1.5 m/s² / 1-3 rad/s² 斜坡到目标
            step = self.acc * self.dt
            self.cmd = self.cmd + np.clip(self.seg_target - self.cmd, -step, step)
            if self.deadzone(self.cmd) and self.deadzone(self.seg_target):
                self.cmd = np.zeros(3)

    def force_stop(self):
        """下一拍把指令阶跃到 0（一次切换：c_{t-1} <- 当前 c_t），不论 smooth / step 模式。"""
        self._force_stop = True

    def update_standing(self, gyro_z: float):
        """6) standing 标志；从静止起步时把相位置到 start_phase（或 +0.5，训练各 50%）。"""
        dz = self.deadzone(self.cmd)
        self.zero_time = self.zero_time + self.dt if dz else 0.0
        settled = False
        if self.settle_mode == "estimate":
            settled = bool(np.all(self.contact_est > 0.5) and abs(gyro_z) < self.settle_ang)
        self.standing = dz and (self.standing or settled or self.zero_time > self.settle_timeout)
        self.started = self.was_standing and not self.standing
        if self.started:
            other = self.start_phase_mode == "random" and self.rng.random() >= 0.5
            self.phase = (self.start_phase + 0.5) % 1.0 if other else self.start_phase
        self.was_standing = self.standing

    def update_heading(self, yaw: float):
        """_update_drift 的部署版：窗口内（或复位后第一拍）参考航向跟随实际偏航，窗口外按指令 wz 积分。"""
        # Isaac 的 t_since 是 float32 逐拍累加：75 拍后 = 1.4999992 < 1.5，窗口实际 76 拍（含切换拍）。
        # float64 下 75 拍正好 = 1.5，用 window + dt/2 作界，与训练逐拍一致。
        track = self.t_since < self.window + 0.5 * self.dt or self.ref_reset
        self.psi_ref = yaw if track else self.psi_ref + self.cmd[2] * self.dt
        self.ref_reset = False
        e = yaw - self.psi_ref
        self.head_err = math.atan2(math.sin(e), math.cos(e))
        return float(np.clip(self.head_err, -self.head_clip, self.head_clip))

    def advance_clock(self):
        """GaitVelocityCommand.compute：_update_command 之后推进相位（静止时冻结）。"""
        if not self.standing:
            self.phase = (self.phase + self.dt / self.period()) % 1.0

    # ------------------------------------------------------------------ 观测
    def build_obs(self, q_sdk, dq_sdk, gyro, proj_g, head_obs: float):
        q_rel = (q_sdk - self.default)[self.i2s]
        dq = (dq_sdk * 0.05)[self.i2s]
        ang = 2 * math.pi * self.phase
        ph = np.array([math.sin(ang), math.cos(ang)])
        g = np.asarray(gyro, dtype=np.float64) * 0.2
        pg = np.asarray(proj_g, dtype=np.float64)
        pol_terms = [g, pg, self.cmd.copy(), ph, q_rel, dq, self.last_a.copy(), self.prev_cmd.copy(),
                     self.cmd - self.prev_cmd, np.zeros(3), np.zeros(1), np.array([head_obs])]
        enc_frame = np.concatenate([g, pg, q_rel, dq, self.last_a, ph])
        if self.hist_pol is None:
            self.hist_pol = [np.tile(x, (POLICY_HIST, 1)) for x in pol_terms]
            self.hist_enc = np.tile(enc_frame, (ENC_HIST, 1))
        else:
            self.hist_pol = [np.vstack([h[1:], x]) for h, x in zip(self.hist_pol, pol_terms)]
            self.hist_enc = np.vstack([self.hist_enc[1:], enc_frame])
        pol = np.concatenate([h.reshape(-1) for h in self.hist_pol]).astype(np.float32)
        enc = self.hist_enc.reshape(-1).astype(np.float32)
        return pol, enc

    def infer(self, pol, enc):
        z = self.enc(enc)
        c = 1.0 / (1.0 + np.exp(-self.contact(z)))
        v = self.vel_head(z)
        a = self.actor(np.concatenate([pol, z, c, v]).astype(np.float32))
        return a.astype(np.float64), c.astype(np.float64), v.astype(np.float64)

    # ------------------------------------------------------------------ 一拍
    def step(self, st, cmd_target):
        """st: 带 q / dq（SDK 序 29）、gyro、proj_g 的状态；cmd_target: 期望 (vx, vy, wz)。"""
        self.update_command(cmd_target)
        self.update_standing(float(st.gyro[2]))
        self.head_obs = self.update_heading(st.yaw)
        self.advance_clock()
        return self.act(st)

    def act(self, st, head_obs=None):
        """组观测 -> 推理 -> 目标（指令、时钟、航向参考已在本拍更新）。"""
        h = self.head_obs if head_obs is None else head_obs
        pol, enc = self.build_obs(st.q, st.dq, st.gyro, st.proj_g, h)
        t0 = time.perf_counter()
        a, c, v = self.infer(pol, enc)
        infer_ms = (time.perf_counter() - t0) * 1e3
        if not np.all(np.isfinite(a)):
            raise FloatingPointError("policy output NaN/Inf")
        a = np.clip(a, -self.clip, self.clip)
        self.contact_est = c
        self.vel_est = v
        self.last_a = a
        self.last_obs = (pol, enc)
        target = self.default.copy()
        target[self.act_idx] += self.scale * a
        if not self.standing:
            sw = self.swing_amp * min(abs(self.cmd[0]) / self.swing_full, 1.0) * self.swing_scale * math.cos(2 * math.pi * self.phase)
            target[self.iLS] += sw
            target[self.iRS] -= sw
        a15 = np.zeros(15)
        a15[: self.nA] = a
        return target, self.cmd.copy(), a15, infer_ms
