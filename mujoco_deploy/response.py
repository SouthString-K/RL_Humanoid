"""状态切换与响应时间记录（真机 / 仿真共用），定义与训练标签、服务器 Isaac 评测（eval_super_loco.py v3）一致。

切换     一次指令切换 c_{t-1} -> c_t（策略 update_command 判定，同训练 TransitionCommand._switch）。记录：
         t_switch（相对策略启动的时刻 s）、c_prev、c_new、切换时的步态相位（静止为 None）。
速度     机身速度在偏航坐标系的 [vx, vy] + IMU 偏航角速度 wz，取最近 10 拍（0.2 s）均值（= 训练的 v_smooth）。
         真机没有真值速度，[vx, vy] 用腿部里程计估计（LegOdometry；MuJoCo 中与真值误差约 0.01 m/s）。
响应时间 切换后速度进入 eps 带并连续保持 0.2 s 的"进入时刻"，须在 1.5 s 内进入，否则记为未响应（success = False）
         eps 带：|v_xy - c_xy| <= 0.15 + 0.1|c_xy|  且  |wz - c_wz| <= 0.3 + 0.15|c_wz|（v3 去掉了 v2 的 +0.15|c_xy|，高速转不足不再算成功）
停止     目标为 0 时另记 braking_time（|v_xy| < 0.1 m/s 的时刻）与 braking_dist（切换到该时刻的位移）。
每次切换观察 3 s（或到下一次切换为止）。
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np

EPS_LIN, EPS_LIN_REL, EPS_YAW, EPS_YAW_REL, EPS_YAW_LIN = 0.15, 0.1, 0.3, 0.15, 0.0  # = v3 训练 TransitionCommandCfg
T_W, HOLD, SMOOTH_STEPS = 1.5, 0.2, 10


def in_band(v, c) -> bool:
    cn = math.hypot(c[0], c[1])
    e_lin = math.hypot(v[0] - c[0], v[1] - c[1]) <= EPS_LIN + EPS_LIN_REL * cn
    e_yaw = abs(v[2] - c[2]) <= EPS_YAW + EPS_YAW_REL * abs(c[2]) + EPS_YAW_LIN * cn
    return e_lin and e_yaw


def quat_to_rot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


# ---------------------------------------------------------------- 腿部里程计
class LegOdometry:
    """支撑脚不动 => 机身速度 v_b = -(ω × p_foot + J(q) q̇)，按两只脚的接触概率加权。

    运动学模型 models/g1_kinematic.xml（固定骨盆、无网格，只用于正运动学，由 tools/make_kinematic_model.py 生成），
    接触概率用策略自带的接触估计头（训练时以仿真真值监督）。输出偏航系 [vx, vy]、积分位置 [x, y]（偏航系起点为原点）。
    """

    def __init__(self, joint_names_sdk, xml=None, contact_min=0.15):
        import mujoco

        self.mj = mujoco
        xml = xml or Path(__file__).resolve().parent / "models" / "g1_kinematic.xml"
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in joint_names_sdk])
        self.vadr = np.array([self.m.jnt_dofadr[self.m.joint(n).id] for n in joint_names_sdk])
        self.sites = [self.m.site(f"{s}_sole").id for s in ("left", "right")]
        self.jac = np.zeros((3, self.m.nv))
        self.contact_min = contact_min
        self.v_b = np.zeros(3)
        self.pos = np.zeros(2)

    def reset(self):
        self.v_b[:] = 0.0
        self.pos[:] = 0.0

    def update(self, q, dq, gyro, quat, contact, dt):
        m, d, mj = self.m, self.d, self.mj
        d.qpos[self.qadr] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        qd = np.zeros(m.nv)
        qd[self.vadr] = dq
        w = np.clip(np.asarray(contact, dtype=float), 0.0, 1.0) ** 2
        vs = []
        for sid in self.sites:
            mj.mj_jacSite(m, d, self.jac, None, sid)
            p = d.site_xpos[sid]
            vs.append(-(np.cross(gyro, p) + self.jac @ qd))
        if w.sum() >= self.contact_min:
            self.v_b = (w[0] * vs[0] + w[1] * vs[1]) / w.sum()
        R = quat_to_rot(quat)
        yaw = math.atan2(R[1, 0], R[0, 0])
        cy, sy = math.cos(yaw), math.sin(yaw)
        v_w = R @ self.v_b
        v_yaw = np.array([cy * v_w[0] + sy * v_w[1], -sy * v_w[0] + cy * v_w[1]])
        self.pos += v_w[:2] * dt
        return v_yaw


# ---------------------------------------------------------------- 一次切换的观察窗口
class _Window:
    def __init__(self, t0, c_prev, c_new, phase, standing, pos0, label="", post=3.0):
        self.t0, self.c_prev, self.c, self.phase, self.standing, self.label = t0, np.array(c_prev), np.array(c_new), phase, standing, label
        self.pos0 = np.array(pos0, dtype=float)
        self.post = post
        self.inband = 0.0
        self.t_resp = None
        self.brake_t = self.brake_d = None
        self.reach_t = self.lat_t = self.turn_t = None
        self.lat_peak = 0.0
        self.yaw_acc = 0.0
        self.tilt_max = 0.0
        self.samples = []  # (s, v_inst(3)) for the steady-state part
        self.fell = False
        moving_prev = math.hypot(*self.c_prev[:2]) > 0.05  # 制动只统计线速度停下（原地转停下不算）
        self.is_stop = bool(np.allclose(self.c, 0)) and moving_prev
        # 与 Isaac 一致：达速只统计纯前后目标（列 前进/后退），侧移只统计纯横移目标（列 左移）
        self.is_fb = abs(self.c[0]) > 0.05 and abs(self.c[1]) < 1e-6 and abs(self.c[2]) < 1e-6
        self.is_lat = abs(self.c[1]) > 0.05 and abs(self.c[0]) < 1e-6 and abs(self.c[2]) < 1e-6
        self.is_turn = abs(self.c[2]) >= 0.5
        self.dur = 0.0

    def update(self, s, dt, v_s, v_i, pos, tilt):
        self.dur = s
        if self.t_resp is None and s - self.inband <= T_W:
            self.inband = self.inband + dt if in_band(v_s, self.c) else 0.0
            if self.inband >= HOLD - 1e-6 and s - self.inband <= T_W:
                self.t_resp = s - self.inband + dt
        sp = math.hypot(v_s[0], v_s[1])
        if self.is_stop and self.brake_t is None and sp < 0.1:
            self.brake_t = s
            self.brake_d = float(np.linalg.norm(np.asarray(pos) - self.pos0))
        self.yaw_acc += v_i[2] * dt
        if self.is_turn and self.turn_t is None and abs(self.yaw_acc) >= math.pi / 2:
            self.turn_t = s
        if s <= T_W:
            self.tilt_max = max(self.tilt_max, tilt)
            if self.is_lat:
                sg = math.copysign(1.0, self.c[1])
                if self.lat_t is None and v_s[1] * sg >= 0.9 * abs(self.c[1]):
                    self.lat_t = s
                self.lat_peak = max(self.lat_peak, v_s[1] * sg)
        if self.is_fb and self.reach_t is None and v_s[0] * math.copysign(1.0, self.c[0]) >= 0.9 * abs(self.c[0]):
            self.reach_t = s
        self.samples.append((s, *v_i))

    def result(self) -> dict:
        r = {
            "label": self.label, "t_switch": round(self.t0, 3), "c_prev": self.c_prev.round(3).tolist(), "c_new": self.c.round(3).tolist(),
            "phase_at_switch": None if self.standing else round(self.phase, 3),
            "response_time": self.t_resp, "success": bool(self.t_resp is not None and not self.fell), "fell": self.fell,
        }  # fmt: skip
        if self.is_stop:
            r["braking_time"], r["braking_dist"] = self.brake_t, self.brake_d
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}


# ---------------------------------------------------------------- 测量器
class ResponseMeter:
    """接在控制循环上：每拍 update(...)；策略判定的每次指令切换自动开一个窗口。

    sim 时同时用 MuJoCo 真值速度算一份（key 后缀 _true），用来检验腿部里程计。
    """

    def __init__(self, pol, post=3.0, use_odometry=True, with_truth=False):
        self.pol, self.post, self.dt = pol, post, pol.dt
        self.odo = LegOdometry(pol.JN) if use_odometry else None
        self.with_truth = with_truth
        self.buf = deque(maxlen=SMOOTH_STEPS)
        self.buf_true = deque(maxlen=SMOOTH_STEPS)
        self.win: _Window | None = None
        self.win_true: _Window | None = None
        self.results: list[dict] = []
        self.label = ""
        self.t = 0.0
        self.v_est = np.zeros(3)
        self.v_smooth = np.zeros(3)

    def set_label(self, label: str):
        self.label = label

    def _close(self, fell=False):
        if self.win is None:
            return None
        self.win.fell |= fell
        r = self.win.result()
        if self.win_true is not None:
            self.win_true.fell |= fell
            rt = self.win_true.result()
            for k, v in rt.items():
                if k not in r or k in ("label", "t_switch", "c_prev", "c_new", "phase_at_switch", "window_s", "fell"):
                    continue
                r[k + "_true"] = v
        self.results.append(r)
        self.win = self.win_true = None
        return r

    def update(self, st, switched: bool, fell=False):
        """在 pol.step 之后调用（st 是本拍输入状态）。返回本拍关闭的窗口结果（或 None）。"""
        p, dt = self.pol, self.dt
        self.t += dt
        v_xy = self.odo.update(st.q, st.dq, st.gyro, st.quat, p.contact_est, dt) if self.odo else np.full(2, np.nan)
        v_inst = np.array([v_xy[0], v_xy[1], st.gyro[2]])
        self.v_est = v_inst
        self.buf.append(v_inst)
        self.v_smooth = np.mean(self.buf, axis=0)
        pos = self.odo.pos.copy() if self.odo else np.zeros(2)
        g = np.asarray(st.proj_g)
        tilt = math.acos(max(-1.0, min(1.0, -g[2])))
        closed = None
        if self.with_truth:
            vt = np.array(st.truth[:3])
            # truth: [vx_b, vy_b, wz] in yaw frame already (SimG1.read) ; position = world xy
            self.buf_true.append(vt)
            vt_s = np.mean(self.buf_true, axis=0)
        if fell:
            return self._close(fell=True)
        if switched:
            closed = self._close()
            self.win = _Window(self.t, p.prev_cmd, p.seg_target, p.phase, p.standing, pos, self.label, self.post)
            if self.with_truth:
                self.win_true = _Window(self.t, p.prev_cmd, p.seg_target, p.phase, p.standing, st.truth[3:5], self.label, self.post)
        if self.win is not None:
            s = self.t - self.win.t0 + dt
            self.win.update(s, dt, self.v_smooth, v_inst, pos, tilt)
            if self.win_true is not None:
                self.win_true.update(s, dt, vt_s, vt, st.truth[3:5], tilt)
            if s >= self.post - 1e-9:
                closed = self._close()
        return closed


def fmt_result(r: dict) -> str:
    def v(k):
        x = r.get(k)
        s = "未响应" if x is None else f"{x:.2f}"
        if k + "_true" in r:
            xt = r[k + "_true"]
            s += f"(真值 {'—' if xt is None else f'{xt:.2f}'})"
        return s

    head = f"[切换 t={r['t_switch']:.2f}s] {tuple(r['c_prev'])} → {tuple(r['c_new'])}"
    out = f"{head}  响应时间 {v('response_time')} s"
    if "braking_time" in r:
        out += f"  制动 {v('braking_time')} s / {v('braking_dist')} m"
    return out + ("" if r["success"] else "  ⚠未在 1.5 s 内响应" if not r["fell"] else "  ⚠跌倒")


def summary_text(results) -> str:
    """结束时打印的切换 / 响应时间表。"""
    if not results:
        return "（本次没有指令切换）"
    lines = ["  #   切换时刻 s   c_prev -> c_new                              响应时间 s   制动 s / m"]
    for i, r in enumerate(results, 1):
        rt = "未响应" if r["response_time"] is None else f"{r['response_time']:.2f}"
        br = ""
        if "braking_time" in r:
            br = "—" if r["braking_time"] is None else f"{r['braking_time']:.2f} / {r['braking_dist']:.2f}"
        cc = f"{tuple(r['c_prev'])} -> {tuple(r['c_new'])}"
        lines.append(f"  {i:<3d} {r['t_switch']:9.2f}   {cc:44s} {rt:>9s}   {br}")
    ok = [r["response_time"] for r in results if r["response_time"] is not None]
    lines.append(f"  共 {len(results)} 次切换，{len(ok)} 次在 1.5 s 内响应，平均响应时间 {np.mean(ok):.3f} s" if ok else f"  共 {len(results)} 次切换，均未响应")
    return "\n".join(lines)


def save_results(results, path: Path):
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    return path


