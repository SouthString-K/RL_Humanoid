"""G1 locomotion 部署公共模块（真机 / MuJoCo 共用同一套控制循环），从 g1_deploy/g1_core.py 复制而来，
只去掉了旧的 Policy 类；super_loco v3 的策略在 sl_policy.py。

- RealG1        : unitree_sdk2py 低层 DDS 接口（rt/lowcmd / rt/lowstate），含释放运控、CRC
- SimG1         : 原生 MuJoCo 后端（与 sim2sim_v20.py 相同的模型构建），用于上真机前的桌面演练
- Controller    : 启动流程（零力矩 → 缓慢回默认姿态 → 保持 → 策略）、50 Hz 主循环、安全保护、日志
- KeyReader     : 终端单键读取（不需要回车）
- YawTurner     : 基于 IMU 偏航角的闭环 90° 转身

策略需提供：JN / default / kp / kd / effort / armature / dt / phase / reset() / step(st, cmd)。
"""
from __future__ import annotations

import collections
import csv
import json
import math
import os
import queue
import select
import struct
import sys
import termios
import threading
import time
import tty
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

G = 9.81


# ============================================================================ 小工具
def quat_to_rot(q_wxyz) -> np.ndarray:
    w, x, y, z = q_wxyz
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def yaw_of(q_wxyz) -> float:
    w, x, y, z = q_wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class State:
    t: float
    q: np.ndarray          # 29，按 joint_names_29（= G1 SDK 电机序 0..28）
    dq: np.ndarray         # 29
    quat: np.ndarray       # wxyz，骨盆 IMU
    gyro: np.ndarray       # 骨盆机体系角速度
    acc: np.ndarray        # 骨盆机体系比力（静止水平时 z≈+9.81）
    tau: np.ndarray        # 29 估计力矩
    remote: bytes = b""    # 遥控器原始 40 字节（真机）
    truth: np.ndarray = field(default_factory=lambda: np.full(6, np.nan))  # 仿真真值 [vx_b, vy_b, wz, x, y, yaw]

    @property
    def proj_g(self) -> np.ndarray:
        return quat_to_rot(self.quat).T @ np.array([0.0, 0.0, -1.0])

    @property
    def yaw(self) -> float:
        return yaw_of(self.quat)


# ============================================================================ 遥控器（真机 lowstate.wireless_remote）
REMOTE_BTN = ["R1", "L1", "start", "select", "R2", "L2", "F1", "F2", "A", "B", "X", "Y", "up", "right", "down", "left"]


def parse_remote(raw: bytes) -> dict:
    if not raw or len(raw) < 24:
        return {}
    keys = struct.unpack("<H", bytes(raw[2:4]))[0]
    d = {n: bool((keys >> i) & 1) for i, n in enumerate(REMOTE_BTN)}
    d["lx"], d["rx"], d["ry"] = struct.unpack("<3f", bytes(raw[4:16]))
    d["ly"] = struct.unpack("<f", bytes(raw[20:24]))[0]
    return d


# ============================================================================ 真机后端
SRC_MAGIC = 0x534C3033  # "SL03"：super_loco_v3 部署程序发出的 rt/lowcmd 标签（reserve[0]）


def source_line(src: dict, robot) -> str:
    """rt/lowcmd 来源的一行结论。"""
    me = f"本程序(pid {getattr(robot, 'pid', '-')}, 令牌 {getattr(robot, 'token', 0):08x}) {src['own']:.0f} 条/秒"
    if src["foreign"] <= 0:
        return f"rt/lowcmd 来源：仅本程序 ✓  {me}；外来 0"
    parts = []
    if src["other_deploy"] > 0:
        parts.append(f"另一个 super_loco_v3 进程 pid {src['other_pids']} {src['other_deploy']:.0f} 条/秒")
    if src["unknown"] > 0:
        parts.append(f"无标签来源（机载运控 / deploy_g1.py / 其他 SDK）{src['unknown']:.0f} 条/秒")
    if src["unknown_like_mine"] > 0:
        parts.append(f"内容与本程序相同但没有标签 {src['unknown_like_mine']:.0f} 条/秒（可能是 SDK 丢了 reserve 字段，见 README）")
    return f"rt/lowcmd 来源：✗ 有外来指令  {me}；" + "；".join(parts)
class RealG1:
    is_sim = False

    def __init__(self, net_iface: str, domain_id: int = 0):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        ChannelFactoryInitialize(domain_id, net_iface)
        self._cmd = unitree_hg_msg_dds__LowCmd_()
        self._crc = CRC()
        self._lock = threading.Lock()
        self._low = None
        self._t_rx = 0.0
        self.mode_machine = 0
        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.pub.Init()
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_state, 10)
        # 指令来源标签：本程序发出的每条 rt/lowcmd 在 reserve[0..3] 写 [魔数 SL03, pid, 本次运行随机令牌, 序号]
        # （reserve 是 LowCmd_ 的保留字段，包含在 CRC 里，电机驱动不使用）。监听 rt/lowcmd，逐条按标签分类来源：
        #   own          = 魔数 + 本次令牌一致：确实是本进程发的
        #   other_deploy = 魔数一致、令牌不同：另一个 super_loco_v3 部署进程（可报出 pid）
        #   unknown      = 没有标签：机载运控 / deploy_g1.py / 其他 SDK 程序
        import secrets

        self.pid = os.getpid()
        self.token = secrets.randbits(32)
        self._seq = 0
        self._mine = collections.deque(maxlen=64)  # 本程序最近发出的指令签名（只用于诊断"标签没传过去"）
        self._src_t = {"own": collections.deque(maxlen=4000), "other_deploy": collections.deque(maxlen=4000),
                       "unknown": collections.deque(maxlen=4000), "unknown_like_mine": collections.deque(maxlen=4000)}
        self.other_pids: dict[int, float] = {}
        self.foreign_last = None
        self.sub_cmd = ChannelSubscriber("rt/lowcmd", LowCmd_)
        self.sub_cmd.Init(self._on_cmd, 10)

    def _on_state(self, msg):
        with self._lock:
            self._low = msg
            self._t_rx = time.monotonic()
            self.mode_machine = msg.mode_machine

    @staticmethod
    def _sig(q0, q3, kp3):
        return (round(float(np.float32(q0)), 4), round(float(np.float32(q3)), 4), round(float(np.float32(kp3)), 2))

    def _on_cmd(self, msg):
        m, r = msg.motor_cmd, msg.reserve
        now = time.monotonic()
        with self._lock:
            if int(r[0]) == SRC_MAGIC and int(r[2]) == self.token:
                self._src_t["own"].append(now)
                return
            if int(r[0]) == SRC_MAGIC:
                self._src_t["other_deploy"].append(now)
                self.other_pids[int(r[1])] = now
                src = f"另一个 super_loco_v3 部署进程 pid={int(r[1])}"
            else:
                like_mine = self._sig(m[0].q, m[3].q, m[3].kp) in self._mine
                self._src_t["unknown_like_mine" if like_mine else "unknown"].append(now)
                src = "无标签（机载运控 / deploy_g1.py / 其他 SDK 程序）"
            self.foreign_last = {"source": src, "leg_kp": [round(float(m[i].kp), 1) for i in (0, 3, 4)], "mode": int(m[0].mode)}

    def cmd_sources(self, window=1.0) -> dict:
        """最近 window 秒内 rt/lowcmd 上各来源的条数 / 秒。"""
        now = time.monotonic()
        with self._lock:
            out = {k: sum(1 for t in v if now - t <= window) / window for k, v in self._src_t.items()}
            out["other_pids"] = sorted(p for p, t in self.other_pids.items() if now - t <= window)
        out["foreign"] = out["other_deploy"] + out["unknown"] + out["unknown_like_mine"]
        return out

    def foreign_rate(self, window=1.0) -> float:
        """最近 window 秒内收到的、不是本进程发的 rt/lowcmd 条数 / 秒。"""
        return self.cmd_sources(window)["foreign"]

    def wait_state(self, timeout=5.0):
        t0 = time.monotonic()
        while self._low is None:
            if time.monotonic() - t0 > timeout:
                raise TimeoutError("收不到 rt/lowstate：检查网线 / 网卡名 / 机器人是否开机")
            time.sleep(0.02)

    def state_age(self) -> float:
        return time.monotonic() - self._t_rx

    def release_sport_mode(self):
        """关闭高层运控（否则低层指令会和内置控制器打架）。调用后机器人会软掉——必须先吊好！"""
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

        msc = MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()
        _, res = msc.CheckMode()
        n = 0
        while res and res.get("name"):
            print(f"[real] 正在释放运控模式: {res.get('name')}")
            msc.ReleaseMode()
            time.sleep(1.0)
            _, res = msc.CheckMode()
            n += 1
            if n > 10:
                raise RuntimeError("释放运控模式失败，请用遥控器 L2+R2 进入调试模式后重试")
        print("[real] 运控已释放（低层控制模式）")

    def read(self) -> State:
        with self._lock:
            m = self._low
        q = np.array([m.motor_state[i].q for i in range(29)])
        dq = np.array([m.motor_state[i].dq for i in range(29)])
        tau = np.array([m.motor_state[i].tau_est for i in range(29)])
        imu = m.imu_state
        return State(t=time.monotonic(), q=q, dq=dq, quat=np.array(imu.quaternion, dtype=np.float64),
                     gyro=np.array(imu.gyroscope, dtype=np.float64), acc=np.array(imu.accelerometer, dtype=np.float64),
                     tau=tau, remote=bytes(m.wireless_remote))

    def send(self, q, kp, kd, dq=None, tau=None):
        c = self._cmd
        c.mode_pr = 0  # PR 模式（pitch/roll 踝关节串联控制）
        c.mode_machine = self.mode_machine
        for i in range(29):
            mc = c.motor_cmd[i]
            mc.mode = 1
            mc.q = float(q[i])
            mc.dq = 0.0 if dq is None else float(dq[i])
            mc.kp = float(kp[i])
            mc.kd = float(kd[i])
            mc.tau = 0.0 if tau is None else float(tau[i])
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        c.reserve = [SRC_MAGIC, self.pid & 0xFFFFFFFF, self.token, self._seq]
        c.crc = self._crc.Crc(c)
        with self._lock:
            self._mine.append(self._sig(q[0], q[3], kp[3]))
        self.pub.Write(c)

    def step_physics(self):  # 真机由电机驱动器跑 PD，这里不需要
        pass


# ============================================================================ MuJoCo 后端（桌面演练）
class SimG1:
    is_sim = True
    mode_machine = 0

    def __init__(self, pol, desc_dir: str, sim_dt=0.001, viewer=False, obstacles=None, render_size=None):
        """obstacles: [(x, y, r), ...] 静态圆柱（世界系，起点 = 原点、朝 +x），仅可视化 + 间隙计算，不参与碰撞。"""
        import xml.etree.ElementTree as ET

        import mujoco

        self.mj = mujoco
        self.pol = pol
        urdf = ET.parse(f"{desc_dir}/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf").getroot()
        for j in urdf.findall("joint"):
            if any(k in j.get("name") for k in ("thumb", "index", "middle", "ring", "little")):
                j.set("type", "fixed")
                for t in ("mimic", "limit", "axis", "dynamics"):
                    for e in j.findall(t):
                        j.remove(e)
        mjx = urdf.find("mujoco") if urdf.find("mujoco") is not None else ET.SubElement(urdf, "mujoco")
        comp = mjx.find("compiler") if mjx.find("compiler") is not None else ET.SubElement(mjx, "compiler")
        comp.attrib.pop("meshdir", None)
        comp.attrib.update(discardvisual="false", fusestatic="true", balanceinertia="true")
        tmp = f"{desc_dir}/_g1deploy_{os.getpid()}.urdf"
        ET.ElementTree(urdf).write(tmp)
        try:
            spec = mujoco.MjSpec.from_file(tmp)
        finally:
            os.remove(tmp)
        spec.option.timestep = sim_dt
        pelvis = spec.body("pelvis")
        pelvis.add_freejoint()
        pelvis.add_site(name="imu", pos=[0, 0, 0])
        for g in spec.geoms:
            g.contype = g.conaffinity = 0
            g.rgba = [0.75, 0.75, 0.78, 1]
        for side in ("left", "right"):
            for x in (-0.054, 0.132):
                for y in (-0.025, 0.025):
                    s = spec.body(f"{side}_ankle_roll_link").add_geom()
                    s.type, s.size, s.pos = mujoco.mjtGeom.mjGEOM_SPHERE, [0.01, 0, 0], [x, y, -0.025]
                    s.contype = s.conaffinity = 1
                    s.friction = [0.8, 0.005, 0.0001]
        tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                               rgb1=[0.82, 0.84, 0.88], rgb2=[0.68, 0.71, 0.76], width=512, height=512)
        mat = spec.add_material(name="grid", texrepeat=[60, 60], reflectance=0.1)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        floor = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[60, 60, 0.1], material="grid")
        floor.contype = floor.conaffinity = 1
        self.obstacles = [tuple(map(float, o)) for o in (obstacles or [])]
        for i, (ox, oy, orad) in enumerate(self.obstacles):
            cg = spec.worldbody.add_geom(name=f"cyl{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[orad, 0.85, 0], pos=[ox, oy, 0.85])
            cg.contype = cg.conaffinity = 0
            cg.rgba = [0.85, 0.45, 0.15, 1.0]
        self.person = spec.worldbody.add_body(name="person", mocap=True, pos=[0, 0, -5])  # 模拟"人"的圆柱（无碰撞，仅可视化）
        pg = self.person.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.25, 0.85, 0], pos=[0, 0, 0.85])
        pg.contype = pg.conaffinity = 0
        pg.rgba = [0.9, 0.35, 0.3, 0.8]
        spec.worldbody.add_light(pos=[0, 0, 6], dir=[0.3, 0.2, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True)
        spec.add_texture(type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[0.55, 0.65, 0.8], rgb2=[0.95, 0.95, 1.0], width=256, height=256)
        if render_size:
            spec.visual.global_.offwidth, spec.visual.global_.offheight = render_size
        spec.add_sensor(type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu", name="acc")
        m = spec.compile()
        m.dof_damping[:] = 0.0
        m.dof_frictionloss[:] = 0.0
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in pol.JN])
        self.vadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in pol.JN])
        m.dof_armature[self.vadr] = pol.armature
        self.m, self.d = m, mujoco.MjData(m)
        self.dec = int(round(pol.dt / sim_dt))
        self.pid = m.body("pelvis").id
        self.target = pol.default.copy()
        self.kp, self.kd = pol.kp.copy(), pol.kd.copy()
        self.d.qpos[2] = 0.80
        self.d.qpos[3:7] = [1, 0, 0, 0]
        self.d.qpos[self.qadr] = pol.default
        mujoco.mj_forward(m, self.d)
        self.viewer = None
        if viewer:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(m, self.d)

    def wait_state(self, timeout=5.0):
        pass

    def state_age(self):
        return 0.0

    def release_sport_mode(self):
        pass

    def foreign_rate(self, window=1.0):
        return 0.0

    def cmd_sources(self, window=1.0):
        return {"own": 50.0, "other_deploy": 0.0, "unknown": 0.0, "unknown_like_mine": 0.0, "other_pids": [], "foreign": 0.0}

    def read(self) -> State:
        d = self.d
        R = d.xmat[self.pid].reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        v = d.qvel[0:2]
        vb = [math.cos(yaw) * v[0] + math.sin(yaw) * v[1], -math.sin(yaw) * v[0] + math.cos(yaw) * v[1]]
        return State(t=d.time, q=d.qpos[self.qadr].copy(), dq=d.qvel[self.vadr].copy(), quat=d.qpos[3:7].copy(),
                     gyro=d.qvel[3:6].copy(), acc=d.sensor("acc").data.copy(), tau=d.qfrc_applied[self.vadr].copy(),
                     truth=np.array([vb[0], vb[1], d.qvel[5], d.qpos[0], d.qpos[1], yaw]))

    def send(self, q, kp, kd, dq=None, tau=None):
        self.target, self.kp, self.kd = np.asarray(q, float).copy(), np.asarray(kp, float), np.asarray(kd, float)

    def step_physics(self):
        d, mj = self.d, self.mj
        for _ in range(self.dec):  # 1 kHz 显式 PD + 力矩限幅（与 sim2sim 一致）
            tau = np.clip(self.kp * (self.target - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr], -self.pol.effort, self.pol.effort)
            d.qfrc_applied[:] = 0
            d.qfrc_applied[self.vadr] = tau
            mj.mj_step(self.m, d)
        if self.viewer is not None:
            self.viewer.cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.7]
            self.viewer.sync()

    def place_person(self, dist_ahead: float, lateral: float = 0.0):
        """在机器人当前朝向前方 dist_ahead m、左侧 lateral m 处放一个圆柱（仅可视化）。"""
        st = self.read()
        x, y, yaw = st.truth[3], st.truth[4], st.truth[5]
        self.d.mocap_pos[0] = [x + math.cos(yaw) * dist_ahead - math.sin(yaw) * lateral,
                               y + math.sin(yaw) * dist_ahead + math.cos(yaw) * lateral, 0.0]

    def hide_person(self):
        self.d.mocap_pos[0] = [0, 0, -5]


# ============================================================================ 键盘
class KeyReader:
    """终端 cbreak 模式下逐键读取（后台线程），Ctrl+C 仍然有效。非 TTY（比如重定向）时自动禁用。"""

    def __init__(self, enabled=True):
        self.q: queue.Queue[str] = queue.Queue()
        self.key_time: dict[str, float] = {}  # 每个键最近一次按下的 perf_counter 时间（测响应延迟用）
        self.ok = enabled and sys.stdin.isatty()
        self._old = None
        self._stop = False
        if self.ok:
            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if r:
                ch = os.read(self._fd, 32).decode(errors="ignore")
                if ch.startswith("\x1b") and len(ch) > 1:  # 方向键等转义序列，忽略
                    continue
                now = time.perf_counter()
                for c in ch:
                    self.key_time[c] = now
                    self.q.put(c)

    def push(self, c: str):  # 脚本化按键（测试 / 回放用）
        self.key_time[c] = time.perf_counter()
        self.q.put(c)

    def get_all(self) -> list[str]:
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out

    def close(self):
        self._stop = True
        if self._old is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)
            self._old = None


# ============================================================================ 闭环 90° 转身
class YawTurner:
    def __init__(self, wz_max=0.8, wz_min=0.3, k=2.0, tol_deg=3.0, timeout=8.0):
        self.wz_max, self.wz_min, self.k, self.tol, self.timeout = wz_max, wz_min, k, math.radians(tol_deg), timeout
        self.active = False

    def start(self, yaw_now: float, delta_rad: float, t: float):
        self.active = True
        self.yaw0 = yaw_now
        self.goal = wrap(yaw_now + delta_rad)
        self.delta = delta_rad
        self.t0 = t
        self.settle_n = 0

    def update(self, yaw_now: float, t: float):
        """返回 (wz 指令, 是否完成, 结果 dict 或 None)"""
        err = wrap(self.goal - yaw_now)
        if abs(err) < self.tol:
            self.settle_n += 1
        else:
            self.settle_n = 0
        timeout = t - self.t0 > self.timeout
        if self.settle_n >= 3 or timeout:
            self.active = False
            res = {"delta_deg": math.degrees(self.delta), "turned_deg": math.degrees(wrap(yaw_now - self.yaw0)),
                   "err_deg": math.degrees(err), "time_s": t - self.t0, "timeout": timeout}
            return 0.0, True, res
        wz = float(np.clip(self.k * err, -self.wz_max, self.wz_max))
        if abs(wz) < self.wz_min:
            wz = math.copysign(self.wz_min, err)
        return wz, False, None


# ============================================================================ 日志
class HeadingHold:
    """部署外环（可选，真机 / 仿真同一份代码）：保持"路线航向"。

    参考航向 psi_route 按操作者给出的 wz 积分（R/L 转身时直接 ±90°），停下 / 转弯后也不丢；
    只在"走直线、不要求转向"时介入：wz = clip(k * wrap(psi_route - yaw), ±max)。
    v3 策略自身只在每次切换 1.5 s 之后才纠偏（窗口内参考航向跟随实际偏航），多段切换会累积几度到十几度的航向误差；
    这个外环负责跨段的累积误差，相当于导航层的航向闭环。
    """

    def __init__(self, k=1.0, wz_max=0.5):
        self.k, self.wz_max = k, wz_max
        self.psi = None

    def reset(self):
        self.psi = None

    def add_turn(self, delta):
        if self.psi is not None:
            self.psi = wrap(self.psi + delta)

    def __call__(self, cmd, yaw, dt, turning=False):
        out = np.array(cmd, dtype=np.float64)
        if self.psi is None:
            self.psi = yaw
        if turning or abs(out[2]) > 1e-6:  # 操作者在转向：参考航向跟着指令走
            if not turning:
                self.psi = wrap(self.psi + out[2] * dt)
            return out
        if np.linalg.norm(out[:2]) > 0.05:
            out[2] = float(np.clip(self.k * wrap(self.psi - yaw), -self.wz_max, self.wz_max))
        return out


class Logger:
    def __init__(self, path: Path | None):
        self.path = path
        self.rows: list[np.ndarray] = []
        self.events: list[dict] = []
        q = [f"q{i}" for i in range(29)]
        self.cols = (["t", "cmd_in_vx", "cmd_in_vy", "cmd_in_wz", "cmd_vx", "cmd_vy", "cmd_wz", "phase",
                      "qw", "qx", "qy", "qz", "gx", "gy", "gz", "ax", "ay", "az", "pgx", "pgy", "pgz",
                      "infer_ms", "loop_ms", "state_age_ms",
                      "true_vx", "true_vy", "true_wz", "true_x", "true_y", "true_yaw"]
                     + q + [f"dq{i}" for i in range(29)] + [f"tgt{i}" for i in range(29)]
                     + [f"tau{i}" for i in range(29)] + [f"a{i}" for i in range(15)])

    def log(self, st: State, cmd_in, cmd, phase, target, a, infer_ms, loop_ms, age_ms):
        self.rows.append(np.concatenate([[st.t], cmd_in, cmd, [phase], st.quat, st.gyro, st.acc, st.proj_g,
                                         [infer_ms, loop_ms, age_ms], st.truth, st.q, st.dq, target, st.tau, a]))

    def event(self, name: str, t: float, **kw):
        e = {"name": name, "t": t, "row": len(self.rows), **kw}
        self.events.append(e)
        return e

    def array(self) -> np.ndarray:
        return np.array(self.rows) if self.rows else np.zeros((0, len(self.cols)))

    def col(self, name):
        return self.cols.index(name)

    def save(self):
        if self.path is None or not self.rows:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # 小文件先写：事件（按键 / 来源检查 / 转身 / 结束原因）不会因为大 csv 写到一半被打断而丢失
        self.path.with_suffix(".events.json").write_text(json.dumps(self.events, indent=1, ensure_ascii=False, default=float))
        arr = self.array()
        tmp = self.path.with_suffix(".csv.part")
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.cols)
            w.writerows(np.round(arr, 6).tolist())
        tmp.replace(self.path.with_suffix(".csv"))
        print(f"\n[log] 已保存 {self.path.with_suffix('.csv')}（{len(arr)} 行）")


# ============================================================================ 控制器
class SafetyStop(Exception):
    pass


class Controller:
    """统一的启动流程 + 50 Hz 循环。cmd_source(ctrl, st) 每拍返回 (vx, vy, wz)，返回 None 表示结束。"""

    def __init__(self, robot, pol, keys: KeyReader, logger: Logger, fast=False,
                 tilt_limit_deg=50.0, max_state_age=0.1, guard_rate=1.5, guard_yaw=3.0, guard_ticks=3, guard_sat_ticks=8):
        self.robot, self.pol, self.keys, self.logger = robot, pol, keys, logger
        # 失稳保护（v3 在 MuJoCo 全部场景 step/smooth 实测）：roll/pitch 角速度 ≤ 1.01 rad/s、偏航 ≤ 2.38 rad/s、
        # 动作打满 ±5 只在 1.5 m/s 阶跃急停出现、最长连续 3 拍；
        # 连续 guard_ticks 拍超过阈值即判定失稳 -> 阻尼（<= 0 关闭）
        self.guard_rate, self.guard_yaw, self.guard_ticks = guard_rate, guard_yaw, guard_ticks
        self._guard_n = 0
        self.guard_sat_ticks, self._sat_n = guard_sat_ticks, 0
        self.start_tilt = 4.0  # 启动策略前躯干 pitch/roll 上限（度）
        # 腿部 PD 跟随检查：实测力矩 vs kp(q*-q)-kd*dq 的相对偏差（S5b 真机 0.02-0.05；腿没执行本程序指令时 0.4-1.0）
        self.pd_limit = 0.25
        self._pd_j = [self.pol.JN.index(n) for n in ("left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint",
                                                     "right_hip_pitch_joint", "right_hip_roll_joint", "right_knee_joint", "waist_yaw_joint")]
        self._pd_hist = collections.deque(maxlen=50)
        self._last_sent = None
        self.fast = fast and robot.is_sim
        self.tilt_cos = math.cos(math.radians(tilt_limit_deg))
        self.max_age = max_state_age
        self.dt = pol.dt
        self.pending_keys: list[str] = []
        self.remote: dict = {}
        self._prev_remote: dict = {}
        self.t0 = time.monotonic()
        self.tick = 0
        self.st: State | None = None
        self.cmd = np.zeros(3)

    # ---------------------------------------------------------------- 节拍
    def _sleep_to(self, t_next):
        if self.fast:
            return
        while True:
            r = t_next - time.perf_counter()
            if r <= 0:
                return
            time.sleep(min(r, 0.002) if r < 0.004 else r - 0.002)

    def now(self) -> float:
        return self.tick * self.dt

    def poll_inputs(self):
        self.pending_keys = self.keys.get_all()
        st = self.robot.read()
        self.st = st
        if self._last_sent is not None and not self.robot.is_sim:
            q_t, kp, kd = self._last_sent
            j = self._pd_j
            pred = kp[j] * (q_t[j] - st.q[j]) - kd[j] * st.dq[j]
            self._pd_hist.append(float(np.abs(st.tau[j] - pred).mean() / (np.abs(pred).mean() + 5.0)))
        rm = parse_remote(st.remote)
        self._prev_remote, self.remote = self.remote, rm
        return st

    def remote_pressed(self, name) -> bool:
        return bool(self.remote.get(name)) and not self._prev_remote.get(name)

    def send(self, q, kp, kd):
        self.robot.send(q, kp, kd)
        self._last_sent = (np.asarray(q, float).copy(), np.asarray(kp, float), np.asarray(kd, float))

    def pd_mismatch(self) -> float | None:
        if len(self._pd_hist) < 25:
            return None
        return float(np.median(self._pd_hist))

    def key_pressed(self, *chars) -> bool:
        return any(c in self.pending_keys for c in chars)

    # ---------------------------------------------------------------- 启动流程（真机）
    def _wait(self, prompt: str, send_fn):
        print(prompt, flush=True)
        t_next = time.perf_counter()
        while True:
            self.poll_inputs()
            send_fn()
            if self.key_pressed("\n", "\r") or self.remote_pressed("start") or self.remote_pressed("A"):
                return
            if self.key_pressed("q") or self.remote_pressed("select"):
                raise SafetyStop("用户在启动阶段退出")
            t_next += self.dt
            self._sleep_to(t_next)


    FOREIGN_HELP = ("      → 说明还有别的控制器在给电机发低层指令（机载运控没真正退出 / 另一个部署程序还开着）。\n"
                    "        处理：1) 关掉其他部署程序（ps aux | grep -E 'deploy|cylinder|g1_'）；\n"
                    "              2) 用遥控器进入调试模式：机器人吊起 → L2+B 进阻尼/零力矩 → L2+R2 进调试模式，然后加 --skip-release 重新运行；\n"
                    "              3) 仍不行就重启机器人后直接进调试模式。")

    def _check_foreign(self, stage: str, window: float = 1.0):
        """硬性检查：最近 window 秒 rt/lowcmd 上只能有本进程（标签一致）的指令，且本进程的指令确实在回环里出现。"""
        src = self.robot.cmd_sources(window)
        line = source_line(src, self.robot)
        self.logger.event("cmd_source_check", self.now(), stage=stage, **{k: v for k, v in src.items()})
        if src["foreign"] > 0:
            info = getattr(self.robot, "foreign_last", None)
            print(f"\n[!!] {stage}：{line}")
            print(f"     最近一条外来指令：{info}")
            print(self.FOREIGN_HELP)
            raise SafetyStop("rt/lowcmd 上存在不是本程序的指令，拒绝继续")
        if not self.robot.is_sim and src["own"] < 0.5 * window / self.dt * 0.5:
            print(f"\n[!!] {stage}：{line}")
            print("     本程序发出的指令没有在 rt/lowcmd 上看到（DDS 没发出去 / 网卡不对），无法确认指令来源，拒绝继续。")
            raise SafetyStop("看不到本程序的 rt/lowcmd")
        print(f"\n      [{stage}] {line}")

    def startup(self, skip_release=False):
        r, p = self.robot, self.pol
        r.wait_state()
        if r.is_sim:
            print("[sim] MuJoCo 后端：直接从默认姿态开始")
            return
        if not skip_release:
            r.release_sport_mode()
        zeros = np.zeros(29)
        last0 = [0.0]

        def zero_torque():
            self.send(self.st.q, zeros, zeros)
            if time.perf_counter() - last0[0] > 0.3:
                last0[0] = time.perf_counter()
                src = self.robot.cmd_sources(1.0)
                sys.stdout.write("\r\x1b[2K      " + source_line(src, self.robot) + ("  ⚠ 不能继续！" if src["foreign"] > 0 else ""))
                sys.stdout.flush()

        self._wait("\n[1/3] 零力矩状态。确认机器人已吊好、脚离地 → 按 Enter（或遥控器 START）缓慢回到默认姿态；q 退出", zero_torque)
        self._check_foreign("[1/3]")
        # 3 s 插值到默认姿态
        q0 = self.robot.read().q
        n = int(3.0 / self.dt)
        t_next = time.perf_counter()
        for i in range(n):
            self.poll_inputs()
            if self.key_pressed("q") or self.remote_pressed("select"):
                raise SafetyStop("回默认姿态时退出")
            a = (i + 1) / n
            self.send(q0 * (1 - a) + p.default * a, p.kp, p.kd)
            t_next += self.dt
            self._sleep_to(t_next)
        err = np.abs(self.robot.read().q - p.default)
        print(f"\n      已到默认姿态，最大关节误差 {np.degrees(err.max()):.1f}°（{p.JN[int(err.argmax())]}）")
        self._check_foreign("回默认姿态")
        mm = self.pd_mismatch()
        if mm is not None and self.pd_limit > 0 and mm > self.pd_limit:
            print(f"\n[!!] 腿部电机没有跟随本程序的 PD 指令（力矩偏差 {mm:.2f}，正常 < 0.1）：身体发软、姿态到不了位。")
            print(self.FOREIGN_HELP)
            raise SafetyStop("腿部电机未执行本程序指令，拒绝启动策略")
        iA = [self.pol.JN.index(n) for n in ("left_ankle_pitch_joint", "right_ankle_pitch_joint")]
        last = [0.0]

        def hold():
            self.send(p.default, p.kp, p.kd)
            if time.perf_counter() - last[0] > 0.2 and self.st is not None:
                last[0] = time.perf_counter()
                g = self.st.proj_g
                pitch, roll = math.degrees(math.asin(max(-1, min(1, g[0])))), math.degrees(math.asin(max(-1, min(1, -g[1]))))
                ok = abs(pitch) <= self.start_tilt and abs(roll) <= self.start_tilt
                mm = self.pd_mismatch()
                pd_ok = mm is None or self.pd_limit <= 0 or mm <= self.pd_limit
                src = self.robot.cmd_sources(1.0)
                fr = src["foreign"]
                msg = ("可以启动（指令来源仅本程序）" if ok and pd_ok and fr <= 0 else
                       ("⚠ 有外来 lowcmd" if fr > 0 else ("⚠ 腿没跟随指令" if not pd_ok else f"倾斜 > {self.start_tilt:.0f}°，先扶正")))
                sys.stdout.write(f"\r\x1b[2K      pitch {pitch:+5.1f}° roll {roll:+5.1f}°  踝力矩 L {self.st.tau[iA[0]]:+5.1f} R {self.st.tau[iA[1]]:+5.1f}  "
                                 f"PD跟随偏差 {'—' if mm is None else f'{mm:.2f}'}  {msg}")
                sys.stdout.flush()

        while True:
            self._wait("[2/3] 保持默认姿态。把吊架降到双脚完全承重、躯干扶正（pitch/roll 接近 0）、保护绳放松但不脱钩"
                       " → 按 Enter（或遥控器 A）启动策略；q 退出", hold)
            self._check_foreign("[2/3]")
            mm = self.pd_mismatch()
            if mm is not None and self.pd_limit > 0 and mm > self.pd_limit:
                print(f"\n[!!] 腿部电机没有跟随本程序的 PD 指令（力矩偏差 {mm:.2f}，正常 < 0.1），不启动策略。")
                print(self.FOREIGN_HELP)
                raise SafetyStop("腿部电机未执行本程序指令，拒绝启动策略")
            g = self.robot.read().proj_g
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -g[2]))))
            if tilt <= self.start_tilt * 1.42:
                break
            print(f"\n      躯干倾斜 {tilt:.1f}°，超过 {self.start_tilt:.0f}°，不启动策略。扶正后再按 Enter。")
        print("\n[3/3] 策略运行中：W/A/S/D 平移，Z/C 转向，空格停，X 立即停，Q 结束遥控；遥控器 SELECT / Ctrl+C 立即阻尼")

    # ---------------------------------------------------------------- 主循环
    def run(self, cmd_source, on_tick=None, quit_on_q=True):
        r, p, L = self.robot, self.pol, self.logger
        p.reset()
        self.tick = 0
        t_next = time.perf_counter()
        t_prev = t_next
        while True:
            loop_start = time.perf_counter()
            st = self.poll_inputs()
            age = r.state_age()
            if age > self.max_age:
                raise SafetyStop(f"lowstate 超时 {age * 1e3:.0f} ms")
            if st.proj_g[2] > -self.tilt_cos:
                raise SafetyStop(f"躯干倾斜过大（proj_g_z={st.proj_g[2]:.2f}），判定摔倒")
            if (quit_on_q and self.key_pressed("q")) or self.remote_pressed("select"):
                raise SafetyStop("用户退出（q / 遥控器 SELECT）")
            cmd_in = cmd_source(self, st)
            if cmd_in is None:
                return
            self.cmd = np.asarray(cmd_in, dtype=np.float64)
            phase = p.phase
            target, cmd_used, a, infer_ms = p.step(st, self.cmd)
            if self.guard_ticks > 0:
                bad = []
                if self.guard_rate > 0 and max(abs(st.gyro[0]), abs(st.gyro[1])) > self.guard_rate:
                    bad.append(f"roll/pitch 角速度 {max(abs(st.gyro[0]), abs(st.gyro[1])):.2f} rad/s")
                if self.guard_yaw > 0 and abs(st.gyro[2]) > self.guard_yaw:
                    bad.append(f"偏航角速度 {abs(st.gyro[2]):.2f} rad/s")
                # 动作打满单独计数：v3 在 1.5 m/s 阶跃急停时会正常打满 3 拍（MuJoCo 全场景实测最长 3 拍），连续 guard_sat_ticks 拍才算失稳
                self._sat_n = self._sat_n + 1 if np.abs(a).max() >= 0.98 * getattr(p, "clip", 5.0) else 0
                if self.guard_sat_ticks > 0 and self._sat_n >= self.guard_sat_ticks:
                    L.log(st, self.cmd, cmd_used, phase, target, a, infer_ms, (loop_start - t_prev) * 1e3, age * 1e3)
                    raise SafetyStop(f"失稳保护：动作连续 {self._sat_n} 拍打满 ±5（--guard-sat-ticks 可调，0 关闭）")
                mm = self.pd_mismatch() if self.tick >= 25 else None
                if mm is not None and self.pd_limit > 0 and mm > 1.6 * self.pd_limit:
                    raise SafetyStop(f"腿部电机没有跟随本程序指令（力矩偏差 {mm:.2f}，正常 < 0.1）：可能有其他控制器在发 rt/lowcmd")
                self._guard_n = self._guard_n + 1 if bad else 0
                if self._guard_n >= self.guard_ticks:
                    L.log(st, self.cmd, cmd_used, phase, target, a, infer_ms, (loop_start - t_prev) * 1e3, age * 1e3)
                    raise SafetyStop(f"失稳保护：连续 {self._guard_n} 拍 " + "、".join(bad) + "（--guard-rate / --guard-ticks 可调，0 关闭）")
            if not r.is_sim and self.tick > 0 and self.tick % int(round(1.0 / self.dt)) == 0:
                src = r.cmd_sources(1.0)
                if src["foreign"] > 0:
                    L.event("cmd_source_foreign", self.now(), **src)
                    raise SafetyStop("运行中检测到外来 rt/lowcmd：" + source_line(src, r))
            self.send(target, p.kp, p.kd)
            self.tick_wall, self.send_wall = loop_start, time.perf_counter()
            r.step_physics()
            L.log(st, self.cmd, cmd_used, phase, target, a, infer_ms, (loop_start - t_prev) * 1e3, age * 1e3)
            t_prev = loop_start
            if on_tick:
                on_tick(self, st)
            self.tick += 1
            t_next += self.dt
            if time.perf_counter() > t_next + 3 * self.dt and not self.fast:
                t_next = time.perf_counter()  # 严重超时则重新对齐，避免追帧
            self._sleep_to(t_next)

    def damping(self, seconds=None):
        """阻尼模式（kp=0, kd=8）。真机：持续发送直到 Ctrl+C / Enter；仿真：直接返回。"""
        r = self.robot
        kd = np.full(29, 8.0)
        zeros = np.zeros(29)
        if r.is_sim:
            return
        print("\n[safe] 进入阻尼模式（kp=0, kd=8）。确认机器人已被吊架接住后，按 Enter 或 Ctrl+C 结束程序。", flush=True)
        t_end = None if seconds is None else time.monotonic() + seconds
        try:
            while t_end is None or time.monotonic() < t_end:
                st = r.read()
                r.send(st.q, zeros, kd)
                if any(c in ("\n", "\r") for c in self.keys.get_all()):
                    break
                time.sleep(self.dt)
        except KeyboardInterrupt:
            pass


# ============================================================================ 公共命令行参数
def add_common_args(ap):
    here = Path(__file__).resolve().parent
    ap.add_argument("--model", default="13", help="13 = v3a_full13@2000（腿+腰yaw），或模型目录路径")
    ap.add_argument("--sim", action="store_true", help="用 MuJoCo 后端演练（不连真机）")
    ap.add_argument("--net", default="eth0", help="真机：连接 G1 的网卡名（ip a 查看，如 enp3s0 / eth0）")
    ap.add_argument("--domain", type=int, default=0, help="DDS domain id")
    ap.add_argument("--skip-release", action="store_true", help="真机：不调用 MotionSwitcher 释放运控（已手动进入调试模式时用）")
    ap.add_argument("--desc", default=os.environ.get("G1_DESC", str(Path(__file__).resolve().parent / "unitree_ros/robots/g1_description")),
                    help="仿真：unitree_ros g1_description 目录")
    ap.add_argument("--viewer", action="store_true", help="仿真：打开 MuJoCo 窗口")
    ap.add_argument("--fast", action="store_true", help="仿真：不按实时节拍跑（无键盘时做快速回归）")
    ap.add_argument("--log-dir", type=Path, default=here / "logs", help="日志目录")
    ap.add_argument("--tilt-limit", type=float, default=50.0, help="倾角保护阈值（度），超过即进阻尼")
    ap.add_argument("--guard-rate", type=float, default=1.5, help="失稳保护：roll/pitch 角速度阈值 rad/s（仿真正常运动最大 1.1；0 关闭）")
    ap.add_argument("--guard-yaw", type=float, default=3.0, help="失稳保护：偏航角速度阈值 rad/s（指令最大 2；0 关闭）")
    ap.add_argument("--guard-ticks", type=int, default=3, help="失稳保护：角速度连续超限多少拍（20 ms/拍）触发阻尼；0 关闭全部失稳保护")
    ap.add_argument("--guard-sat-ticks", type=int, default=8, help="失稳保护：动作连续打满 ±5 多少拍触发阻尼（v3 急停正常最多 3 拍）；0 关闭这一项")
    ap.add_argument("--seed", type=int, default=0, help="起步相位随机数种子（训练里起步相位 0.55 / 0.05 各 50%%）")
    ap.add_argument("--pd-check", type=float, default=0.25, help="腿部 PD 跟随检查阈值（力矩相对偏差；S5b 真机 0.02-0.05）；0 关闭")
    ap.add_argument("--start-tilt", type=float, default=4.0, help="启动策略前躯干 pitch/roll 允许的最大倾斜（度）")
    ap.add_argument("--cmd-mode", choices=["smooth", "step"], default="smooth",
                    help="smooth = 训练 SMOOTH 段（按加速度斜坡过渡，真机首测推荐）；step = 训练 STEP 阶跃（最敏捷）")
    ap.add_argument("--acc-lin", type=float, default=1.0, help="smooth 模式线速度斜坡 m/s²（训练范围 0.5-1.5）")
    ap.add_argument("--acc-ang", type=float, default=2.0, help="smooth 模式角速度斜坡 rad/s²（训练范围 1-3）")
    ap.add_argument("--swing-scale", type=float, default=1.0, help="手臂摆动幅度系数（训练每回合随机 0-1）")
    ap.add_argument("--settle", choices=["timeout", "estimate"], default="timeout",
                    help="停步后步态时钟冻结条件：timeout = 指令归零 0.8 s；estimate = 另加接触估计+IMU 判稳")
    return ap


def resolve_model(m: str) -> Path:
    here = Path(__file__).resolve().parent
    alias = {"13": "v3a_full13_2000"}
    p = here / "models" / alias[m] if m in alias else Path(m)
    if not (p / "deploy_config.json").exists():
        raise FileNotFoundError(f"模型目录 {p} 里没有 deploy_config.json")
    return p


def make_policy(args):
    from sl_policy import SuperLocoV3Policy

    return SuperLocoV3Policy(resolve_model(args.model), cmd_mode=args.cmd_mode, acc_lin=args.acc_lin, acc_ang=args.acc_ang,
                             swing_scale=args.swing_scale, settle_mode=args.settle, seed=getattr(args, "seed", 0))


def make_robot(args, pol):
    if args.sim:
        return SimG1(pol, args.desc, viewer=args.viewer)
    return RealG1(args.net, args.domain)
