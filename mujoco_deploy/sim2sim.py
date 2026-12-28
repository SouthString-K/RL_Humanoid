#!/usr/bin/env python3
"""super_loco v3 MuJoCo sim2sim 评测（脚本化指令，跑完给出指标；可选录视频）。

和真机走的是同一条代码路径：g1_core.Controller.run（倾角保护 / 指令 -> sl_policy.step -> send -> 物理步进），
只是指令来自脚本、后端是 SimG1（1 kHz 显式 PD + 力矩限幅）。

  python3 sim2sim.py --model 13 --cmd-mode step --fast                         # 默认场景 trace,agility,drift
  MUJOCO_GL=egl python3 sim2sim.py --model 13 --cmd-mode step --fast --scenes walk,cylinder --video logs/mujoco_v3a_13
  python3 sim2sim.py --model 13 --scenes cylinder --viewer                     # 实时窗口

场景（STEP = 训练里的阶跃切换；--cmd-mode smooth 时按斜坡过渡）：
  trace     与 tools/export_and_trace.py 相同的 36 s 序列（可与 Isaac 金标准轨迹对比速度曲线）
  agility   急停（0.6/1.2/1.5 -> 0）、折返（1.2 -> -0.6）、侧移启动、原地 2 rad/s
  drift     后退 / 左移 / 右移 / 前进 各 10 s，统计航向漂移和横向偏移（v3 的重点）
  walk      普通行走 38 s：前进 0.6/1.0、急停、后退、左右侧移、原地转 180°、弧线、斜走
  cylinder  圆柱场景 35 s：宽缝直走 -> 停、左转 90°、侧身过 0.60 m 窄缝 -> 转回 -> 前方有人急停后退 -> 侧让等待 -> 绕行 -> 回原路线
            圆柱按指令链的名义轨迹摆放（策略看不到圆柱，纯开环指令，间隙完全取决于跟踪精度和漂移）
指标：速度跟踪 RMSE（切换后 1.0 s 起算）、急停时间 / 距离、航向漂移、横向偏移、圆柱最小间隙（随朝向转动的矩形脚印）、是否跌倒。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from g1_core import Controller, HeadingHold, KeyReader, Logger, SafetyStop, SimG1, add_common_args, make_policy

H = math.pi / 2
TRACE = [(1.0, (0.6, 0, 0)), (5.0, (1.2, 0, 0)), (8.0, (0, 0, 0)), (10.0, (-0.5, 0, 0)), (14.0, (0, 0.4, 0)),
         (18.0, (0, -0.4, 0)), (22.0, (0.8, 0, -1.0)), (25.0, (0, 0, 1.5)), (27.0, (0.5, 0.3, 0)), (31.0, (0.0, 0.0, 0.0))]  # fmt: skip


def chain_to_script(chain):
    """[(vx, vy, wz, seconds, label)] -> ([(t, cmd)], [(t, label)], total)"""
    s, labels, t = [], [], 0.0
    for vx, vy, wz, d, lab in chain:
        s.append((t, (vx, vy, wz)))
        labels.append((t, lab))
        t += d
    return s, labels, t


WALK = [
    (0.0, 0.0, 0.0, 1.5, "stand"),
    (0.6, 0.0, 0.0, 4.0, "forward 0.6"),
    (1.0, 0.0, 0.0, 3.0, "forward 1.0"),
    (0.0, 0.0, 0.0, 1.5, "stop"),
    (-0.5, 0.0, 0.0, 4.0, "backward 0.5"),
    (0.0, 0.0, 0.0, 1.0, "stop"),
    (0.0, 0.35, 0.0, 4.0, "left 0.35"),
    (0.0, -0.35, 0.0, 4.0, "right 0.35"),
    (0.0, 0.0, 1.0, 2 * H, "turn left 180"),
    (0.6, 0.0, 0.0, 3.0, "forward 0.6"),
    (0.6, 0.0, -0.6, 4.0, "arc right"),
    (0.6, 0.2, 0.0, 3.0, "diagonal"),
    (0.0, 0.0, 0.0, 2.0, "stop"),
]
CYL = [
    (0.0, 0.0, 0.0, 1.5, "stand"),
    (0.6, 0.0, 0.0, 4.0, "C1 wide gap: walk through"),
    (0.0, 0.0, 0.0, 0.6, "C2 narrow gap: stop"),
    (0.0, 0.0, 1.0, H, "C2: turn left 90"),
    (0.0, -0.3, 0.0, 4.5, "C2: sideways through 0.60 m gap"),
    (0.0, 0.0, -1.0, H, "C2: turn back"),
    (0.5, 0.0, 0.0, 4.0, "walk on"),
    (0.0, 0.0, 0.0, 0.6, "C6 person ahead: stop"),
    (-0.4, 0.0, 0.0, 2.0, "C6: back off"),
    (0.0, 0.35, 0.0, 2.5, "C3 waiter: side step left"),
    (0.0, 0.0, 0.0, 1.5, "C3: wait"),
    (0.6, 0.0, 0.0, 4.5, "C5: pass the person"),
    (0.0, -0.35, 0.0, 2.5, "back to route"),
    (0.6, 0.0, 0.0, 2.5, "walk on"),
    (0.0, 0.0, 0.0, 1.5, "stop"),
]


def agility_script():
    s, t = [], 1.0
    for v in (0.6, 1.2, 1.5):
        s += [(t, (v, 0, 0)), (t + 3.0, (0, 0, 0))]
        t += 5.0
    s += [(t, (1.2, 0, 0)), (t + 3.0, (-0.6, 0, 0)), (t + 5.5, (0, 0, 0))]
    t += 7.5
    s += [(t, (0, 0.5, 0)), (t + 2.5, (0, 0, 0))]
    t += 4.0
    s += [(t, (0, 0, 2.0)), (t + 3.0, (0, 0, 0))]
    return s, None, t + 4.5


def drift_script():
    s, t = [], 1.0
    for c in ((-0.5, 0, 0), (0, 0.4, 0), (0, -0.4, 0), (0.6, 0, 0), (1.0, 0, 0)):
        s += [(t, c), (t + 10.0, (0, 0, 0))]
        t += 12.0
    return s, None, t


SCENES = {"trace": lambda: (TRACE, None, 36.0), "agility": agility_script, "drift": drift_script,
          "walk": lambda: chain_to_script(WALK), "cylinder": lambda: chain_to_script(CYL)}

# ---------------------------------------------------------------- cylinder layout (same rules as the Isaac demo)
HALF_W, HALF_D, HALF_D_FRONT = 0.225, 0.125, 0.20  # supermimic obstacles.py footprint


def nominal_path(pol, script, seconds, tau=0.3):
    """部署代码自己的指令管线（step / smooth 与真机一致）给出 c_t，再加一阶速度滞后 tau，积分得到名义轨迹 (x, y, yaw)。"""
    p = type(pol)(pol.dir, cmd_mode=pol.cmd_mode, acc_lin=pol.acc[0], acc_ang=pol.acc[2])
    p.reset()
    dt = pol.dt
    x = y = yaw = 0.0
    v = np.zeros(3)
    out, si, cur = [], 0, np.zeros(3)
    for k in range(int(round(seconds / dt))):
        if si < len(script) and k * dt >= script[si][0] - 1e-9:
            cur = np.array(script[si][1], float)
            si += 1
        p.update_command(cur)
        v += (p.cmd - v) * dt / tau
        yaw += v[2] * dt
        x += (math.cos(yaw) * v[0] - math.sin(yaw) * v[1]) * dt
        y += (math.sin(yaw) * v[0] + math.cos(yaw) * v[1]) * dt
        out.append((k * dt, x, y, yaw))
    return np.array(out)


def cylinder_layout(nom, script):
    t = nom[:, 0]
    seg_t = [s[0] for s in script] + [t[-1] + 1]

    def seg(i):
        m = (t >= seg_t[i]) & (t < seg_t[i + 1])
        k = np.nonzero(m)[0]
        return nom[k[len(k) // 2]], nom[k[0]], nom[k[-1]]

    cyl = []
    p, _, _ = seg(1)  # C1 wide frontal gap 0.75 m
    for s in (-1, 1):
        cyl.append((p[1], p[2] + s * (0.75 / 2 + 0.22), 0.22))
    _, a, b = seg(4)  # C2 sideways gap 0.60 m, two pairs
    for f in (0.3, 0.7):
        cx = a[1] + f * (b[1] - a[1])
        for s in (-1, 1):
            cyl.append((cx, a[2] + s * (0.60 / 2 + 0.20), 0.20))
    _, _, e = seg(7)  # C6 person 0.55 m ahead of the stop point
    cyl.append((e[1] + 0.55 + 0.26, e[2], 0.26))
    _, _, e = seg(11)  # second person ahead on the passing lane
    cyl.append((e[1] + 1.1, e[2], 0.18))
    return cyl


def clearance(x, y, yaw, cyl):
    c, s = math.cos(yaw), math.sin(yaw)
    best = (9.0, -1)
    for j, (ox, oy, r) in enumerate(cyl):
        lx, ly = c * (ox - x) + s * (oy - y), -s * (ox - x) + c * (oy - y)
        qx, qy = min(max(lx, -HALF_D), HALF_D_FRONT), min(max(ly, -HALF_W), HALF_W)
        d = math.hypot(lx - qx, ly - qy) - r
        best = min(best, (d, j))
    return best


# ---------------------------------------------------------------- video
def write_mp4(fn, frames, fps):
    import shutil
    import subprocess

    h, w = frames[0].shape[:2]
    if shutil.which("ffmpeg"):
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                              "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", fn], stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(np.ascontiguousarray(f).tobytes())
        p.stdin.close()
        p.wait()
        return
    import cv2

    vw = cv2.VideoWriter(fn, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f[:, :, ::-1])
    vw.release()


class Recorder:
    """离屏渲染 + 文字叠加 + 骨盆轨迹线。"""

    def __init__(self, robot, title, overview, fps=25, size=(720, 1280)):
        import mujoco
        from PIL import ImageFont

        self.mj, self.robot, self.title, self.fps = mujoco, robot, title, fps
        self.r = mujoco.Renderer(robot.m, *size)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        if overview:
            self.cam.distance, self.cam.elevation, self.cam.azimuth = 6.5, -38, -60
        else:
            self.cam.distance, self.cam.elevation, self.cam.azimuth = 3.6, -18, -55
        self.look = None
        self.trail, self.frames = [], []
        try:
            self.big = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
            self.small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        except OSError:
            self.big = self.small = ImageFont.load_default()

    def __call__(self, k, dt, label, cmd, meas, head_obs, clr=None):
        from PIL import Image, ImageDraw

        d = self.robot.d
        p = d.qpos[:3].copy()
        if k % 5 == 0:
            self.trail.append(p[:2].copy())
        if k % max(1, round(1 / (self.fps * dt))):
            return
        self.look = p.copy() if self.look is None else self.look + 0.08 * (p - self.look)
        self.cam.lookat[:] = [self.look[0], self.look[1], 0.7]
        self.r.update_scene(d, self.cam)
        scn = self.r.scene
        for pt in self.trail[-500:]:
            if scn.ngeom >= scn.maxgeom:
                break
            self.mj.mjv_initGeom(scn.geoms[scn.ngeom], self.mj.mjtGeom.mjGEOM_SPHERE, [0.015, 0, 0], [pt[0], pt[1], 0.01],
                                 np.eye(3).ravel(), np.array([0.1, 0.4, 0.9, 0.8], dtype=np.float32))
            scn.ngeom += 1
        img = Image.fromarray(self.r.render())
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, img.width, 76], fill=(0, 0, 0))
        dr.text((16, 8), f"{self.title}   |   {label}", fill=(255, 255, 255), font=self.big)
        extra = f"   clearance {clr:+.2f} m" if clr is not None else ""
        dr.text((16, 46), f"t={k * dt:5.1f}s  cmd vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f}   meas vx={meas[0]:+.2f} vy={meas[1]:+.2f}"
                f" wz={meas[2]:+.2f}   head_err={math.degrees(head_obs):+.1f}°{extra}", fill=(190, 215, 255), font=self.small)
        foot = "MuJoCo 1 kHz PD | same deploy code path as the real robot"
        dr.text((img.width - 16 - dr.textlength(foot, font=self.small), img.height - 30), foot, fill=(50, 50, 50), font=self.small)
        self.frames.append(np.asarray(img))


# ---------------------------------------------------------------- run
def run_scene(pol, robot, script, seconds, labels=None, rec=None, cyl=None, tilt_limit=50.0, holder=None, guard=None):
    """Controller.run（与真机相同的主循环，含同样的失稳保护参数）驱动脚本化指令。"""
    ctrl = Controller(robot, pol, KeyReader(enabled=False), Logger(None), fast=True, tilt_limit_deg=tilt_limit, **(guard or {}))
    dt = pol.dt
    n = int(round(seconds / dt))
    rows = []
    state = {"si": 0, "li": 0, "cur": np.zeros(3), "label": "", "fell": None, "min_clr": (9.0, -1)}

    def source(c, st):
        k = c.tick
        if k >= n:
            return None
        t = k * dt
        while state["si"] < len(script) and t >= script[state["si"]][0] - 1e-9:
            state["cur"] = np.array(script[state["si"]][1], dtype=float)
            state["si"] += 1
        while labels and state["li"] < len(labels) and t >= labels[state["li"]][0] - 1e-9:
            state["label"] = labels[state["li"]][1]
            state["li"] += 1
        if holder is not None:  # 与 deploy.py 的 H 键同一个外环
            return holder(state["cur"], st.yaw, dt)
        return state["cur"]

    def on_tick(c, st):
        k = c.tick
        tr = st.truth  # [vx_b, vy_b, wz, x, y, yaw]（tick 开始时的状态）
        z = robot.d.qpos[2]
        clr = None
        if cyl:
            clr, j = clearance(tr[3], tr[4], tr[5], cyl)
            state["min_clr"] = min(state["min_clr"], (clr, j))
        rows.append([k * dt, *pol.cmd, *tr, z, pol.phase, float(pol.standing), *pol.contact_est, pol.head_obs, *pol.vel_est,
                     clr if clr is not None else np.nan, st.gyro[0], st.gyro[1], st.gyro[2], float(np.abs(pol.last_a).max())])
        if rec is not None:
            rec(k, dt, state["label"] or f"cmd {tuple(np.round(state['cur'], 2))}", pol.cmd, tr[:3], pol.head_obs, clr)

    try:
        ctrl.run(source, on_tick=on_tick, quit_on_q=False)
    except SafetyStop as e:
        state["fell"] = len(rows) * dt
        print(f"  [safety] {e}")
    return np.array(rows), state


def metrics(R, script, dt):
    """R cols: t, cmd(3), vx_b, vy_b, wz, x, y, yaw, z, phase, standing, c_l, c_r, head_obs, vel_est(3), clr"""
    t, v = R[:, 0], R[:, 4:7]
    x, y, yaw = R[:, 7], R[:, 8], np.unwrap(R[:, 9])
    out = {"segments": []}
    times = [s[0] for s in script] + [t[-1] + dt]
    k = int(0.2 / dt)
    vs = np.stack([np.convolve(v[:, j], np.ones(k) / k, mode="same") for j in range(3)], 1)
    for i, (ts, c) in enumerate(script):
        te = times[i + 1]
        m = (t >= ts) & (t < te)
        if m.sum() < 5:
            continue
        seg = {"t": ts, "cmd": list(c)}
        steady = m & (t >= ts + 1.0)
        if steady.sum() > 5:
            seg["vel_mean"] = vs[steady].mean(0).round(3).tolist()
            seg["lin_rmse"] = float(np.sqrt(((vs[steady, :2] - np.array(c[:2])) ** 2).sum(1).mean()))
            seg["yaw_rate_err"] = float(vs[steady, 2].mean() - c[2])
        if np.allclose(c, 0) and i > 0 and np.linalg.norm(script[i - 1][1][:2]) > 0.3:
            sp = np.linalg.norm(vs[m, :2], axis=1)
            idx = np.nonzero(sp < 0.1)[0]
            if len(idx):
                j = np.nonzero(m)[0][idx[0]]
                seg["brake_time"] = float(t[j] - ts)
                j0 = np.nonzero(m)[0][0]
                seg["brake_dist"] = float(math.hypot(x[j] - x[j0], y[j] - y[j0]))
            else:
                seg["brake_time"] = None
        if abs(c[2]) < 1e-6 and np.linalg.norm(c[:2]) > 0.1 and m.sum() > 5:
            j = np.nonzero(m)[0]
            j0, j1 = j[0], j[-1]
            seg["heading_change_deg"] = float(math.degrees(yaw[j1] - yaw[j0]))
            ang = yaw[j0] + math.atan2(c[1], c[0])
            dx, dy = x[j1] - x[j0], y[j1] - y[j0]
            seg["along_m"] = float(math.cos(ang) * dx + math.sin(ang) * dy)
            seg["cross_track_m"] = float(-math.sin(ang) * dx + math.cos(ang) * dy)
            seg["expected_m"] = float(np.linalg.norm(c[:2]) * (t[j1] - t[j0]))
        out["segments"].append(seg)
    return out


def compare_isaac(R, trace_path, dt):
    T = np.load(trace_path)
    q = T["quat"]
    yaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    p = T["root_pos"]
    vw = np.gradient(p[:, :2], dt, axis=0)
    vb = np.stack([np.cos(yaw) * vw[:, 0] + np.sin(yaw) * vw[:, 1], -np.sin(yaw) * vw[:, 0] + np.cos(yaw) * vw[:, 1]], 1)
    wz = T["gyro"][:, 2]
    n = min(len(R), len(vb))
    k = int(0.2 / dt)
    sm = lambda a: np.convolve(a, np.ones(k) / k, mode="same")  # noqa: E731
    out = {}
    for j, name, isa in ((0, "vx", vb[:, 0]), (1, "vy", vb[:, 1]), (2, "wz", wz)):
        out[f"{name}_rmse_mujoco_vs_isaac"] = float(np.sqrt(np.mean((sm(R[:n, 4 + j]) - sm(isa[:n])) ** 2)))
    yi = np.unwrap(yaw[:n]) - yaw[0]
    ym = np.unwrap(R[:n, 9]) - R[0, 9]
    out["final_xy_isaac"] = (p[n - 1, :2] - p[0, :2]).round(3).tolist()
    out["final_xy_mujoco"] = [round(float(R[n - 1, 7] - R[0, 7]), 3), round(float(R[n - 1, 8] - R[0, 8]), 3)]
    out["final_yaw_deg_isaac_vs_mujoco"] = [round(math.degrees(yi[-1]), 1), round(math.degrees(ym[-1]), 1)]
    return out


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--scenes", default="trace,agility,drift")
    ap.add_argument("--video", default=None, help="把每个场景录成 <video>_<scene>.mp4")
    ap.add_argument("--out", type=Path, default=None, help="指标 JSON 输出路径")
    ap.add_argument("--heading-hold", action="store_true", help="打开路线航向保持外环（= deploy.py 的 H 键）")
    ap.add_argument("--hold-k", type=float, default=1.0)
    ap.add_argument("--hold-max", type=float, default=0.5)
    a = ap.parse_args()
    a.sim = True
    pol = make_policy(a)
    report = {"model": pol.dir.name, "cmd_mode": pol.cmd_mode, "heading_hold": a.heading_hold}
    tag = pol.cmd_mode + ("_hold" if a.heading_hold else "")
    for scene in a.scenes.split(","):
        script, labels, secs = SCENES[scene]()
        pol.reset()
        cyl = None
        if scene == "cylinder":
            cyl = cylinder_layout(nominal_path(pol, script, secs), script)
        robot = SimG1(pol, a.desc, viewer=a.viewer, obstacles=cyl, render_size=(1280, 720) if a.video else None)
        title = f"super_loco_v3 13@2000 [{pol.cmd_mode}{'+hold' if a.heading_hold else ''}]"
        rec = Recorder(robot, title, overview=(scene == "cylinder")) if a.video else None
        holder = HeadingHold(a.hold_k, a.hold_max) if a.heading_hold else None
        guard = {"guard_rate": a.guard_rate, "guard_yaw": a.guard_yaw, "guard_ticks": a.guard_ticks, "guard_sat_ticks": a.guard_sat_ticks}
        R, S = run_scene(pol, robot, script, secs, labels, rec, cyl, a.tilt_limit, holder, guard)
        res = metrics(R, script, pol.dt)
        res["fell_at"] = S["fell"]
        res["duration"] = float(R[-1, 0])
        res["head_obs_abs_max_deg"] = float(np.degrees(np.nanmax(np.abs(R[:, 15]))))
        res["vel_est_rmse"] = np.sqrt(np.nanmean((R[:, 16:18] - R[:, 4:6]) ** 2, 0)).round(3).tolist()
        sat = R[:, 23] >= 0.98 * pol.clip
        run_len = max((len(x) for x in "".join("1" if v else "0" for v in sat).split("0")), default=0)
        res["guard_stats"] = {"max_rollpitch_rate": round(float(np.abs(R[:, 20:22]).max()), 2), "max_yaw_rate": round(float(np.abs(R[:, 22]).max()), 2),
                              "max_abs_action": round(float(R[:, 23].max()), 2), "action_sat_ticks": int(sat.sum()), "action_sat_longest_run": int(run_len)}
        if cyl:
            res["cylinders"] = [list(map(lambda v: round(v, 3), c)) for c in cyl]
            res["min_clearance_m"] = round(S["min_clr"][0], 3)
            res["min_clearance_cyl"] = S["min_clr"][1]
            res["contact_steps"] = int(np.sum(R[:, 19] < 0))
        if scene == "trace" and pol.cmd_mode == "step":
            tp = pol.dir / "trace.npz"
            if tp.exists():
                res["vs_isaac"] = compare_isaac(R, tp, pol.dt)
        report[scene] = res
        if Path(a.log_dir).exists():
            np.save(Path(a.log_dir) / f"sim2sim_{pol.dir.name}_{tag}_{scene}.npy", R)
        if rec is not None and rec.frames:
            fn = f"{Path(a.video).with_suffix('')}_{tag}_{scene}.mp4"
            write_mp4(fn, rec.frames, rec.fps)
            print(f"[video] {fn}  ({len(rec.frames) / rec.fps:.1f}s)")
        if robot.viewer is not None:
            robot.viewer.close()
        print(f"\n== {scene}: {'跌倒 @ %.2fs' % S['fell'] if S['fell'] else '全程未跌倒'}，{res['duration']:.1f}s"
              + (f"，圆柱最小间隙 {res['min_clearance_m']:+.3f} m（cyl{res['min_clearance_cyl']}），接触 {res['contact_steps']} 拍" if cyl else "")
              + f"  保护量 {res['guard_stats']}")
        for s in res["segments"]:
            items = [f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items() if k not in ("t", "cmd")]
            print(f"  t={s['t']:5.1f} cmd={tuple(round(c, 2) for c in s['cmd'])}  " + "  ".join(items))
        if "vs_isaac" in res:
            print("  与 Isaac 同序列对比:", res["vs_isaac"])
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
        print(f"[out] {a.out}")
    return 0 if all(report[s]["fell_at"] is None for s in a.scenes.split(",")) else 1


if __name__ == "__main__":
    sys.exit(main())
