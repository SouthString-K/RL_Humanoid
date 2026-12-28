#!/usr/bin/env python3
"""圆柱（= 人）避让场景测试 + 切换 / 响应时间记录（super_loco v3）。

场景与 g1_deploy/cylinder_test.py 完全相同：策略看不到圆柱，"避让"由上层速度指令链完成。
脚本先让 G1 正常行走，在"遇到人"的时刻（事件）切换成避让指令，记录机器人多快响应。

两种触发方式：
  --trigger auto    按脚本时间自动触发（默认，可重复、可对比）
  --trigger manual  真人走进机器人前方时，操作员按 空格 触发（含人反应时间）

每个事件记录（定义与 deploy.py / 训练标签相同，见 response.py）：
  t_event        事件时刻（场景内 s）
  t_sw_ms        软件延迟：触发 → 带新指令的 lowcmd 发出（含推理）
  c_prev → c_new 事件引起的指令切换
  response_time  切换后速度进入 eps 带并保持 0.2 s 的进入时刻（s）；停止另记 braking_time / braking_dist
  仿真额外给出 MuJoCo 真值下的同一指标（_true）和与"人"的最小净距。

用法（指令模式默认 step = 训练里的阶跃切换；加 --cmd-mode smooth 则按斜坡过渡）：
  python3 cylinder_test.py --sim --viewer --model 13 --scenario all
  python3 cylinder_test.py --net <网卡名> --model 13 --scenario C9_sudden
  python3 cylinder_test.py --net <网卡名> --model 13 --scenario all --trigger manual --speed-scale 0.8
场景之间机器人原地站立，可以用 W/A/S/D/Z/C/R/L 把它走回起点，空格停，按 Enter 开始下一个场景；q / 遥控器 SELECT 进入阻尼。
"""
from __future__ import annotations

import os

# 必须在 import numpy 之前：BLAS 默认按核数开线程，单次推理会从 0.3 ms 抖到十几～几十 ms，并抢占 DDS 回调线程（真机 lowstate 超时）
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import math
import sys
import time

import numpy as np

from deploy import Teleop, add_teleop_args
from g1_core import Controller, KeyReader, Logger, SafetyStop, YawTurner, add_common_args, make_policy, make_robot, wrap
from response import ResponseMeter, fmt_result


# ============================================================================ 场景定义（与 g1_deploy 相同）
def scenarios():
    return {
        "C9_sudden": {
            "desc": "正常行走，人突然出现在正前方约 1.2 m → 急停",
            "segs": [("cmd", 1.0, (0, 0, 0), "站立"),
                     ("cmd", 3.0, (0.5, 0, 0), "前进 0.5"),
                     ("event", "person_sudden", "人突然出现在正前方", {"ahead": 1.2, "lat": 0.0}),
                     ("cmd", 3.0, (0, 0, 0), "急停")],
        },
        "C6_backoff": {
            "desc": "前进中人迎面走来 → 后退让行",
            "segs": [("cmd", 1.0, (0, 0, 0), "站立"),
                     ("cmd", 3.0, (0.4, 0, 0), "前进 0.4"),
                     ("event", "person_approach", "人迎面走来", {"ahead": 2.0, "lat": 0.0, "vel": (-0.6, 0.0), "move_s": 1.5}),
                     ("cmd", 2.0, (-0.3, 0, 0), "后退 0.3"),
                     ("cmd", 2.0, (0, 0, 0), "站立")],
        },
        "C5_pass": {
            "desc": "前方站着一个人 → 向左横移绕过 → 继续前进 → 回到原线路",
            "segs": [("cmd", 1.0, (0, 0, 0), "站立"),
                     ("cmd", 3.0, (0.4, 0, 0), "前进 0.4"),
                     ("event", "person_ahead", "前方约 1 m 站着一个人", {"ahead": 1.0, "lat": 0.0}),
                     ("cmd", 2.5, (0, 0.3, 0), "左移 0.3"),
                     ("cmd", 4.0, (0.4, 0, 0), "前进越过"),
                     ("event", "person_passed", "已越过", None),
                     ("cmd", 2.5, (0, -0.3, 0), "右移回线路"),
                     ("cmd", 1.5, (0, 0, 0), "站立")],
        },
        "C8_cross": {
            "desc": "人从右侧横穿 → 停下等待 → 人走过后继续",
            "segs": [("cmd", 1.0, (0, 0, 0), "站立"),
                     ("cmd", 3.0, (0.5, 0, 0), "前进 0.5"),
                     ("event", "person_cross", "人从右侧横穿", {"ahead": 1.3, "lat": -1.5, "vel": (0.0, 1.0), "move_s": 3.0}),
                     ("cmd", 3.0, (0, 0, 0), "停下等待"),
                     ("event", "person_gone", "人已走过", None),
                     ("cmd", 2.0, (0.5, 0, 0), "继续前进"),
                     ("cmd", 1.5, (0, 0, 0), "站立")],
        },
        "C3_waiter": {
            "desc": "端盘子的人迎面经过 → 左移让路 → 右转 90° → 等待 → 左转 90° 回正继续走",
            "segs": [("cmd", 1.0, (0, 0, 0), "站立"),
                     ("cmd", 3.0, (0.5, 0, 0), "前进 0.5"),
                     ("event", "person_waiter", "端盘子的人迎面", {"ahead": 2.0, "lat": -0.45, "vel": (-0.6, 0.0), "move_s": 4.0}),
                     ("cmd", 1.4, (0, 0.35, 0), "保持朝向左移让路"),
                     ("turn", -90, "原地右转 90°"),
                     ("cmd", 3.0, (0, 0, 0), "等待"),
                     ("event", "person_gone", "人已走过", None),
                     ("turn", 90, "左转回原方向"),
                     ("cmd", 2.0, (0.5, 0, 0), "继续前进"),
                     ("cmd", 1.5, (0, 0, 0), "站立")],
        },
        "side_pass": {
            "desc": "前方两人之间只有窄缝 → 左转 90° 侧身横移通过 → 右转回正",
            "segs": [("cmd", 1.0, (0, 0, 0), "站立"),
                     ("cmd", 3.0, (0.4, 0, 0), "前进 0.4"),
                     ("event", "narrow_gap", "前方窄缝（两人之间）", {"ahead": 1.4, "lat": 0.55}),
                     ("turn", 90, "左转侧身"),
                     ("cmd", 3.0, (0, -0.3, 0), "侧身横移（沿原前进方向）"),
                     ("turn", -90, "右转回正"),
                     ("cmd", 1.5, (0.4, 0, 0), "前进"),
                     ("cmd", 1.5, (0, 0, 0), "站立")],
        },
    }  # fmt: skip


# ============================================================================ 场景执行
class StraightLine:
    """IMU 偏航闭环保持参考朝向与平移方向（修正量很小，不会被判为一次"切换"）。"""

    def __init__(self, k=2.0, wz_max=0.3):
        self.k, self.wz_max = k, wz_max
        self.yaw = 0.0

    def start(self, yaw):
        self.yaw = wrap(yaw)

    def update(self, command, yaw):
        command = np.asarray(command, dtype=float).copy()
        if not np.any(command[:2]):  # 站立 / 制动不变成原地纠偏转向
            return command
        err = wrap(self.yaw - yaw)
        cy, sy = math.cos(err), math.sin(err)
        vx, vy = command[:2]
        command[:2] = [cy * vx - sy * vy, sy * vx + cy * vy]
        command[2] = float(np.clip(self.k * err, -self.wz_max, self.wz_max))
        return command


class ScenarioRunner:
    def __init__(self, a, pol, names, robot, meter: ResponseMeter):
        self.a, self.pol, self.robot, self.meter = a, pol, robot, meter
        self.all = scenarios()
        self.queue = list(names)
        self.tele = Teleop(a)
        self.turner = YawTurner(wz_max=a.turn_wz, tol_deg=a.turn_tol)
        self.line = StraightLine()
        self.mode = "idle"
        self.idle_t0 = 0.0
        self.results: list[dict] = []
        self.cur = None
        self.person = None
        self.min_clear = None
        self._completion_prompted = False

    def _scale(self, c):
        return np.array(c, dtype=float) * np.array([self.a.speed_scale, self.a.speed_scale, 1.0])

    def _start_scenario(self, ctrl, name):
        sc = self.all[name]
        self.cur = {"name": name, "desc": sc["desc"], "segs": sc["segs"], "i": -1, "t0": ctrl.now(), "events": [], "turns": [],
                    "n_res0": len(self.meter.results)}
        self.mode = "run"
        self.line.start(ctrl.st.yaw)
        self.min_clear = None
        ctrl.logger.event(f"scenario_start:{name}", ctrl.now())
        print(f"\n\n========== 场景 {name}：{sc['desc']}  (触发方式: {self.a.trigger}，指令模式: {self.pol.cmd_mode})")
        self._next_seg(ctrl)

    def _next_seg(self, ctrl):
        c = self.cur
        c["i"] += 1
        c["seg_t0"] = ctrl.now()
        if c["i"] >= len(c["segs"]):
            return self._finish_scenario(ctrl)
        seg = c["segs"][c["i"]]
        if seg[0] == "event":
            return self._fire_event(ctrl, seg, auto=True)
        if seg[0] == "turn":
            self.turner.start(ctrl.st.yaw, math.radians(seg[1]), ctrl.now())
            c["turn_seg"] = {"deg": seg[1]}
        label = seg[3] if seg[0] == "cmd" else seg[2]
        if not c.get("event_pending"):
            self.meter.set_label(f"{c['name']}:{label}")
        nxt = c["segs"][c["i"] + 1] if c["i"] + 1 < len(c["segs"]) else None
        print(f"  [{ctrl.now() - c['t0']:5.1f}s] 段: {label}")
        if nxt and nxt[0] == "event" and self.a.trigger == "manual":
            print(f"      ↳ 等待触发「{nxt[2]}」：人到位时按 空格（{self.a.min_pre:.1f}s 预热后有效，最长等 {seg[1] + self.a.max_wait:.0f}s）")

    def _fire_event(self, ctrl, seg, auto, key_wall=None):
        c = self.cur
        _, name, desc, person = seg
        ev = {"name": name, "desc": desc, "t": ctrl.now(), "t_in_scenario_s": round(ctrl.now() - c["t0"], 2),
              "trigger": "auto" if auto else "manual", "trigger_wall": key_wall if key_wall is not None else time.perf_counter(),
              "tick": ctrl.tick}
        c["events"].append(ev)
        c["event_pending"] = ev  # 下一次指令切换归到这个事件
        self.meter.set_label(f"{c['name']}:★{name}")
        ctrl.logger.event(f"event:{name}", ctrl.now(), scenario=c["name"], trigger=ev["trigger"])
        print(f"  [{ctrl.now() - c['t0']:5.1f}s] ★ 事件「{desc}」（{ev['trigger']}）")
        if person is not None and self.robot.is_sim:
            st = ctrl.st
            x, y, yaw = st.truth[3], st.truth[4], st.truth[5]
            cy, sy = math.cos(yaw), math.sin(yaw)
            pos = np.array([x + cy * person["ahead"] - sy * person["lat"], y + sy * person["ahead"] + cy * person["lat"]])
            vb = person.get("vel", (0.0, 0.0))
            vel = np.array([cy * vb[0] - sy * vb[1], sy * vb[0] + cy * vb[1]])
            self.person = {"pos": pos, "vel": vel, "move_s": person.get("move_s", 0.0), "t0": ctrl.now()}
        self._next_seg(ctrl)

    def _finish_scenario(self, ctrl):
        c = self.cur
        c["min_clearance_m"] = self.min_clear
        self.results.append(c)
        ctrl.logger.event(f"scenario_end:{c['name']}", ctrl.now())
        print(f"  [{ctrl.now() - c['t0']:5.1f}s] 场景结束")
        self.cur = None
        self.mode = "idle"
        self.idle_t0 = ctrl.now()
        self.meter.set_label("间歇")
        if self.robot.is_sim:
            self.robot.hide_person()
            self.person = None
        if self.queue:
            print(f"\n间歇：可用 W/A/S/D/Z/C/R/L 把机器人走回起点，空格停，按 Enter 开始下一个场景「{self.queue[0]}」；q 进入阻尼")
        return None

    def _update_person(self, ctrl):
        if self.person is None or not self.robot.is_sim:
            return
        p = self.person
        dt = min(ctrl.now() - p["t0"], p["move_s"])
        pos = p["pos"] + p["vel"] * dt
        self.robot.d.mocap_pos[0] = [pos[0], pos[1], 0.0]
        tr = ctrl.st.truth
        clear = float(np.hypot(pos[0] - tr[3], pos[1] - tr[4]) - 0.25 - 0.20)  # 人半径 0.25，机器人半宽约 0.20
        self.min_clear = clear if self.min_clear is None else min(self.min_clear, clear)

    def on_switch(self, ctrl):
        """策略本拍判定了一次切换：如果有待归属的事件，记下软件延迟。"""
        c = self.cur
        if c is not None and c.get("event_pending") is not None:
            ev = c.pop("event_pending")
            ev["switch_tick"] = ctrl.tick
            ev["t_sw_ms"] = round((ctrl.send_wall - ev["trigger_wall"]) * 1e3, 2)
            ev["n_result"] = len(self.meter.results) + (1 if self.meter.win is not None else 0)

    def __call__(self, ctrl: Controller, st):
        t = ctrl.now()
        if self.mode == "idle":
            if not self.queue:
                if self.robot.is_sim and ctrl.fast:
                    return None
                if not self._completion_prompted:
                    print("\n[done] 全部场景完成，继续保持策略站立。按 Enter 进入阻尼模式；q / 遥控器 SELECT 立即阻尼。", flush=True)
                    self._completion_prompted = True
                return None if ctrl.key_pressed("\n", "\r") else np.zeros(3)
            go = ctrl.key_pressed("\n", "\r") or ctrl.remote_pressed("start")
            if self.a.auto_next and t - self.idle_t0 >= self.a.auto_next:
                go = True
            if go and np.linalg.norm(self.pol.cmd) < 1e-3 and np.linalg.norm(self.tele.target) < 1e-3:
                return self._start_and_cmd(ctrl, self.queue.pop(0))
            if go:
                print("\n  机器人还在动，先按空格停稳再按 Enter")
            return self.tele(ctrl, st)
        return self._run_tick(ctrl, st)

    def _start_and_cmd(self, ctrl, name):
        self._start_scenario(ctrl, name)
        return self._seg_cmd(ctrl)

    def _seg_cmd(self, ctrl):
        if self.cur is None:
            return np.zeros(3)
        seg = self.cur["segs"][self.cur["i"]]
        if seg[0] == "cmd":
            return self.line.update(self._scale(seg[2]), ctrl.st.yaw)
        wz, done, res = self.turner.update(ctrl.st.yaw, ctrl.now())
        if done:
            res.update(self.cur.pop("turn_seg"))
            self.cur["turns"].append(res)
            if res["timeout"] or abs(res["err_deg"]) > self.a.turn_tol:
                ctrl.logger.event("turn_failed", ctrl.now(), **res)
                raise SafetyStop(f"{res['delta_deg']:+.0f}° 转身未到位：误差 {res['err_deg']:+.1f}°，停止测试")
            print(f"      转身完成：目标 {res['delta_deg']:+.0f}° 实际 {res['turned_deg']:+.1f}° 用时 {res['time_s']:.2f}s")
            self.line.start(self.turner.goal)
            self._next_seg(ctrl)
            return self._seg_cmd(ctrl)
        return np.array([0.0, 0.0, wz])

    def _run_tick(self, ctrl, st):
        c = self.cur
        self._update_person(ctrl)
        if ctrl.key_pressed("x") or (ctrl.key_pressed(" ") and self.a.trigger == "auto"):
            print("\n  [abort] 中止当前场景，原地站立")
            ctrl.logger.event("scenario_abort", ctrl.now(), scenario=c["name"])
            c["aborted"] = True
            c["i"] = len(c["segs"]) - 1
            self._next_seg(ctrl)
            return np.zeros(3)
        seg = c["segs"][c["i"]]
        el = ctrl.now() - c["seg_t0"]
        nxt = c["segs"][c["i"] + 1] if c["i"] + 1 < len(c["segs"]) else None
        if seg[0] == "cmd":
            if nxt and nxt[0] == "event" and self.a.trigger == "manual":
                if ctrl.key_pressed(" "):
                    if el >= self.a.min_pre:
                        c["i"] += 1
                        self._fire_event(ctrl, nxt, auto=False, key_wall=ctrl.keys.key_time.get(" "))
                        return self._seg_cmd(ctrl)
                    print(f"\n  （预热不足 {self.a.min_pre:.1f}s，忽略这次空格）")
                if el >= seg[1] + self.a.max_wait:
                    print("\n  [manual] 等待超时，自动触发")
                    c["i"] += 1
                    self._fire_event(ctrl, nxt, auto=True)
                    c["events"][-1]["trigger"] = "timeout-auto"
                    return self._seg_cmd(ctrl)
            elif el >= seg[1] - 1e-9:
                self._next_seg(ctrl)
        return self._seg_cmd(ctrl)


# ============================================================================ 汇总
def build_report(runner: ScenarioRunner, meter: ResponseMeter):
    res = meter.results
    rep = []
    for sc in runner.results:
        r = {"scenario": sc["name"], "desc": sc["desc"], "aborted": sc.get("aborted", False), "turns": sc["turns"],
             "min_clearance_m": None if sc.get("min_clearance_m") is None else round(sc["min_clearance_m"], 3), "events": []}
        for ev in sc["events"]:
            e = {k: ev[k] for k in ("name", "desc", "trigger", "t_in_scenario_s") if k in ev}
            e["t_sw_ms"] = ev.get("t_sw_ms")
            k = ev.get("n_result")
            if k is not None and 0 <= k < len(res):
                m = res[k]
                e.update({kk: m[kk] for kk in m if kk not in ("label",)})
            else:
                e["note"] = "事件后没有发生指令切换（新旧指令相同）"
            r["events"].append(e)
        rep.append(r)
    return rep


def print_report(rep):
    f = lambda v, d=2: "  —  " if v is None else f"{v:.{d}f}"  # noqa: E731
    print("\n\n================= 圆柱场景：切换与响应时间 =================")
    print(f"{'场景':12s} {'事件':16s} {'触发':8s} {'事件时刻s':>9s} {'软件延迟ms':>10s} {'c_prev -> c_new':41s} {'响应s':>6s} {'制动s/m':>11s}")
    for r in rep:
        for e in r["events"]:
            v3 = lambda c: "(" + " ".join(f"{x:+.2f}" for x in c) + ")"  # noqa: E731
            cc = f"{v3(e['c_prev'])} -> {v3(e['c_new'])}" if "c_prev" in e else "—"
            rt = f(e.get("response_time")) if "c_prev" in e else "  —  "
            if e.get("response_time_true", "x") not in ("x", None):
                rt += f"(真{e['response_time_true']:.2f})"
            br = f"{f(e.get('braking_time'))}/{f(e.get('braking_dist'))}" if "braking_time" in e else ""
            print(f"{r['scenario']:12s} {e['name']:16s} {e['trigger']:8s} {e['t_in_scenario_s']:9.2f} {f(e.get('t_sw_ms'), 1):>10s} {cc:41s} {rt:>6s} {br:>11s}")
        extra = []
        if r.get("min_clearance_m") is not None:
            extra.append(f"与人最小净距 {r['min_clearance_m']:.2f} m")
        for tr in r["turns"]:
            extra.append(f"转身 {tr['deg']:+d}°→{tr['turned_deg']:+.1f}° {tr['time_s']:.2f}s")
        if r["aborted"]:
            extra.append("已中止")
        if extra:
            print(f"{'':12s} ↳ " + "；".join(extra))


# ============================================================================ main
def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    add_teleop_args(ap)
    ap.set_defaults(cmd_mode="step")
    ap.add_argument("--scenario", default="all", help=f"场景名，逗号分隔或 all：{','.join(scenarios())}")
    ap.add_argument("--trigger", choices=["auto", "manual"], default="auto", help="事件触发方式")
    ap.add_argument("--speed-scale", type=float, default=1.0, help="场景线速度整体缩放（首次真机建议 0.6–0.8）")
    ap.add_argument("--min-pre", type=float, default=2.5, help="manual：事件前至少稳定行走多久才接受触发（s）")
    ap.add_argument("--max-wait", type=float, default=4.0, help="manual：超过段时长后最多再等多久自动触发（s）")
    ap.add_argument("--auto-next", type=float, default=0.0, help="间歇多少秒后自动开始下一个场景（0 = 按 Enter）")
    ap.add_argument("--list", action="store_true", help="列出场景后退出")
    a = ap.parse_args()

    S = scenarios()
    if a.list:
        for k, v in S.items():
            print(f"{k:12s} {v['desc']}")
        return
    names = list(S) if a.scenario == "all" else [s.strip() for s in a.scenario.split(",")]
    for n in names:
        if n not in S:
            sys.exit(f"未知场景 {n}，可选：{', '.join(S)}")
    if a.sim and a.fast and not a.auto_next:
        a.auto_next = 1.0
    if a.trigger == "manual" and a.fast:
        sys.exit("manual 触发需要实时运行，不能和 --fast 一起用")

    pol = make_policy(a)
    robot = make_robot(a, pol)
    keys = KeyReader(enabled=not (a.sim and a.fast))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = a.log_dir / f"cylinder_{pol.dir.name}_{'sim' if a.sim else 'real'}_{stamp}"
    logger = Logger(out_dir / "log")
    ctrl = Controller(robot, pol, keys, logger, fast=a.fast, tilt_limit_deg=a.tilt_limit,
                      guard_rate=a.guard_rate, guard_yaw=a.guard_yaw, guard_ticks=a.guard_ticks,
                      guard_sat_ticks=a.guard_sat_ticks)
    ctrl.start_tilt = a.start_tilt
    ctrl.pd_limit = a.pd_check
    meter = ResponseMeter(pol, post=a.post, with_truth=a.sim)
    meter.set_label("间歇")
    runner = ScenarioRunner(a, pol, names, robot, meter)

    def on_tick(c: Controller, st):
        if pol.switched:
            runner.on_switch(c)
        r = meter.update(st, pol.switched)
        if r is not None and ":★" in r["label"]:
            print("      " + fmt_result(r), flush=True)

    print(__doc__)
    print(f"[model] {pol.dir.name}  指令模式 {pol.cmd_mode}  待测场景：{', '.join(names)}")
    err = None
    try:
        ctrl.startup(skip_release=a.skip_release)
        print("\n策略已启动，机器人原地站立。按 Enter 开始第一个场景「%s」（或先用 W/A/S/D 调整位置）；q 进入阻尼" % names[0])
        ctrl.run(runner, on_tick=on_tick)
        print("\n[done] 全部场景完成")
    except SafetyStop as e:
        err = str(e)
        print(f"\n[safe] {e}")
        if "倾斜" in err:
            meter._close(fell=True)
    except KeyboardInterrupt:
        err = "Ctrl+C"
        print("\n[safe] Ctrl+C")
    finally:
        try:
            ctrl.damping()
        finally:
            keys.close()
            import signal

            old_int = signal.signal(signal.SIGINT, signal.SIG_IGN)  # 保存期间忽略 Ctrl+C
            try:
                print("\n[log] 正在保存日志（几秒，期间 Ctrl+C 无效）…", flush=True)
                logger.save()
            finally:
                signal.signal(signal.SIGINT, old_int)
    meter._close()
    if runner.cur is not None:
        runner.cur["aborted"] = True
        runner.cur["min_clearance_m"] = runner.min_clear
        runner.results.append(runner.cur)
    rep = build_report(runner, meter)
    print_report(rep)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"model": pol.dir.name, "backend": "sim" if a.sim else "real", "cmd_mode": pol.cmd_mode, "trigger": a.trigger,
            "speed_scale": a.speed_scale, "stopped_by": err, "time": stamp}
    (out_dir / "results.json").write_text(json.dumps({"meta": meta, "scenarios": rep, "all_switches": meter.results},
                                                     indent=1, ensure_ascii=False, default=float))
    print(f"\n结果：{out_dir / 'results.json'}")
    if robot.is_sim and getattr(robot, "viewer", None) is not None:
        robot.viewer.close()


if __name__ == "__main__":
    main()
