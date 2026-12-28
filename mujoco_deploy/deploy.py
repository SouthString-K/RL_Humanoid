#!/usr/bin/env python3
"""super_loco v3 键盘遥控部署（真机 / MuJoCo 共用）。

按键（终端里直接按，不用回车）：
  W 前进   S 后退   A 左移   D 右移        同方向再按一次 +step（直到上限），换方向从基础速度开始
  Z 左转   C 右转                          原地 / 行进中叠加角速度，再按一次 +0.5 rad/s
  R / L    原地右 / 左转 90°（IMU 偏航闭环）
  空格     停（smooth 模式下按斜坡减速；step 模式下阶跃到 0 = 训练里的"急停"）
  X        立即停（不论模式，指令阶跃到 0）
  H        开 / 关路线航向保持（g1_core.HeadingHold：参考航向按 wz 指令 / R、L 转身积分，走直线时用 IMU 偏航闭环纠回，跨段不丢）
  Q Q      连按两次（1.5 s 内）结束遥控 -> 策略保持站立（方向键无效）；之后 Enter 进入阻尼，G 恢复遥控
每次指令切换自动记录切换时刻和响应时间（停止另记制动时间/距离），终端实时打印，结束时汇总并存进 *.response.json。
  遥控器 SELECT / Ctrl+C：立即进入阻尼（急停）

仿真：python3 deploy.py --sim --viewer --model 13
真机：python3 deploy.py --net <网卡名> --model 13
"""
from __future__ import annotations

import os

# 必须在 import numpy 之前：BLAS 默认按核数开线程，单次推理会从 0.3 ms 抖到十几～几十 ms，并抢占 DDS 回调线程（真机 lowstate 超时）
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import math
import shutil
import sys
import time

import numpy as np

from g1_core import Controller, HeadingHold, KeyReader, Logger, SafetyStop, YawTurner, add_common_args, make_policy, make_robot, wrap
from response import ResponseMeter, fmt_result, summary_text


class Teleop:
    def __init__(self, a):
        self.a = a
        self.target = np.zeros(3)
        self.turner = YawTurner(wz_max=a.turn_wz, tol_deg=a.turn_tol)
        self.script = self._parse_script(a.key_script)
        self.turn_results = []
        self.last_print = -1.0
        self.finished = False
        self.q_armed = None
        self.hint_t = -1.0
        self.hold = a.heading_hold
        self.holder = HeadingHold(a.hold_k, a.hold_max)

    @staticmethod
    def _parse_script(s):
        out = []
        for item in filter(None, (s or "").split(",")):
            t, k = item.split(":")
            out.append((float(t), {"space": " ", "enter": "\n"}.get(k.strip().lower(), k.strip())))
        return sorted(out)

    def _bump(self, i, sign, base, cap):
        cur = self.target[i]
        v = min(abs(cur) + self.a.step, cap) if cur * sign > 1e-6 else base
        keep_wz = self.target[2] if i < 2 else 0.0
        self.target[:] = 0.0
        self.target[i] = sign * v
        if i < 2:
            self.target[2] = keep_wz if self.a.keep_turn else 0.0

    def handle_key(self, k, ctrl):
        a = self.a
        k = k.lower()
        if k in "wasdzc" and self.turner.active:
            self.turner.active = False
            print("\n[turn] 被方向键打断")
        if k == "w":
            self._bump(0, +1, a.vx, a.vx_max)
        elif k == "s":
            self._bump(0, -1, a.vx_back, a.vx_back_max)
        elif k == "a":
            self._bump(1, +1, a.vy, a.vy_max)
        elif k == "d":
            self._bump(1, -1, a.vy, a.vy_max)
        elif k in ("z", "c"):
            sign = 1.0 if k == "z" else -1.0
            cur = self.target[2]
            self.target[2] = sign * (min(abs(cur) + 0.5, a.wz_max) if cur * sign > 1e-6 else a.wz)
        elif k in ("r", "l"):
            delta = -math.pi / 2 if k == "r" else math.pi / 2
            self.target[:] = 0.0
            self.turner.start(ctrl.st.yaw, delta, ctrl.now())
            self.holder.add_turn(delta)
            ctrl.logger.event(f"turn_{'right' if k == 'r' else 'left'}_90", ctrl.now(), yaw0=ctrl.st.yaw)
            print(f"\n[turn] 开始{'右' if k == 'r' else '左'}转 90°，起始偏航 {math.degrees(ctrl.st.yaw):.1f}°")
        elif k == " ":
            self.target[:] = 0.0
            self.turner.active = False
        elif k == "x":
            self.target[:] = 0.0
            self.turner.active = False
            ctrl.pol.force_stop()  # 绕过斜坡，立即为 0（记一次切换）
        elif k == "h":
            self.hold = not self.hold
            self.holder.reset()
            print(f"\n[hold] 航向保持 {'开' if self.hold else '关'}")
        else:
            return
        ctrl.logger.event(f"key_{k if k != ' ' else 'space'}", ctrl.now(), target=self.target.tolist())

    def __call__(self, ctrl: Controller, st):
        t = ctrl.now()
        while self.script and self.script[0][0] <= t:
            ctrl.keys.push(self.script.pop(0)[1])
            ctrl.pending_keys += ctrl.keys.get_all()
        if self.finished:
            return self._finished_tick(ctrl, t)
        if "q" in ctrl.pending_keys:
            # Q 紧挨着 W：一次误碰就会结束遥控（17:55 真机就是这样）。要求 1.5 s 内连按两次才结束；仿真快速回归仍是一次。
            if (ctrl.robot.is_sim and ctrl.fast) or (self.q_armed is not None and t - self.q_armed <= 1.5):
                return self._finish(ctrl, "q")
            self.q_armed = t
            ctrl.pending_keys = [k for k in ctrl.pending_keys if k != "q"]
            print("\n[q] 再按一次 Q（1.5 s 内）才会结束遥控；其他键照常生效", flush=True)
        elif self.q_armed is not None and t - self.q_armed > 1.5:
            self.q_armed = None
        for k in ctrl.pending_keys:
            self.handle_key(k, ctrl)
        out = self.target.copy()
        if self.turner.active:
            wz, done, res = self.turner.update(st.yaw, t)
            out[2] = wz
            if done:
                self.turn_results.append(res)
                ctrl.logger.event("turn_done", t, **res)
                print(f"\n[turn] 完成：目标 {res['delta_deg']:+.0f}°，实际 {res['turned_deg']:+.1f}°，误差 {res['err_deg']:+.1f}°，用时 {res['time_s']:.2f} s")
        # 路线航向保持（HeadingHold）：转向时参考跟着指令走，走直线时纠回
        if self.hold:
            out = self.holder(out, st.yaw, ctrl.dt, turning=self.turner.active)
        if t - self.last_print >= 0.2:
            self.last_print = t
            p = ctrl.pol
            L = ctrl.logger.rows[-1] if ctrl.logger.rows else None
            ims = L[ctrl.logger.col("infer_ms")] if L is not None else 0
            line = (f"t {t:6.1f}s  cmd {p.cmd[0]:+.2f} {p.cmd[1]:+.2f} {p.cmd[2]:+.2f}  "
                    f"prev {p.prev_cmd[0]:+.2f} {p.prev_cmd[1]:+.2f} {p.prev_cmd[2]:+.2f}  "
                    f"ph {'stop' if p.standing else f'{p.phase:.2f}'}  foot {p.contact_est[0]:.1f}/{p.contact_est[1]:.1f}  "
                    f"tilt {math.degrees(math.acos(max(-1.0, min(1.0, -st.proj_g[2])))):4.1f}  |a| {np.abs(p.last_a).max():3.1f}  "
                    f"yaw {math.degrees(st.yaw):+6.1f}  {ims:.1f}ms{'  HOLD' if self.hold else ''}")
            width = shutil.get_terminal_size((100, 20)).columns - 1
            sys.stdout.write("\r\x1b[2K" + line[:width])  # 单行刷新：先清行，且不超过终端宽度（否则折行后 \r 回不到行首）
            sys.stdout.flush()
        if self.a.duration and t >= self.a.duration:
            return self._finish(ctrl, "duration")
        return out

    def _finished_tick(self, ctrl, t):
        """遥控已结束、策略保持站立：方向键无效。Enter = 阻尼并退出，G = 恢复遥控。状态行持续刷新（不再像"卡住"）。"""
        if ctrl.key_pressed("\n", "\r"):
            return None
        if ctrl.key_pressed("g"):
            self.finished = False
            ctrl.logger.event("teleop_resumed", t)
            print("\n[resume] 恢复遥控（W/A/S/D/Z/C/R/L 可用）", flush=True)
            return np.zeros(3)
        if any(k.lower() in "wasdzcrlxh " for k in ctrl.pending_keys) and t - self.hint_t > 1.0:
            self.hint_t = t
            print("\n[!] 遥控已结束（之前按了两次 Q），方向键无效：按 G 恢复遥控，Enter 进入阻尼，SELECT / Ctrl+C 立即阻尼", flush=True)
        if t - self.last_print >= 1.0:
            self.last_print = t
            line = f"t {t:6.1f}s  【已结束遥控 · 策略保持站立】 G = 恢复遥控   Enter = 阻尼并退出   SELECT / Ctrl+C = 立即阻尼"
            width = shutil.get_terminal_size((100, 20)).columns - 1
            sys.stdout.write("\r\x1b[2K" + line[:width])
            sys.stdout.flush()
        return np.zeros(3)

    def _finish(self, ctrl, reason):
        if ctrl.robot.is_sim and ctrl.fast:
            return None
        self.finished = True
        self.target[:] = 0.0
        self.turner.active = False
        ctrl.logger.event("teleop_finished_standing", ctrl.now(), reason=reason)
        print("\n[done] 遥控结束，保持策略站立（方向键无效）。按 G 恢复遥控；按 Enter 进入阻尼模式；遥控器 SELECT / Ctrl+C 立即阻尼。", flush=True)
        return np.zeros(3)


def add_teleop_args(ap):
    ap.add_argument("--vx", type=float, default=0.4, help="W 第一次按下的前进速度 m/s")
    ap.add_argument("--vx-max", type=float, default=1.0, help="前进上限（训练 1.5；真机首测建议 ≤1.0）")
    ap.add_argument("--vx-back", type=float, default=0.3, help="S 后退速度")
    ap.add_argument("--vx-back-max", type=float, default=0.6, help="后退上限（训练 0.8）")
    ap.add_argument("--vy", type=float, default=0.3, help="A/D 横移速度")
    ap.add_argument("--vy-max", type=float, default=0.5, help="横移上限（训练 0.6）")
    ap.add_argument("--wz", type=float, default=0.5, help="Z/C 第一次按下的角速度 rad/s")
    ap.add_argument("--wz-max", type=float, default=1.5, help="Z/C 角速度上限（训练 2.0）")
    ap.add_argument("--keep-turn", action="store_true", help="按 W/A/S/D 时保留当前 Z/C 角速度（行进中转向）")
    ap.add_argument("--step", type=float, default=0.1, help="重复按同一方向键的增量")
    ap.add_argument("--turn-wz", type=float, default=1.0, help="R/L 转身最大角速度 rad/s")
    ap.add_argument("--turn-tol", type=float, default=3.0, help="转身到位容差（度）")
    ap.add_argument("--heading-hold", action="store_true", help="启动即打开航向保持（H 切换）")
    ap.add_argument("--hold-k", type=float, default=1.0, help="航向保持增益 (rad/s)/rad")
    ap.add_argument("--hold-max", type=float, default=0.5, help="航向保持最大修正角速度 rad/s")
    ap.add_argument("--post", type=float, default=3.0, help="每次指令切换后的响应观察窗口 s（同 Isaac 评测）")
    ap.add_argument("--no-response", action="store_true", help="不做响应测量（不加载运动学模型）")
    ap.add_argument("--duration", type=float, default=0.0, help="多少秒后结束遥控并保持站立（0 = 不限）")
    ap.add_argument("--key-script", default="", help="脚本化按键，如 '1:w,4:space,6:r,11:l,16:q'（秒:键）")
    return ap


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    add_teleop_args(ap)
    a = ap.parse_args()
    pol = make_policy(a)
    robot = make_robot(a, pol)
    keys = KeyReader(enabled=not a.key_script or not (a.sim and a.fast))
    logger = Logger(a.log_dir / f"teleop_{pol.dir.name}_{'sim' if a.sim else 'real'}_{time.strftime('%Y%m%d_%H%M%S')}")
    ctrl = Controller(robot, pol, keys, logger, fast=a.fast, tilt_limit_deg=a.tilt_limit,
                      guard_rate=a.guard_rate, guard_yaw=a.guard_yaw, guard_ticks=a.guard_ticks,
                      guard_sat_ticks=a.guard_sat_ticks)
    ctrl.start_tilt = a.start_tilt
    ctrl.pd_limit = a.pd_check
    tele = Teleop(a)
    meter = ResponseMeter(pol, post=a.post, with_truth=a.sim) if not a.no_response else None

    def on_tick(c, st):
        if meter is None:
            return
        r = meter.update(st, pol.switched)
        if r is not None:
            print("\n" + fmt_result(r), flush=True)

    print(__doc__)
    print(f"[model] {pol.dir.name}  动作维度 {pol.nA}  指令模式 {pol.cmd_mode}  手臂摆动系数 {pol.swing_scale}")
    try:
        ctrl.startup(skip_release=a.skip_release)
        ctrl.run(tele, on_tick=on_tick, quit_on_q=False)
        print("\n[done] 运行结束")
    except SafetyStop as e:
        print(f"\n[safe] {e}")
        if meter is not None and "倾斜" in str(e):
            r = meter._close(fell=True)
            if r is not None:
                print(fmt_result(r))
    except KeyboardInterrupt:
        print("\n[safe] Ctrl+C")
    except Exception as e:
        print(f"\n[error] {type(e).__name__}: {e}")
        raise
    finally:
        try:
            ctrl.damping()
        finally:
            keys.close()
            import signal

            old_int = signal.signal(signal.SIGINT, signal.SIG_IGN)  # 保存期间忽略 Ctrl+C（之前三次真机日志因此丢了 events / response）
            try:
                print("\n[log] 正在保存日志（几秒，期间 Ctrl+C 无效）…", flush=True)
                if meter is not None:
                    meter._close()
                    if meter.results and logger.path is not None:
                        out = logger.path.with_suffix(".response.json")
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_text(__import__("json").dumps(meter.results, indent=1, ensure_ascii=False))
                        print("\n========== 状态切换与响应时间 ==========\n" + summary_text(meter.results))
                        print(f"[out] 每次切换的记录：{out}")
                logger.save()
            finally:
                signal.signal(signal.SIGINT, old_int)
            for r in tele.turn_results:
                print(f"  转身 {r['delta_deg']:+.0f}° → 实际 {r['turned_deg']:+.1f}°, 误差 {r['err_deg']:+.1f}°, {r['time_s']:.2f}s")
            if robot.is_sim and getattr(robot, "viewer", None) is not None:
                robot.viewer.close()


if __name__ == "__main__":
    main()
