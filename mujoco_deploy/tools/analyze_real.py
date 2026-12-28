#!/usr/bin/env python3
"""离线分析真机（或仿真）遥控日志：逐拍重放部署策略，重算每次状态切换的响应时间 / 制动时间与距离。

  python3 tools/analyze_real.py logs/teleop_v3a_full13_2000_real_*.csv

为什么能离线重算：日志每拍都有策略的全部输入（关节角 / 速度、IMU 四元数 / 陀螺、重力投影、送进策略的指令 cmd_in），
策略是确定性的（起步相位随机数种子默认 0），把这些原样喂回 SuperLocoV3Policy 就复现真机当时的切换判定和接触估计；
脚本会检查重放出的动作与日志里的动作 a0..a12 是否一致（一致才说明重放可信）。
速度用与真机程序相同的 ResponseMeter（腿部里程计 + IMU 偏航角速度），判定带同训练。
程序中途被 Ctrl+C / 阻尼打断时 deploy.py 不会写 *.response.json，用这个脚本补算。
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g1_core import resolve_model, yaw_of  # noqa: E402
from response import ResponseMeter  # noqa: E402
from sl_policy import SuperLocoV3Policy  # noqa: E402


def classify(cp, cn):
    cp, cn = np.asarray(cp), np.asarray(cn)
    sp, sn = np.linalg.norm(cp[:2]), np.linalg.norm(cn[:2])
    if sn < 0.05 and abs(cn[2]) < 0.1:
        return "制动/停止" if sp > 0.05 or abs(cp[2]) > 0.1 else "停→停"
    if sp < 0.05 and abs(cp[2]) < 0.1:
        if sn < 0.05:
            return "起步-原地转"
        return "起步-前进" if cn[0] > 0.05 and abs(cn[1]) < 0.05 else ("起步-后退" if cn[0] < -0.05 and abs(cn[1]) < 0.05 else "起步-侧移/斜向")
    if sp > 0.05 and sn > 0.05 and float(np.dot(cp[:2], cn[:2])) < 0:
        return "折返"
    if sp > 0.05 and sn > 0.05 and abs(float(np.dot(cp[:2], cn[:2]))) < 0.5 * sp * sn:
        return "换向(前后↔侧移)"
    if abs(cn[2] - cp[2]) >= 0.2 and np.linalg.norm(cn[:2] - cp[:2]) < 0.1:
        return "转向变化"
    return "同向变速"


def analyze(path: Path, model="13", seed=0):
    rows = list(csv.DictReader(open(path)))
    pol = SuperLocoV3Policy(resolve_model(model), cmd_mode=json.loads((path.with_suffix(".events.json")).read_text())[0].get("cmd_mode", "step")
                            if False else "step", seed=seed)
    # 指令模式：从日志判断（smooth 下 cmd 是斜坡，step 下 cmd == cmd_in 限幅后）
    cin = np.array([[float(r[f"cmd_in_{k}"]) for k in ("vx", "vy", "wz")] for r in rows])
    cus = np.array([[float(r[f"cmd_{k}"]) for k in ("vx", "vy", "wz")] for r in rows])
    jump = np.abs(np.diff(cus, axis=0)).max(1)
    mode = "step" if (jump > 0.2).any() else "smooth"
    pol = SuperLocoV3Policy(resolve_model(model), cmd_mode=mode, seed=seed)
    pol.reset()
    meter = ResponseMeter(pol, post=3.0, use_odometry=True)
    nA = pol.nA
    a_err, infer, loop, age, v_sw = [], [], [], [], []
    tilt_max, gyro_rp_max = 0.0, 0.0
    t0 = float(rows[0]["t"])
    for r in rows:
        f = lambda k: float(r[k])  # noqa: E731
        st = SimpleNamespace(q=np.array([f(f"q{i}") for i in range(29)]), dq=np.array([f(f"dq{i}") for i in range(29)]),
                             quat=np.array([f(k) for k in ("qw", "qx", "qy", "qz")]), gyro=np.array([f(k) for k in ("gx", "gy", "gz")]),
                             proj_g=np.array([f(k) for k in ("pgx", "pgy", "pgz")]))
        st.yaw = yaw_of(st.quat)
        target, cmd_used, a15, _ = pol.step(st, np.array([f("cmd_in_vx"), f("cmd_in_vy"), f("cmd_in_wz")]))
        a_err.append(np.abs(a15[:nA] - np.array([f(f"a{i}") for i in range(nA)])).max())
        if pol.switched:
            v_sw.append(meter.v_smooth.copy())
        meter.update(st, pol.switched)
        infer.append(f("infer_ms"))
        loop.append(f("loop_ms"))
        age.append(f("state_age_ms"))
        tilt_max = max(tilt_max, math.degrees(math.acos(max(-1, min(1, -st.proj_g[2])))))
        gyro_rp_max = max(gyro_rp_max, abs(st.gyro[0]), abs(st.gyro[1]))
    meter._close()
    for x, v in zip(meter.results, v_sw):
        x["v_at_switch"] = np.round(v, 2).tolist()  # 切换瞬间腿部里程计 0.2 s 平均速度 [vx, vy, wz]
    res = [x for x in meter.results if np.linalg.norm(np.array(x["c_new"]) - np.array(x["c_prev"])) > 0.05]
    for x in res:
        x["kind"] = classify(x["c_prev"], x["c_new"])
    return {
        "file": path.name, "mode": mode, "duration_s": round(float(rows[-1]["t"]) - t0, 1), "ticks": len(rows),
        "replay_action_max_err": float(np.max(a_err)), "replay_action_p99_err": float(np.percentile(a_err, 99)),
        "infer_ms_median": float(np.median(infer)), "infer_ms_p99": float(np.percentile(infer, 99)),
        "loop_ms_p99": float(np.percentile(loop, 99)), "state_age_ms_max": float(np.max(age)),
        "tilt_max_deg": round(tilt_max, 1), "rollpitch_rate_max": round(gyro_rp_max, 2),
        "final_tilt_deg": round(math.degrees(math.acos(max(-1, min(1, -float(rows[-1]["pgz"]))))), 1),
        "cmd_in_max": np.abs(cin).max(0).round(2).tolist(),
        "switches": res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+", type=Path)
    ap.add_argument("--model", default="13")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    allres = []
    for p in a.csv:
        R = analyze(p, a.model)
        allres.append(R)
        sw = R["switches"]
        ok = [x for x in sw if x.get("response_time") is not None]
        print(f"\n== {R['file']}  模式 {R['mode']}  时长 {R['duration_s']} s  切换 {len(sw)} 次，{len(ok)} 次 1.5 s 内响应"
              f"  重放动作误差 max {R['replay_action_max_err']:.1e}（p99 {R['replay_action_p99_err']:.1e}）")
        print(f"   推理 {R['infer_ms_median']:.1f} ms（p99 {R['infer_ms_p99']:.1f}）  循环 p99 {R['loop_ms_p99']:.1f} ms  lowstate 最大延迟 {R['state_age_ms_max']:.0f} ms"
              f"  最大倾角 {R['tilt_max_deg']}°  roll/pitch 角速度最大 {R['rollpitch_rate_max']} rad/s  结束时倾角 {R['final_tilt_deg']}°  指令最大 |vx,vy,wz| {R['cmd_in_max']}")
        for x in sw:
            rt = x.get("response_time")
            br = f"  制动 {x['braking_time']:.2f} s / {x['braking_dist']:.2f} m" if x.get("braking_time") is not None else ""
            print(f"   {x['t_switch']:7.2f}s  {x['kind']:12s} {tuple(round(v, 2) for v in x['c_prev'])} -> {tuple(round(v, 2) for v in x['c_new'])}"
                  f"  响应 {'未进入' if rt is None else f'{rt:.2f} s'}{br}")
    if a.out:
        a.out.write_text(json.dumps(allres, indent=1, ensure_ascii=False, default=float))
        print(f"[out] {a.out}")


if __name__ == "__main__":
    main()
