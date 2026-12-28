"""super_loco 运动转换测试矩阵（研究方案 6.1 / 6.2）。

行 = 当前运动状态，列 = 目标指令（方案 6.2 表 + 加难的行 / 列：极速 1.5 m/s、后退、折返、2 rad/s 急转）：
              停止        前进          后退        左移            右转(1 rad/s)   急转(2 rad/s)
  静止        —          启动          后退启动    原地侧移        原地转向        原地急转
  前进        急停        加速          折返        前进转侧移      转向            急转
  高速前进    紧急制动    维持          高速折返    高速侧闪        高速转向        高速急转
  极速前进    极速制动    维持          极速折返    极速侧闪        极速转向        极速急转
  后退        后退制动    反向前进      维持        后退转侧移      后退转向        后退急转
  左移        侧移制动    侧移转前进    侧移转后退  维持            侧移转向        侧移急转
  右移        侧移制动    侧移转前进    侧移转后退  反向侧移        侧移转向        侧移急转

每个格子 E 个环境：先按行指令运动 SETTLE 秒，再加 0 到一个步态周期的随机延时后切换（切换时刻相对步态相位随机化），
切换后观察 POST 秒。确定性策略，无推力 / 手腕外力，手臂随步态摆动。

指标（方案 6.1；eps 带、保持时间、窗口 T_w 与训练标签完全一致，速度为 0.2 s 滑动平均、yaw 坐标系）：
  success        T_w 内进入并保持 eps 带，且未跌倒、未严重滑移（= Transition Critic 的标签定义）
  response_time  进入并保持 eps 带的时刻（只统计进入的环境）
  braking_dist   目标为停止：从切换到速度 < 0.1 m/s 的位移；braking_time 为对应时间
  turning_time   目标含转向：航向变化达到 90° 的时间
  lateral_time   目标为左移：横向速度达到目标 90% 的时间；lateral_overshoot = 峰值 / 目标 - 1
  reach_time     目标为前进 / 后退：前向速度达到目标 90% 的时间（启动 / 加速 / 折返）
  fall_rate      切换后跌倒比例；slip_rate：窗口内足端滑移 > 0.3 m/s 的步数比例
  tracking_rmse  切换后最后 1 s 的速度误差 RMS（线速度 m/s；yaw 另列）
  critic         Transition Critic 在切换时刻的预测成功率 / 响应时间 / 风险，与实测对比（ECE、Brier）

用法：
  python scripts/rsl_rl/eval_super_loco.py --task Unitree-G1-SuperLoco-13 --checkpoint <super_loco model.pt> --out DIR
  python scripts/rsl_rl/eval_super_loco.py --task Unitree-G1-SuperLoco-13 --s5b <S5b model_16994.pt> --out DIR   # 基线
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Unitree-G1-SuperLoco-13")
parser.add_argument("--checkpoint", default=None, help="super_loco checkpoint")
parser.add_argument("--s5b", default=None, help="baseline: plain S5b ActorCritic checkpoint (13-dim task only)")
parser.add_argument("--envs_per_cell", type=int, default=48)
parser.add_argument("--out", required=True)
parser.add_argument("--label", default=None)
parser.add_argument("--turn_sweep", action="store_true", help="diagnosis: forward speed x yaw rate grid (turn-while-running frontier)")
parser.add_argument("--drift", action="store_true", help="drift test: constant commands held for 10 s (heading drift / lateral offset)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import rsl_rl.runners.on_policy_runner as _opr  # noqa: E402
import unitree_rl_lab.tasks  # noqa: E402, F401
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse, yaw_quat  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.networks import MLP  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from unitree_rl_lab.tasks.locomotion.super_loco.commands import SRC_STEP  # noqa: E402
from unitree_rl_lab.tasks.locomotion.super_loco.learning import SuperLocoActorCritic, SuperLocoPPO, SuperLocoVecEnvWrapper  # noqa: E402

_opr.SuperLocoActorCritic = SuperLocoActorCritic
_opr.SuperLocoPPO = SuperLocoPPO

ROWS = [
    ("静止", (0.0, 0.0, 0.0)), ("前进", (0.6, 0.0, 0.0)), ("高速前进", (1.2, 0.0, 0.0)), ("极速前进", (1.5, 0.0, 0.0)),
    ("后退", (-0.5, 0.0, 0.0)), ("左移", (0.0, 0.4, 0.0)), ("右移", (0.0, -0.4, 0.0)),
]  # fmt: skip
COLS = ["停止", "前进", "后退", "左移", "右转", "急转"]
TURN_WZ = {"右转": -1.0, "急转": -2.0}
SETTLE, POST = 3.0, 3.0


def target(row: str, rc, col: str):
    if col == "保持":
        return rc
    if col == "停止":
        return (0.0, 0.0, 0.0)
    if col == "前进":
        return {"前进": (1.2, 0.0, 0.0), "高速前进": rc, "极速前进": rc}.get(row, (1.0, 0.0, 0.0))
    if col == "后退":
        return (-0.6, 0.0, 0.0)
    if col == "左移":
        return (0.0, 0.4, 0.0)
    return (rc[0], rc[1], TURN_WZ[col])  # 右转 / 急转：保持当前平移 + 右转


if args.drift:  # long holds from standing: settle 2 s, then measure 10 s
    ROWS = [("fwd0.5", (0.5, 0.0, 0.0)), ("fwd1.0", (1.0, 0.0, 0.0)), ("back0.5", (-0.5, 0.0, 0.0)),
            ("left0.4", (0.0, 0.4, 0.0)), ("right0.4", (0.0, -0.4, 0.0)), ("stand", (0.0, 0.0, 0.0))]  # fmt: skip
    COLS = ["保持"]
    SETTLE, POST = 2.0, 10.0
if args.turn_sweep:  # rows: forward speed; cols: right-turn rate added while keeping the speed
    ROWS = [(f"v{v}", (v, 0.0, 0.0)) for v in (0.6, 1.0, 1.2, 1.5)]
    TURN_WZ = {f"w{w}": -w for w in (1.0, 1.5, 2.0)}
    COLS = list(TURN_WZ)
CELLS = [(r, rc, c, target(r, rc, c)) for r, rc in ROWS for c in COLS if not (r == "静止" and c == "停止")]
E = args.envs_per_cell
N = E * len(CELLS)

cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=N)
cfg.events.push_robot = None
cfg.events.wrist_force = None
cfg.observations.policy.enable_corruption = False
cfg.observations.hist.enable_corruption = False
cfg.actions.arms.mode_probs = {"swing": 1.0, "hold": 0.0, "reach": 0.0}
cfg.actions.arms.mode_time_range = (1e6, 1e6)
cfg.episode_length_s = 1e5
env = SuperLocoVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=5.0, cat_cfg={"enabled": False})
u = env.unwrapped
dev, dt = u.device, u.step_dt
cmd = u.command_manager.get_term("base_velocity")
ccfg = cmd.cfg
robot = u.scene["robot"]

tc = None
if args.checkpoint:
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg.algorithm.tc_buffer_size = 1024  # no Transition Critic training here; the 100k replay buffer would cost ~0.75 GB
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
    try:
        runner.load(args.checkpoint)
    except RuntimeError:  # v2 checkpoint in the v3 env: zero-padded new inputs reproduce v2 exactly
        from unitree_rl_lab.tasks.locomotion.super_loco.learning.warmstart import warmstart_from_v2

        warmstart_from_v2(runner.alg.policy, args.checkpoint, env)
    pol = runner.alg.policy.eval()
    act_fn = pol.act_inference
    tc = pol.tc_predict
else:
    sd = torch.load(args.s5b, map_location=dev, weights_only=False)["model_state_dict"]
    n_in = sd["actor.0.weight"].shape[1]
    mlp = MLP(n_in, sd["actor.6.weight"].shape[0], [512, 256, 128], "elu").to(dev)
    mlp.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("actor.")})
    act_fn = lambda o: mlp(o["policy"][:, :n_in])  # noqa: E731  S5b terms come first in the policy group

rep = lambda xs: torch.tensor(xs, device=dev, dtype=torch.float).repeat_interleave(E, 0)  # noqa: E731
row_cmd = rep([c[1] for c in CELLS])
tgt_cmd = rep([c[3] for c in CELLS])
is_stop = rep([c[2] == "停止" for c in CELLS]).bool()
is_turn = rep([c[2] in TURN_WZ for c in CELLS]).bool()
is_fb = rep([c[2] in ("前进", "后退") for c in CELLS]).bool()
is_left = rep([c[2] == "左移" for c in CELLS]).bool()
period = (ccfg.period_max - (ccfg.period_max - ccfg.period_min) * row_cmd[:, 0].abs().clamp(0, 1))
sw_step = ((SETTLE + torch.rand(N, device=dev) * period) / dt).long()
T = int((SETTLE + ccfg.period_max + POST) / dt) + 1
Tw, hold = ccfg.window, ccfg.hold

z = lambda: torch.zeros(N, device=dev)  # noqa: E731
nan = lambda: torch.full((N,), float("nan"), device=dev)  # noqa: E731
alive = torch.ones(N, dtype=torch.bool, device=dev)
fell_after = torch.zeros(N, dtype=torch.bool, device=dev)
t_resp, brake_t, brake_d, turn_t, lat_t, fb_t = nan(), nan(), nan(), nan(), nan(), nan()
inband, lat_peak, yaw_acc, slip_n, sev_n, win_n = z(), z(), z(), z(), z(), z()
se_lin, se_yaw, se_n = z(), z(), z()
yaw_ss, tilt_max, tilt_over = z(), z(), z()  # steady yaw rate (last 1 s), max tilt / steps with tilt > 0.2 rad in the window
p0 = torch.zeros(N, 2, device=dev)
phase_bin = torch.zeros(N, dtype=torch.long, device=dev)
pred = {k: nan() for k in ("p", "t", "r")}
risk_max = z()
yaw0 = z()

obs = env.get_observations()
for k in range(T):
    before = k < sw_step
    now = k == sw_step
    c = torch.where(before.unsqueeze(1), row_cmd, tgt_cmd)
    if now.any():
        ids = now.nonzero().flatten()
        cmd.prev_cmd[ids] = row_cmd[ids]
        cmd.t_since[ids] = 0.0
        d = tgt_cmd[ids] - row_cmd[ids]
        cmd.switch_mag[ids] = d[:, :2].norm(dim=1) + 0.5 * d[:, 2].abs()
        p0[ids] = robot.data.root_pos_w[ids, :2]
        yaw0[ids] = euler_xyz_from_quat(robot.data.root_quat_w[ids])[2]
        phase_bin[ids] = cmd.phase_bin(ids)
        if tc is not None:
            with torch.inference_mode():
                pp, pt, pr = tc(obs["hist"][ids], row_cmd[ids], tgt_cmd[ids])
            pred["p"][ids], pred["t"][ids], pred["r"][ids] = pp, pt, pr
    # drive the command term directly (no curriculum / scheduling)
    cmd.vel_command_b[:] = c
    cmd.target[:] = c
    cmd.source[:] = SRC_STEP
    cmd.seg_left[:] = 1e9
    cmd.next_ready[:] = True
    cmd.preview_on[:] = False
    with torch.inference_mode():
        a = act_fn(obs)
    obs, _, dones, _ = env.step(a)
    dn = dones.bool()
    fell_after |= dn & alive & ~before
    alive &= ~dn
    after = (~before) & alive
    s = (k - sw_step + 1).float() * dt  # time since the switch, at the end of this step
    v = cmd.v_smooth
    # response (enter + hold eps band)
    ib = cmd.in_band(v, tgt_cmd) & after
    inband = torch.where(ib, inband + dt, torch.zeros_like(inband))
    hit = after & t_resp.isnan() & (inband >= hold - 1e-6) & (s - inband <= Tw)
    t_resp = torch.where(hit, s - inband + dt, t_resp)
    # braking
    sp = v[:, :2].norm(dim=1)
    bh = after & is_stop & brake_t.isnan() & (sp < 0.1)
    brake_t = torch.where(bh, s, brake_t)
    dist = (robot.data.root_pos_w[:, :2] - p0).norm(dim=1)
    brake_d = torch.where(bh, dist, brake_d)
    # turning: heading change 90 deg
    yaw_acc = torch.where(after, yaw_acc + robot.data.root_ang_vel_b[:, 2] * dt, yaw_acc)
    th = after & is_turn & turn_t.isnan() & (yaw_acc.abs() >= math.pi / 2)
    turn_t = torch.where(th, s, turn_t)
    # lateral
    in_win = after & (s <= Tw)
    lh = in_win & is_left & lat_t.isnan() & (v[:, 1] >= 0.9 * tgt_cmd[:, 1])
    lat_t = torch.where(lh, s, lat_t)
    fh = after & is_fb & fb_t.isnan() & (v[:, 0] * tgt_cmd[:, 0].sign() >= 0.9 * tgt_cmd[:, 0].abs())
    fb_t = torch.where(fh, s, fb_t)
    lat_peak = torch.where(in_win & is_left, torch.maximum(lat_peak, v[:, 1]), lat_peak)
    # slip / risk inside the window
    win_n += in_win
    slip_n += in_win & (cmd.cstr[:, 0] > 0.3)
    sev_n += in_win & (cmd.cstr[:, 0] > ccfg.severe_slip)
    b = torch.tensor(ccfg.risk_norm, device=dev)
    risk_max += in_win * (cmd.cstr[:, :4] / b).amax(1).clamp(0, 3)  # window mean, as the training label
    # steady tracking: last 1 s
    last = after & (s >= POST - 1.0)
    d = robot.data
    vy = torch.cat([quat_apply_inverse(yaw_quat(d.root_quat_w), d.root_lin_vel_w)[:, :2], d.root_ang_vel_b[:, 2:3]], 1)
    se_lin += last * (vy[:, :2] - tgt_cmd[:, :2]).square().sum(1)
    se_yaw += last * (vy[:, 2] - tgt_cmd[:, 2]).square()
    yaw_ss += last * vy[:, 2]
    tilt_max = torch.where(in_win, torch.maximum(tilt_max, cmd.cstr[:, 2]), tilt_max)
    tilt_over += in_win & (cmd.cstr[:, 2] > 0.2)
    se_n += last

risk_max = risk_max / win_n.clamp(min=1)
success = (~t_resp.isnan()) & (t_resp <= Tw) & ~fell_after & (sev_n < ccfg.severe_slip_steps)
fmean = lambda x, m: float(x[m & ~x.isnan()].mean()) if (m & ~x.isnan()).any() else None  # noqa: E731
res, grid = {}, {}
for i, (r, rc, col, tg) in enumerate(CELLS):
    m = torch.zeros(N, dtype=torch.bool, device=dev)
    m[i * E : (i + 1) * E] = True
    ok = m & ~fell_after
    cell = {
        "row_cmd": rc, "target": tg,
        "success": float(success[m].float().mean()),
        "fall_rate": float(fell_after[m].float().mean()),
        "response_time": fmean(t_resp, ok),
        "slip_rate": float((slip_n[ok].sum() / win_n[ok].sum().clamp(min=1))) if ok.any() else None,
        "tracking_rmse_lin": float((se_lin[ok] / se_n[ok].clamp(min=1)).sqrt().mean()) if ok.any() else None,
        "tracking_rmse_yaw": float((se_yaw[ok] / se_n[ok].clamp(min=1)).sqrt().mean()) if ok.any() else None,
        "risk_measured": fmean(risk_max, ok),
    }  # fmt: skip
    if col == "停止":
        cell["braking_time"], cell["braking_dist"] = fmean(brake_t, ok), fmean(brake_d, ok)
    if col in ("前进", "后退"):
        cell["reach_time"] = fmean(fb_t, ok)
    if col in TURN_WZ:
        cell["yaw_rate_steady"] = float((yaw_ss[ok] / se_n[ok].clamp(min=1)).mean()) if ok.any() else None
        cell["tilt_max"] = fmean(tilt_max, ok)
        cell["tilt_over_frac"] = float(tilt_over[ok].sum() / win_n[ok].sum().clamp(min=1)) if ok.any() else None
        cell["turning_time_90deg"] = fmean(turn_t, ok)
    if col == "左移":
        cell["lateral_time"] = fmean(lat_t, ok)
        cell["lateral_overshoot"] = fmean(lat_peak / tgt_cmd[:, 1] - 1.0, ok)
    if tc is not None:
        cell["critic_p"], cell["critic_t"], cell["critic_risk"] = fmean(pred["p"], m), fmean(pred["t"], m), fmean(pred["r"], m)
    # success by gait phase at the switch (0-3 quarters, 4 standing)
    cell["success_by_phase"] = {int(pb): float(success[m & (phase_bin == pb)].float().mean()) for pb in phase_bin[m].unique().tolist()}
    res[f"{r}->{col}"] = cell
    grid[(r, col)] = cell

summary = {
    "success": float(success.float().mean()),
    "fall_rate": float(fell_after.float().mean()),
    "response_time": fmean(t_resp, ~fell_after),
}
if tc is not None:
    p, y = pred["p"], success.float()
    summary["critic_brier"] = float(((p - y) ** 2).mean())
    bins = (p * 10).long().clamp(0, 9)
    summary["critic_ece"] = float(sum((bins == i).float().mean() * (p[bins == i].mean() - y[bins == i].mean()).abs() for i in range(10) if (bins == i).any()))
    summary["critic_t_mae"] = fmean((pred["t"] - t_resp).abs(), success)
    summary["critic_risk_mae"] = fmean((pred["r"] - risk_max).abs(), ~fell_after)

os.makedirs(args.out, exist_ok=True)
if args.drift:
    yaw1 = euler_xyz_from_quat(robot.data.root_quat_w)[2]
    dyaw = torch.atan2(torch.sin(yaw1 - yaw0), torch.cos(yaw1 - yaw0))
    disp = robot.data.root_pos_w[:, :2] - p0
    c0, s0 = torch.cos(yaw0), torch.sin(yaw0)
    d_loc = torch.stack([c0 * disp[:, 0] + s0 * disp[:, 1], -s0 * disp[:, 0] + c0 * disp[:, 1]], 1)  # in the initial heading frame
    t_meas = (T - sw_step).float() * dt
    drift = {}
    for i, (r, rc, col, tg) in enumerate(CELLS):
        m = torch.zeros(N, dtype=torch.bool, device=dev)
        m[i * E : (i + 1) * E] = True
        ok = m & ~fell_after
        cv = torch.tensor(rc[:2], device=dev)
        n = cv.norm()
        u = cv / n if n > 0 else torch.tensor([1.0, 0.0], device=dev)
        along = d_loc[ok] @ u
        cross = d_loc[ok] @ torch.stack([-u[1], u[0]])
        drift[r] = {
            "cmd": rc, "fall_rate": float(fell_after[m].float().mean()),
            "heading_drift_deg_abs": float(dyaw[ok].abs().mean() * 57.296), "heading_drift_deg_mean": float(dyaw[ok].mean() * 57.296),
            "cross_offset_m_abs": float(cross.abs().mean()), "cross_offset_m_mean": float(cross.mean()),
            "speed_along": float((along / t_meas[ok]).mean()), "speed_cmd": float(n),
            "pos_drift_m": float(d_loc[ok].norm(dim=1).mean()) if n == 0 else None,
            "seconds": float(t_meas[ok].mean()),
        }  # fmt: skip
        print("DRIFT", r, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in drift[r].items()}, flush=True)
    label = args.label or os.path.basename(args.checkpoint or args.s5b)
    with open(os.path.join(args.out, "drift.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": args.checkpoint or args.s5b, "label": label, "drift": drift}, f, indent=1, ensure_ascii=False)
    env.close()
    app.close()
    raise SystemExit(0)
label = args.label or os.path.basename(args.checkpoint or args.s5b)
with open(os.path.join(args.out, "matrix.json"), "w", encoding="utf-8") as f:
    json.dump({"checkpoint": args.checkpoint or args.s5b, "label": label, "summary": summary, "cells": res}, f, indent=1, ensure_ascii=False)

# ---------------------------------------------------------------- heatmaps
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for fp in ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
    rows, cols = [r for r, _ in ROWS], COLS
    EN = {"静止": "stand", "前进": "forward", "高速前进": "fast fwd", "极速前进": "fwd 1.5", "后退": "backward", "左移": "left", "右移": "right",
          "停止": "stop", "右转": "turn R 1", "急转": "turn R 2"}  # fmt: skip
    panels = [("success", "Transition success", "RdYlGn", (0, 1)), ("response_time", "Response time [s]", "RdYlGn_r", (0, Tw)), ("fall_rate", "Fall rate", "RdYlGn_r", (0, 1))]
    fig, axs = plt.subplots(1, 3, figsize=(20, 6))
    for ax, (key, title, cmap, lim) in zip(axs, panels):
        M = [[(grid.get((r, c), {}).get(key)) for c in cols] for r in rows]
        A = [[float("nan") if x is None else x for x in row] for row in M]
        im = ax.imshow(A, cmap=cmap, vmin=lim[0], vmax=lim[1])
        for i, row in enumerate(M):
            for j, x in enumerate(row):
                ax.text(j, i, "—" if (rows[i], cols[j]) not in grid else ("n/a" if x is None else f"{x:.2f}"), ha="center", va="center", fontsize=10)
        ax.set_xticks(range(len(cols)), [EN.get(c, c) for c in cols])
        ax.set_yticks(range(len(rows)), [EN.get(r, r) for r in rows])
        ax.set_xlabel("target command")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    axs[0].set_ylabel("current motion")
    fig.suptitle(f"{label}   success {summary['success']:.2f}  fall {summary['fall_rate']:.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "matrix.png"), dpi=130)
except Exception as e:  # noqa: BLE001
    print("[eval] heatmap skipped:", e)

for k, v in res.items():
    print("CELL", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ("row_cmd", "target", "success_by_phase")}, flush=True)
print("SUMMARY", summary, flush=True)
env.close()
app.close()
