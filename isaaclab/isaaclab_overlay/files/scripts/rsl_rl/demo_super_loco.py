"""super_loco demo recording + drift evaluation (Isaac Lab).

modes
  walk      ordinary walking demo (fwd / back / lateral / turns / stops), rendered to mp4
  cylinder  cylinder scene demo: static cylinders placed along the *nominal* path of a scripted command chain
            (wide frontal gap -> turn + sideways narrow gap -> stop + back off -> waiter-style side step -> pass).
            The policy is blind (tracks vx, vy, wz only), so clearance depends purely on tracking / drift.
  drift     many envs, no rendering: backward and lateral walking (from standing and switched from forward walking),
            measures heading drift, cross-track drift and along-track tracking error.

Commands are driven exactly like eval_super_loco.py (source = SRC_STEP, preview off, transition inputs set on switch).
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Unitree-G1-SuperLoco-13")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--mode", choices=["walk", "cylinder", "drift"], required=True)
parser.add_argument("--out", required=True, help="mp4 path (walk/cylinder) or json path (drift)")
parser.add_argument("--fps", type=int, default=25)
parser.add_argument("--res", type=int, nargs=2, default=(1280, 720))
parser.add_argument("--envs_per_case", type=int, default=32)
parser.add_argument("--drift_seconds", type=float, default=10.0)
parser.add_argument("--heading_hold", action="store_true", help="demo: outer heading loop wz += k*(nominal yaw - yaw), like a nav layer")
parser.add_argument("--no_dr", action="store_true", help="disable per-episode IMU mounting bias (and print the remaining events)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import json  # noqa: E402
import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import rsl_rl.runners.on_policy_runner as _opr  # noqa: E402
import unitree_rl_lab.tasks  # noqa: E402, F401
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse, yaw_quat  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from unitree_rl_lab.tasks.locomotion.super_loco.commands import SRC_STEP  # noqa: E402
from unitree_rl_lab.tasks.locomotion.super_loco.learning import SuperLocoActorCritic, SuperLocoPPO, SuperLocoVecEnvWrapper  # noqa: E402

_opr.SuperLocoActorCritic = SuperLocoActorCritic
_opr.SuperLocoPPO = SuperLocoPPO
DT = 0.02

# ------------------------------------------------------------------ command chains: (vx, vy, wz, seconds, label)
H = math.pi / 2
WALK = [
    (0.0, 0.0, 0.0, 1.5, "stand"),
    (0.6, 0.0, 0.0, 4.0, "forward 0.6"),
    (1.0, 0.0, 0.0, 3.0, "forward 1.0"),
    (0.0, 0.0, 0.0, 1.5, "stop"),
    (-0.5, 0.0, 0.0, 4.0, "backward 0.5"),
    (0.0, 0.0, 0.0, 1.0, "stop"),
    (0.0, 0.35, 0.0, 4.0, "left 0.35"),
    (0.0, -0.35, 0.0, 4.0, "right 0.35"),
    (0.0, 0.0, 1.0, H / 1.0 * 2, "turn left 180"),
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


def nominal(chain):
    """ideal integration of the chain (turn first, then translate). returns per-step (x, y, yaw), seg idx."""
    x = y = yaw = 0.0
    v = np.zeros(3)  # first-order velocity lag (tau 0.35 s) ~ the policy's response; drift is still on the policy
    out, seg = [], []
    for i, (vx, vy, wz, t, _) in enumerate(chain):
        for _ in range(int(round(t / DT))):
            v += (np.array([vx, vy, wz]) - v) * DT / 0.35
            yaw += v[2] * DT
            x += (math.cos(yaw) * v[0] - math.sin(yaw) * v[1]) * DT
            y += (math.sin(yaw) * v[0] + math.cos(yaw) * v[1]) * DT
            out.append((x, y, yaw))
            seg.append(i)
    return np.array(out), np.array(seg)


def cylinder_layout():
    P, seg = nominal(CYL)

    def mid(i):
        k = np.nonzero(seg == i)[0]
        return P[k[len(k) // 2]], P[k[0]], P[k[-1]]

    cyl = []  # (x, y, r)
    # C1 wide frontal gap: 0.75 m surface-to-surface, robot walks along +x
    p, _, _ = mid(1)
    r = 0.22
    for s in (-1, 1):
        cyl.append((p[0], p[1] + s * (0.75 / 2 + r), r))
    # C2 narrow gap traversed sideways (travel along world +x, body depth across y): 0.55 m gap, two pairs = short corridor
    _, a, b = mid(4)
    r = 0.20
    for f in (0.3, 0.7):
        cx = a[0] + f * (b[0] - a[0])
        for s in (-1, 1):
            cyl.append((cx, a[1] + s * (0.60 / 2 + r), r))
    # C6 obstacle ahead of the stop point (0.55 m in front of the pelvis)
    _, _, e = mid(7)
    r = 0.26
    obst = (e[0] + 0.55 + r, e[1], r)
    cyl.append(obst)
    # C5: a second person ahead on the passing lane -> reason to go back to the route
    _, _, e = mid(11)
    cyl.append((e[0] + 1.1, e[1], 0.18))
    return cyl, P


# ------------------------------------------------------------------ env
if args.mode == "drift":
    CASES = []  # (name, pre-command, pre seconds, command)
    for c in [(-0.3, 0, 0), (-0.5, 0, 0), (-0.7, 0, 0), (0, 0.2, 0), (0, 0.4, 0), (0, -0.2, 0), (0, -0.4, 0), (0, 0.55, 0), (0.6, 0, 0)]:
        CASES.append((f"stand->{c}", (0.0, 0.0, 0.0), 2.0, c))
    for c in [(-0.5, 0, 0), (0, 0.4, 0), (0, -0.4, 0), (0.5, 0.3, 0), (-0.4, 0.3, 0)]:
        CASES.append((f"fwd0.6->{c}", (0.6, 0.0, 0.0), 3.0, c))
    E = args.envs_per_case
    N = E * len(CASES)
else:
    N = 1

cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=N)
cfg.events.push_robot = None
cfg.events.wrist_force = None
for name in ("hand_payload", "add_base_mass"):
    if hasattr(cfg.events, name):
        setattr(cfg.events, name, None)
if args.no_dr and hasattr(cfg.events, "imu_bias"):
    cfg.events.imu_bias = None
print("EVENTS", [k for k, v in cfg.events.__dict__.items() if v is not None], flush=True)
cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
cfg.events.reset_base.params["velocity_range"] = {}
cfg.observations.policy.enable_corruption = False
cfg.observations.hist.enable_corruption = False
cfg.actions.arms.mode_probs = {"swing": 1.0, "hold": 0.0, "reach": 0.0}
cfg.actions.arms.mode_time_range = (1e6, 1e6)
cfg.episode_length_s = 1e5
cfg.scene.terrain.terrain_type = "plane"
cfg.scene.terrain.terrain_generator = None
cfg.scene.env_spacing = 4.0
cfg.curriculum = None

cyl = []
if args.mode == "cylinder":
    cyl, NOM = cylinder_layout()
    for i, (x, y, r) in enumerate(cyl):
        setattr(cfg.scene, f"cyl{i}", RigidObjectCfg(
            prim_path=f"/World/cyl{i}",
            spawn=sim_utils.CylinderCfg(
                radius=r, height=1.7,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=50.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.45, 0.15), roughness=0.6),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, 0.85)),
        ))

env = SuperLocoVecEnvWrapper(gym.make(args.task, cfg=cfg, render_mode=None),
                             clip_actions=5.0, cat_cfg={"enabled": False})
u = env.unwrapped
assert abs(u.step_dt - DT) < 1e-6, u.step_dt
dev = u.device
cmd = u.command_manager.get_term("base_velocity")
robot = u.scene["robot"]

agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
agent_cfg.algorithm.tc_buffer_size = 1024
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
runner.load(args.checkpoint)
pol = runner.alg.policy.eval()
cur = torch.zeros(N, 3, device=dev)


def drive(c: torch.Tensor):
    """set the command for this step; on change, set transition inputs like eval_super_loco.py."""
    global cur
    ch = (c - cur).abs().sum(1) > 1e-6
    if ch.any():
        ids = ch.nonzero().flatten()
        cmd.prev_cmd[ids] = cur[ids]
        cmd.t_since[ids] = 0.0
        d = c[ids] - cur[ids]
        cmd.switch_mag[ids] = d[:, :2].norm(dim=1) + 0.5 * d[:, 2].abs()
    cur = c.clone()
    cmd.vel_command_b[:] = c
    cmd.target[:] = c
    cmd.source[:] = SRC_STEP
    cmd.seg_left[:] = 1e9
    cmd.next_ready[:] = True
    cmd.preview_on[:] = False


def yaw_of(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


obs = env.get_observations()

# ================================================================== demo (trajectory only; rendered offline in MuJoCo)
if args.mode in ("walk", "cylinder"):
    chain = WALK if args.mode == "walk" else CYL
    origin = u.scene.env_origins[0]
    rec = {"t": [], "root_pos": [], "root_quat": [], "q": [], "cmd": [], "meas": [], "label": []}
    k, falls = 0, 0
    min_clear = float("inf")
    NOMC, _ = nominal(chain)
    for vx, vy, wz, t, label in chain:
        for _ in range(int(round(t / DT))):
            wz_c = wz
            if args.heading_hold:
                e = NOMC[k, 2] - float(yaw_of(robot.data.root_quat_w[0]))
                e = math.atan2(math.sin(e), math.cos(e))
                wz_c = wz + max(-0.5, min(0.5, 1.0 * e))
            c = torch.tensor([[vx, vy, wz_c]], device=dev)
            drive(c)
            with torch.inference_mode():
                obs, _, dones, _ = env.step(pol.act_inference(obs))
            if dones.any():
                falls += 1
                print(f"WARNING fall/reset at t={k * DT:.2f}s ({label})", flush=True)
            d = robot.data
            p = (d.root_pos_w[0] - origin).cpu().numpy()
            vb = quat_apply_inverse(yaw_quat(d.root_quat_w), d.root_lin_vel_w)[0, :2].cpu().numpy()
            if cyl:  # pelvis-centred footprint radius 0.225 vs cylinder surface (rough clearance)
                for x, y, r in cyl:
                    min_clear = min(min_clear, math.hypot(p[0] - x, p[1] - y) - r - 0.225)
            rec["t"].append(k * DT)
            rec["root_pos"].append(p)
            rec["root_quat"].append(d.root_quat_w[0].cpu().numpy())
            rec["q"].append(d.joint_pos[0].cpu().numpy())
            rec["cmd"].append((vx, vy, wz_c))
            rec["meas"].append((vb[0], vb[1], float(d.root_ang_vel_b[0, 2])))
            rec["label"].append(label)
            k += 1
    np.savez_compressed(args.out, **{kk: np.array(v) for kk, v in rec.items()}, joint_names=np.array(robot.joint_names),
                        cylinders=np.array(cyl if cyl else np.zeros((0, 3))))
    P = np.array(rec["root_pos"])
    yaw = math.atan2(*(lambda q: (2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))(rec["root_quat"][-1]))
    info = {"seconds": k * DT, "falls": falls, "final_xy": P[-1, :2].tolist(), "final_yaw_deg": math.degrees(yaw)}
    if cyl:
        info["min_clearance_m"] = min_clear
        info["nominal_final_xy"] = NOM[-1, :2].tolist()
        info["cylinders"] = cyl
    print("DEMO", json.dumps(info), flush=True)

# ================================================================== drift
else:
    pre = torch.tensor([c[1] for c in CASES], device=dev).repeat_interleave(E, 0)
    post = torch.tensor([c[3] for c in CASES], device=dev, dtype=torch.float).repeat_interleave(E, 0)
    pre_steps = torch.tensor([int(c[2] / DT) for c in CASES], device=dev).repeat_interleave(E, 0)
    # random extra delay inside one gait cycle so the switch phase is randomised
    pre_steps = pre_steps + (torch.rand(N, device=dev) * 0.8 / DT).long()
    T_post = int(args.drift_seconds / DT)
    T = int(pre_steps.max()) + T_post + 1
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    p0 = torch.zeros(N, 2, device=dev)
    yaw0 = torch.zeros(N, device=dev)
    started = torch.zeros(N, dtype=torch.bool, device=dev)
    n_post = torch.zeros(N, device=dev)
    sq_err = torch.zeros(N, 2, device=dev)
    yawrate_sum = torch.zeros(N, device=dev)
    pos_end = torch.zeros(N, 2, device=dev)
    yaw_end = torch.zeros(N, device=dev)
    for k in range(T):
        go = k >= pre_steps
        newly = go & ~started
        d = robot.data
        if newly.any():
            p0[newly] = d.root_pos_w[newly, :2]
            yaw0[newly] = yaw_of(d.root_quat_w[newly])
            started |= newly
        active = started & (k < pre_steps + T_post)
        drive(torch.where(go.unsqueeze(1), post, pre))
        with torch.inference_mode():
            obs, _, dones, _ = env.step(pol.act_inference(obs))
        alive &= ~dones.bool()
        d = robot.data
        vb = quat_apply_inverse(yaw_quat(d.root_quat_w), d.root_lin_vel_w)[:, :2]
        settled = active & (k - pre_steps >= int(1.0 / DT))  # skip the first 1 s (transition) for tracking error
        sq_err += settled.unsqueeze(1) * (vb - post[:, :2]).square()
        yawrate_sum += settled * d.root_ang_vel_b[:, 2]
        n_post += settled
        upd = active
        pos_end[upd] = d.root_pos_w[upd, :2]
        yaw_end[upd] = yaw_of(d.root_quat_w[upd])

    # displacement in the frame of the heading at the switch
    dp = pos_end - p0
    c0, s0 = torch.cos(yaw0), torch.sin(yaw0)
    dx = c0 * dp[:, 0] + s0 * dp[:, 1]
    dy = -s0 * dp[:, 0] + c0 * dp[:, 1]
    dyaw = torch.atan2(torch.sin(yaw_end - yaw0), torch.cos(yaw_end - yaw0))
    Tsec = args.drift_seconds
    res = {}
    for i, (name, _, _, c) in enumerate(CASES):
        m = torch.zeros(N, dtype=torch.bool, device=dev)
        m[i * E:(i + 1) * E] = True
        ok = m & alive
        vx, vy, _ = c
        sp = math.hypot(vx, vy)
        ux, uy = (vx / sp, vy / sp) if sp > 0 else (1.0, 0.0)
        along = ux * dx + uy * dy  # along the commanded direction (initial frame)
        cross = -uy * dx + ux * dy  # left-positive perpendicular
        f = lambda t: (float(t[ok].mean()), float(t[ok].std()), float(t[ok].abs().max())) if ok.any() else None  # noqa: E731
        rmse = (sq_err[ok] / n_post[ok].clamp(min=1).unsqueeze(1)).sqrt()
        res[name] = {
            "cmd": c, "n": int(m.sum()), "fall_rate": float((~alive[m]).float().mean()),
            "expected_dist_m": sp * Tsec,
            "along_m": f(along), "cross_m(mean,std,maxabs)": f(cross),
            "cross_per_m": float((cross[ok] / along[ok].abs().clamp(min=0.05)).mean()) if ok.any() else None,
            "yaw_drift_deg(mean,std,maxabs)": tuple(math.degrees(x) for x in f(dyaw)) if ok.any() else None,
            "yaw_rate_mean_dps": float(torch.rad2deg(yawrate_sum[ok] / n_post[ok].clamp(min=1)).mean()) if ok.any() else None,
            "vel_rmse_x": float(rmse[:, 0].mean()) if ok.any() else None,
            "vel_rmse_y": float(rmse[:, 1].mean()) if ok.any() else None,
        }
        r = res[name]
        print(f"CASE {name:28s} fall={r['fall_rate']:.2f}  along={r['along_m'][0]:+.2f}/{r['expected_dist_m']:.2f}m  "
              f"cross={r['cross_m(mean,std,maxabs)'][0]:+.3f}±{r['cross_m(mean,std,maxabs)'][1]:.3f}m  "
              f"yaw={r['yaw_drift_deg(mean,std,maxabs)'][0]:+.1f}±{r['yaw_drift_deg(mean,std,maxabs)'][1]:.1f}deg  "
              f"rmse vx={r['vel_rmse_x']:.3f} vy={r['vel_rmse_y']:.3f}", flush=True)
    with open(args.out, "w") as fh:
        json.dump({"checkpoint": args.checkpoint, "no_dr": args.no_dr, "seconds": Tsec, "envs_per_case": E, "cases": res}, fh, indent=1)

env.close()
app.close()
