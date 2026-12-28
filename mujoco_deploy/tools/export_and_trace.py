"""在 Isaac Lab（v3 源码，即服务器当前的 super_loco）里导出 super_loco v3 部署所需的一切，并录一段"金标准"轨迹用于对拍。

在服务器上运行（用当前源码，不要设 v2_src 的 PYTHONPATH）：
  python export_and_trace.py --task Unitree-G1-SuperLoco-13 --checkpoint .../v3a_full13/model_2000.pt --out OUT_DIR

输出：
  OUT_DIR/weights.npz      encoder / contact_head / vel_head / actor 全部权重（numpy，键名 = state_dict 键名 '.'->'_'）
  OUT_DIR/robot.json       Isaac 关节顺序、默认姿态、各关节 kp/kd/力矩上限/电枢、动作关节、观测维度
  OUT_DIR/trace.npz        单环境确定性轨迹：每步原始状态 + 环境给出的 policy/hist 观测 + 网络输出动作
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Unitree-G1-SuperLoco-13")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--seconds", type=float, default=36.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import json  # noqa: E402
import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import rsl_rl.runners.on_policy_runner as _opr  # noqa: E402
import unitree_rl_lab.tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import unitree_rl_lab.tasks.locomotion.super_loco as SL  # noqa: E402
from unitree_rl_lab.tasks.locomotion.super_loco.commands import SRC_STEP  # noqa: E402
from unitree_rl_lab.tasks.locomotion.super_loco.learning import SuperLocoActorCritic, SuperLocoPPO, SuperLocoVecEnvWrapper  # noqa: E402

print("[export] super_loco package:", SL.__file__)
assert "v2_src" not in SL.__file__, "v3 权重必须用当前（v3）源码导出，不要设 v2_src 的 PYTHONPATH"
_opr.SuperLocoActorCritic = SuperLocoActorCritic
_opr.SuperLocoPPO = SuperLocoPPO
os.makedirs(args.out, exist_ok=True)

cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=1)
cfg.scene.terrain.terrain_type = "plane"
cfg.scene.terrain.terrain_generator = None
cfg.curriculum = None
cfg.scene.env_spacing = 4.0
cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
cfg.events.reset_base.params["velocity_range"] = {}
for ev in ("push_robot", "wrist_force", "hand_payload", "imu_bias", "add_base_mass", "link_mass", "torso_com", "actuator_gains"):
    if hasattr(cfg.events, ev):
        setattr(cfg.events, ev, None)
cfg.observations.policy.enable_corruption = False
cfg.observations.hist.enable_corruption = False
cfg.actions.arms.mode_probs = {"swing": 1.0, "hold": 0.0, "reach": 0.0}
cfg.actions.arms.mode_time_range = (1e6, 1e6)
cfg.actions.arms.swing_scale_range = (1.0, 1.0)
cfg.actions.arms.pose_offset = 0.0
cfg.actions.JointPositionAction.delay_prob = 0.0
cfg.episode_length_s = 1e5
cfg.commands.base_velocity.imu_yaw_drift = 0.0  # 训练里的 IMU 偏航慢漂（每回合 ±0.01 rad/s）在对拍时关掉：真机的 IMU 自带漂移
cfg.commands.base_velocity.window_push_prob = 0.0
env = SuperLocoVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=5.0, cat_cfg={"enabled": False})
u = env.unwrapped
cmd = u.command_manager.get_term("base_velocity")
robot = u.scene["robot"]

agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
agent_cfg.algorithm.tc_buffer_size = 1024
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
runner.load(args.checkpoint)
pol = runner.alg.policy.eval()

# ------------------------------------------------------------------ weights
sd = pol.state_dict()
keep = {k.replace(".", "_"): v.detach().cpu().numpy() for k, v in sd.items() if k.split(".")[0] in ("encoder", "contact_head", "vel_head", "actor")}
assert any(k.startswith("vel_head") for k in keep), "checkpoint 没有 vel_head：不是 v3 权重"
np.savez(os.path.join(args.out, "weights.npz"), **keep)

# ------------------------------------------------------------------ robot / obs metadata
act_term = u.action_manager.get_term("JointPositionAction")
arm_term = u.action_manager.get_term("arms")
jn = list(robot.data.joint_names)
stiff = robot.data.joint_stiffness[0].cpu().numpy()
damp = robot.data.joint_damping[0].cpu().numpy()
arm = robot.data.joint_armature[0].cpu().numpy()
eff = np.zeros(len(jn))
vel_lim = np.zeros(len(jn))
act_group = [""] * len(jn)
for name, a in robot.actuators.items():
    ids = a.joint_indices
    ids = list(range(len(jn))) if isinstance(ids, slice) else [int(i) for i in ids]
    e = a.effort_limit_sim if hasattr(a, "effort_limit_sim") else a.effort_limit
    v = a.velocity_limit_sim if hasattr(a, "velocity_limit_sim") else a.velocity_limit
    e = e[0].cpu().numpy() if torch.is_tensor(e) else np.full(len(ids), float(e))
    v = v[0].cpu().numpy() if torch.is_tensor(v) else np.full(len(ids), float(v))
    for k, i in enumerate(ids):
        eff[i], vel_lim[i], act_group[i] = e[k], v[k], name
obs_mgr = u.observation_manager
meta = {
    "task": args.task,
    "checkpoint": args.checkpoint,
    "isaac_joint_names": jn,
    "default_joint_pos": robot.data.default_joint_pos[0].cpu().tolist(),
    "stiffness": stiff.tolist(),
    "damping": damp.tolist(),
    "armature": arm.tolist(),
    "effort_limit": eff.tolist(),
    "velocity_limit": vel_lim.tolist(),
    "actuator_group": act_group,
    "action_joint_names": [jn[i] for i in act_term._joint_ids] if not isinstance(act_term._joint_ids, slice) else jn,
    "action_scale": float(act_term.cfg.scale),
    "arm_joint_names": list(arm_term._joint_names),
    "arm_hold_joint_names": [jn[i] for i in arm_term._hold_ids],
    "policy_obs_terms": {k: list(s) for k, s in zip(obs_mgr.active_terms["policy"], obs_mgr.group_obs_term_dim["policy"])},
    "hist_obs_terms": {k: list(s) for k, s in zip(obs_mgr.active_terms["hist"], obs_mgr.group_obs_term_dim["hist"])},
    "policy_history": cfg.observations.policy.history_length,
    "hist_history": cfg.observations.hist.history_length,
    "step_dt": u.step_dt,
    "sim_dt": u.physics_dt,
    "decimation": cfg.decimation,
    "cmd_cfg": {k: getattr(cmd.cfg, k) for k in ("period_max", "period_min", "stand_lin_threshold", "stand_ang_threshold", "settle_lin", "settle_ang", "settle_timeout", "window", "window_min_switch", "preview_time", "head_err_clip", "start_phase", "eps_lin", "eps_lin_rel", "eps_yaw", "eps_yaw_rel", "eps_yaw_lin", "hold")},
    "cmd_limits": {"vx": list(cmd.cfg.limit_ranges.lin_vel_x), "vy": list(cmd.cfg.limit_ranges.lin_vel_y), "wz": list(cmd.cfg.limit_ranges.ang_vel_z)},
    "arm_cfg": {"swing_amplitude": arm_term.cfg.swing_amplitude, "full_swing_speed": arm_term.cfg.full_swing_speed, "swing_scale_range": list(arm_term.cfg.swing_scale_range)},
    "clip_actions": 5.0,
}
with open(os.path.join(args.out, "robot.json"), "w") as f:
    json.dump(meta, f, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o)))
print(meta["policy_obs_terms"], meta["hist_obs_terms"], meta["action_joint_names"], meta["arm_hold_joint_names"])

# ------------------------------------------------------------------ deterministic trace
# (t_switch, command): STEP switches exactly like training / eval_super_loco.py
SCRIPT = [(1.0, (0.6, 0, 0)), (5.0, (1.2, 0, 0)), (8.0, (0, 0, 0)), (10.0, (-0.5, 0, 0)), (14.0, (0, 0.4, 0)),
          (18.0, (0, -0.4, 0)), (22.0, (0.8, 0, -1.0)), (25.0, (0, 0, 1.5)), (27.0, (0.5, 0.3, 0)), (31.0, (0.0, 0.0, 0.0))]  # fmt: skip
dev = u.device
obs = env.get_observations()
T = int(args.seconds / u.step_dt)
rec = {k: [] for k in ("policy", "hist", "action", "q", "dq", "gyro", "proj_g", "quat", "cmd", "prev_cmd", "phase", "standing",
                       "last_action", "q_target", "root_pos", "contact_est", "t_since", "vel_est", "head_err_obs", "psi_ref", "base_lin_vel_b")}
si = 0
for t in range(T):
    tt = t * u.step_dt
    cmd.seg_left[:] = 1e9
    cmd.next_ready[:] = True
    cmd.preview_on[:] = False
    with torch.inference_mode():
        a = pol.act_inference(obs)
        z, cl = pol.encode(obs["hist"])
        ve = pol.vel_head(z)
    d = robot.data
    rec["policy"].append(obs["policy"][0].cpu().numpy())
    rec["hist"].append(obs["hist"][0].cpu().numpy())
    rec["action"].append(a[0].cpu().numpy())
    rec["contact_est"].append(torch.sigmoid(cl)[0].cpu().numpy())
    rec["vel_est"].append(ve[0].cpu().numpy())
    rec["head_err_obs"].append(float(cmd.head_err_obs[0]))
    rec["psi_ref"].append(float(cmd.psi_ref[0]))
    rec["base_lin_vel_b"].append(d.root_lin_vel_b[0].cpu().numpy())
    rec["q"].append(d.joint_pos[0].cpu().numpy())
    rec["dq"].append(d.joint_vel[0].cpu().numpy())
    rec["gyro"].append(d.root_ang_vel_b[0].cpu().numpy())
    rec["proj_g"].append(d.projected_gravity_b[0].cpu().numpy())
    rec["quat"].append(d.root_quat_w[0].cpu().numpy())
    rec["root_pos"].append(d.root_pos_w[0].cpu().numpy())
    rec["cmd"].append(cmd.vel_command_b[0].cpu().numpy().copy())
    rec["prev_cmd"].append(cmd.prev_cmd[0].cpu().numpy().copy())
    rec["phase"].append(float(cmd.phase[0]))
    rec["standing"].append(bool(cmd.standing[0]))
    rec["t_since"].append(float(cmd.t_since[0]))
    rec["last_action"].append(act_term.raw_actions[0].cpu().numpy().copy())
    # switch AFTER recording: obs_k (old command) drives action_k; the env's next compute() sees the new
    # command, exactly like a switch inside TransitionCommand._update_command
    if si < len(SCRIPT) and tt >= SCRIPT[si][0]:
        new = torch.tensor([SCRIPT[si][1]], device=dev, dtype=torch.float)
        old = cmd.vel_command_b.clone()
        cmd.prev_cmd[:] = old
        dv = new - old
        cmd.switch_mag[:] = dv[:, :2].norm(dim=1) + 0.5 * dv[:, 2].abs()
        cmd.t_since[:] = -u.step_dt  # _update_command 先 t_since += dt 再判断：等价于训练里 _switch 把 t_since 置 0
        cmd.vel_command_b[:] = new
        cmd.target[:] = new
        cmd._base[:] = new
        cmd.source[:] = SRC_STEP
        si += 1
    obs, _, dones, _ = env.step(a)
    rec["q_target"].append(d.joint_pos_target[0].cpu().numpy())
    if dones.any():
        print(f"[trace] 环境在 t={tt:.2f}s 复位（摔倒？）")
        break
np.savez(os.path.join(args.out, "trace.npz"), **{k: np.array(v) for k, v in rec.items()}, joint_names=np.array(jn))
rp = np.array(rec["root_pos"])
print(f"[trace] steps={len(rp)} final pos={rp[-1]} min z={rp[:, 2].min():.3f}")
env.close()
app.close()
