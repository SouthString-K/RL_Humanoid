"""对拍：用 Isaac 录下的原始状态驱动部署代码（sl_policy.py，v3），逐拍比较观测、航向参考与动作。

  python tools/verify_against_isaac.py models/v3a_full13_2000

检查四层：
  1) 网络：把 Isaac 的 policy/hist 观测直接喂给 numpy 网络，动作应与 Isaac 的 act_inference 一致（~1e-5），速度估计头同样
  2) 观测：部署代码从原始状态（关节角/速度、陀螺、重力投影、IMU 四元数、指令、相位）自己组出的观测 == Isaac 观测
  3) 航向参考（v3）：部署代码独立维护的 t_since / psi_ref / heading_error == Isaac（不从轨迹注入，全程闭环累积）
  4) 闭环要素：指令切换 -> c_{t-1}/Δc、步态时钟推进 / 冻结 / 起步置相位、手臂摆动目标、腿部目标 == Isaac
"""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g1_core import yaw_of  # noqa: E402
from sl_policy import SuperLocoV3Policy  # noqa: E402

d = Path(sys.argv[1])
T = np.load(d / "trace.npz")
pol = SuperLocoV3Policy(d, cmd_mode="step")
n = len(T["action"])
isaac = list(T["joint_names"])
s2i = np.array([isaac.index(j) for j in pol.JN])  # SDK i -> Isaac index
to_sdk = lambda x: x[..., s2i]  # noqa: E731
rep = {}

# 1) network only
err_net, err_vel = [], []
for k in range(n):
    a, _, v = pol.infer(T["policy"][k].astype(np.float32), T["hist"][k].reshape(-1).astype(np.float32))
    err_net.append(np.abs(a - T["action"][k]).max())
    err_vel.append(np.abs(v - T["vel_est"][k]).max())
rep["net_max_abs_err"] = float(np.max(err_net))
rep["vel_head_max_abs_err"] = float(np.max(err_vel))
rep["vel_head_vs_truth_rmse"] = [float(x) for x in np.sqrt(((T["vel_est"] - T["base_lin_vel_b"]) ** 2).mean(0))]

# 2)-4) full pipeline from raw state; commands replayed from the trace (switch whenever Isaac's c_t changed)
pol.reset(phase0=float(T["phase"][0]))
pol.was_standing = pol.standing = bool(T["standing"][0])
e_pol, e_enc, e_act, e_phase, e_tgt, e_arm, e_pc, e_head, e_psi, e_ts = [], [], [], [], [], [], [], [], [], []
stand_mis, starts = 0, 0
for k in range(n):
    st = SimpleNamespace(q=to_sdk(T["q"][k]), dq=to_sdk(T["dq"][k]), gyro=T["gyro"][k], proj_g=T["proj_g"][k], yaw=yaw_of(T["quat"][k]))
    # clock check: start from Isaac's previous-tick clock state, let the deploy code advance it, compare
    if k > 0:
        pol.phase, pol.standing, pol.was_standing = float(T["phase"][k - 1]), bool(T["standing"][k - 1]), bool(T["standing"][k - 1])
    pol.update_command(T["cmd"][k])
    pol.update_standing(float(st.gyro[2]))
    if k == 0:  # Isaac 的 trace[0] 是复位后、第一次 compute 之前的观测（psi_ref 未初始化、heading=0）；部署的"第一拍"对应 trace[1]
        h = float(T["head_err_obs"][0])
        pol.ref_reset = True
    else:
        h = pol.update_heading(st.yaw)
    if pol.started:  # 起步置相位：训练里随机二选一，两种都接受
        starts += 1
        cands = [pol.start_phase, (pol.start_phase + 0.5) % 1.0]
    else:
        cands = [pol.phase]
    best = None
    for p0 in cands:
        pol.phase = p0
        pol.advance_clock()
        err = abs(((pol.phase - T["phase"][k]) + 0.5) % 1.0 - 0.5)
        best = err if best is None else min(best, err)
    if k > 0:
        e_phase.append(best)
    if pol.standing != bool(T["standing"][k]):
        stand_mis += 1
    e_pc.append(np.abs(pol.prev_cmd - T["prev_cmd"][k]).max())
    e_ts.append(abs(min(pol.t_since, 50.0) - min(T["t_since"][k], 50.0)))
    e_head.append(abs(h - T["head_err_obs"][k]))
    e_psi.append(0.0 if k == 0 else abs(math.atan2(math.sin(pol.psi_ref - T["psi_ref"][k]), math.cos(pol.psi_ref - T["psi_ref"][k]))))
    # obs check uses Isaac's clock (the "settled" shortcut needs ground-truth velocity / contacts, see README)
    pol.phase, pol.standing = float(T["phase"][k]), bool(T["standing"][k])
    target, cmd_used, a15, _ = pol.act(st, head_obs=h)
    pobs, eobs = pol.last_obs
    e_pol.append(np.abs(pobs - T["policy"][k]).max())
    e_enc.append(np.abs(eobs - T["hist"][k].reshape(-1)).max())
    e_act.append(np.abs(a15[: pol.nA] - np.clip(T["action"][k], -5, 5)).max())
    tgt_isaac = to_sdk(T["q_target"][k])
    leg = pol.act_idx
    e_tgt.append(np.abs(target[leg] - tgt_isaac[leg]).max())
    e_arm.append(np.abs(target[[pol.iLS, pol.iRS]] - tgt_isaac[[pol.iLS, pol.iRS]]).max())
e_arm = np.array(e_arm)
rep["arm_swing_mismatch_steps"] = [int(i) for i in np.nonzero(e_arm > 1e-4)[0]]
rep["switch_steps"] = [int(i) for i in np.nonzero(np.abs(np.diff(T["cmd"], axis=0)).sum(1) > 0)[0]]
rep["standing_change_steps"] = [int(i) for i in np.nonzero(np.diff(T["standing"].astype(int)))[0]]

he = np.abs(T["head_err_obs"])
rep.update(
    steps=n,
    policy_obs_max_abs_err=float(np.max(e_pol)),
    hist_obs_max_abs_err=float(np.max(e_enc)),
    action_max_abs_err=float(np.max(e_act)),
    heading_obs_max_abs_err=float(np.max(e_head)),
    psi_ref_max_abs_err=float(np.max(e_psi)),
    t_since_max_abs_err=float(np.max(e_ts)),
    heading_obs_nonzero_steps=int((he > 1e-4).sum()),
    heading_obs_max_abs_isaac=float(he.max()),
    phase_step_err_max=float(np.max(e_phase)),
    start_events=starts,
    standing_mismatch_steps=stand_mis,
    prev_cmd_max_abs_err=float(np.max(e_pc)),
    leg_target_max_abs_err=float(np.max(e_tgt)),
    arm_swing_target_max_abs_err=float(np.max(e_arm)),
    worst_policy_obs_step=int(np.argmax(e_pol)),
)
print(json.dumps(rep, indent=1))
ok = (rep["net_max_abs_err"] < 1e-3 and rep["vel_head_max_abs_err"] < 1e-3 and rep["policy_obs_max_abs_err"] < 1e-4
      and rep["hist_obs_max_abs_err"] < 1e-4 and rep["action_max_abs_err"] < 1e-3 and rep["heading_obs_max_abs_err"] < 1e-4)
print("结论：", "一致 ✅" if ok else "存在差异 ❌")
(d / "verification.json").write_text(json.dumps(rep, indent=1))
