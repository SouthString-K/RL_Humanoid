"""把 Isaac 导出的 robot.json（Isaac 关节序）转换成部署用 deploy_config.json（G1 SDK 电机序）。

用法：python tools/make_deploy_config.py models/v3a_full13_2000
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sl_policy import SDK_JOINTS  # noqa: E402

d = Path(sys.argv[1])
R = json.loads((d / "robot.json").read_text())
isaac = R["isaac_joint_names"]
assert sorted(isaac) == sorted(SDK_JOINTS), "关节名集合不一致"
idx = [isaac.index(n) for n in SDK_JOINTS]  # SDK i -> Isaac idx[i]
pick = lambda k: [R[k][i] for i in idx]  # noqa: E731
C = {
    "model": d.name,
    "task": R["task"],
    "checkpoint": R["checkpoint"],
    "control_dt": R["step_dt"],
    "isaac_sim_dt": R["sim_dt"],
    "isaac_joint_names": isaac,
    "sdk_joint_names": SDK_JOINTS,
    "action_joint_names": R["action_joint_names"],
    "action_scale": R["action_scale"],
    "action_clip": R["clip_actions"],
    "arm_hold_joint_names": R["arm_hold_joint_names"],
    "default_q_sdk": pick("default_joint_pos"),
    "kp_sdk": pick("stiffness"),
    "kd_sdk": pick("damping"),
    "effort_limit_sdk": pick("effort_limit"),
    "velocity_limit_sdk": pick("velocity_limit"),
    "armature_sdk": pick("armature"),
    "actuator_group_sdk": pick("actuator_group"),
    "gait_clock": R["cmd_cfg"],
    "cmd_limits": R["cmd_limits"],
    "arm_swing": {"amplitude": R["arm_cfg"]["swing_amplitude"], "full_swing_speed": R["arm_cfg"]["full_swing_speed"],
                  "train_swing_scale_range": R["arm_cfg"]["swing_scale_range"]},
    "obs": {
        "policy_terms": R["policy_obs_terms"],
        "policy_history": R["policy_history"],
        "hist_terms": R["hist_obs_terms"],
        "hist_history": R["hist_history"],
        "intent": "部署时 preview 关闭：intent = 0, intent_mask = 0（训练中 50% 的段如此）",
    },
}
(d / "deploy_config.json").write_text(json.dumps(C, indent=1, ensure_ascii=False))
print(f"写出 {d / 'deploy_config.json'}")
for n, kp, kd, e, g in zip(SDK_JOINTS, C["kp_sdk"], C["kd_sdk"], C["effort_limit_sdk"], C["actuator_group_sdk"]):
    print(f"  {n:28s} kp {kp:6.1f} kd {kd:5.1f} effort {e:6.1f}  [{g}]")
