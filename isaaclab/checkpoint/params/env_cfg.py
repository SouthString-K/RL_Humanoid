"""super_loco 环境：G1 29dof + Inspire FTP，面向敏捷运动转换的状态感知与自适应约束强化学习（研究方案 2026-11-12）。

继承 S5b 的场景、手臂脚本、负载、域随机化与地形；替换指令 / 观测 / 奖励 / 课程：
  指令   TransitionCommand：三种来源 + 转换网格 + Critic 驱动课程 + L1-L4 + 转换标签（commands.py）
  观测   policy：S5b 项 + c_{t-1}、Δc、短时意图（+屏蔽位）；hist：0.5 s 本体感知历史（共享编码器）；
         tc_cmd：(c_{t-1}, c_t)；contact_label：足端接触真值（只做接触估计头的监督）；critic：S5b 特权项 + v_ref + 新指令项
  奖励   R_tracking + R_agility + R_progress - R_reg（mdp.py）；稳定性改为 CaT 约束（learning/wrapper.py）
动作：SuperLoco13 = 双腿 12 + 腰 yaw（同 S5b）；SuperLoco15 = + 腰 roll / pitch（同 S6B 的执行器设置）。
"""

import math

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from unitree_rl_lab.assets.robots.g1_ftp import G1_POLICY_JOINTS
from unitree_rl_lab.tasks.locomotion import ftp_mdp
from unitree_rl_lab.tasks.locomotion.robots.g1.ftp_walk.env_cfg import FEET, POLICY_JOINTS, S5bEnvCfg

from . import mdp
from .commands import TransitionCommandCfg

FEET_SENSOR = SceneEntityCfg("contact_forces", body_names=FEET)
WAIST_RP = ["waist_roll_joint", "waist_pitch_joint"]
POLICY_JOINTS_WAIST = SceneEntityCfg("robot", joint_names=G1_POLICY_JOINTS + WAIST_RP, preserve_order=True)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # S5b terms first, same order (warm start maps them 1:1)
        base_ang_vel = ObsTerm(func=ftp_mdp.base_ang_vel_biased, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=ftp_mdp.projected_gravity_biased, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=ftp_mdp.generated_commands, params={"command_name": "base_velocity"})
        gait_phase = ObsTerm(func=ftp_mdp.gait_phase)
        joint_pos_rel = ObsTerm(func=ftp_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=ftp_mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=ftp_mdp.last_action, params={"action_name": "JointPositionAction"})
        # transition inputs (方案 4.2)
        prev_command = ObsTerm(func=mdp.prev_command)
        command_delta = ObsTerm(func=mdp.command_delta)
        intent = ObsTerm(func=mdp.intent)
        intent_mask = ObsTerm(func=mdp.intent_mask)
        # v3: heading error (deployable, appended last so v2 columns keep their index)
        heading_error = ObsTerm(func=mdp.heading_error, noise=Unoise(n_min=-0.01, n_max=0.01))

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=ftp_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=ftp_mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=ftp_mdp.projected_gravity)
        velocity_commands = ObsTerm(func=ftp_mdp.generated_commands, params={"command_name": "base_velocity"})
        gait_phase = ObsTerm(func=ftp_mdp.gait_phase)
        joint_pos_rel = ObsTerm(func=ftp_mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=ftp_mdp.joint_vel_rel, scale=0.05)
        last_action = ObsTerm(func=ftp_mdp.last_action, params={"action_name": "JointPositionAction"})
        feet_contact = ObsTerm(func=ftp_mdp.feet_contact, params={"sensor_cfg": FEET_SENSOR})
        base_height = ObsTerm(func=ftp_mdp.base_pos_z)
        v_ref = ObsTerm(func=mdp.velocity_reference)
        prev_command = ObsTerm(func=mdp.prev_command)
        command_delta = ObsTerm(func=mdp.command_delta)
        intent = ObsTerm(func=mdp.intent)
        intent_mask = ObsTerm(func=mdp.intent_mask)
        # v3 (appended last)
        heading_error = ObsTerm(func=mdp.heading_error_true)
        path_error = ObsTerm(func=mdp.path_error)
        velocity_bias = ObsTerm(func=mdp.velocity_bias)

        def __post_init__(self):
            self.history_length = 5

    @configclass
    class HistCfg(ObsGroup):
        """Deployable proprioceptive history for the shared encoder (0.5 s at 50 Hz), kept as (H, F)."""

        base_ang_vel = ObsTerm(func=ftp_mdp.base_ang_vel_biased, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=ftp_mdp.projected_gravity_biased, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_pos_rel = ObsTerm(func=ftp_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=ftp_mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=ftp_mdp.last_action, params={"action_name": "JointPositionAction"})
        gait_phase = ObsTerm(func=ftp_mdp.gait_phase)

        def __post_init__(self):
            self.history_length = 25
            self.flatten_history_dim = False
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class TcCmdCfg(ObsGroup):
        """(c_{t-1}, c_t) for the Transition Critic's risk query on the current transition."""

        prev_command = ObsTerm(func=mdp.prev_command)
        velocity_commands = ObsTerm(func=ftp_mdp.generated_commands, params={"command_name": "base_velocity"})

        def __post_init__(self):
            self.concatenate_terms = True

    @configclass
    class ContactLabelCfg(ObsGroup):
        """Ground-truth foot contact: supervision target of the contact-estimate head only (not a network input)."""

        feet_contact = ObsTerm(func=ftp_mdp.feet_contact, params={"sensor_cfg": FEET_SENSOR})

        def __post_init__(self):
            self.concatenate_terms = True

    @configclass
    class VelLabelCfg(ObsGroup):
        """Ground-truth base linear velocity (body frame): supervision target of the velocity-estimate head only."""

        base_lin_vel = ObsTerm(func=ftp_mdp.base_lin_vel)

        def __post_init__(self):
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    hist: HistCfg = HistCfg()
    tc_cmd: TcCmdCfg = TcCmdCfg()
    contact_label: ContactLabelCfg = ContactLabelCfg()
    vel_label: VelLabelCfg = VelLabelCfg()


@configclass
class SuperLoco13EnvCfg(S5bEnvCfg):
    """Full method, 13 actions (12 legs + waist yaw)."""

    agility_reward: str = "ramp"
    """R_agility 定义：'ramp'（方案 4.6 (b)，默认）或 'sparse'（(a)）。"""

    def __post_init__(self):
        super().__post_init__()
        lim = TransitionCommandCfg.Ranges(lin_vel_x=(-0.8, 1.5), lin_vel_y=(-0.6, 0.6), ang_vel_z=(-2.0, 2.0))
        self.commands.base_velocity = TransitionCommandCfg(
            asset_name="robot",
            resampling_time_range=(1e9, 1e9),
            rel_standing_envs=0.0,
            heading_command=False,
            debug_vis=False,
            ranges=lim.copy(),
            limit_ranges=lim,
        )
        self.observations = ObservationsCfg()
        self.curriculum.lin_vel_cmd_levels = None  # stages L1-L4 are advanced by the transition curriculum
        self.curriculum.ang_vel_cmd_levels = None

        r = self.rewards
        # R_tracking
        r.track_lin_vel_xy.weight = 1.0
        r.track_lin_vel_xy.params["std"] = math.sqrt(0.1)
        r.track_ang_vel_z.weight = 1.0
        r.track_ang_vel_z.params["std"] = math.sqrt(0.2)
        # R_agility
        ramp = self.agility_reward == "ramp"
        r.agility_ref_lin = RewTerm(func=mdp.agility_ref_lin, weight=1.5 if ramp else 0.0, params={"std": math.sqrt(0.03)})
        r.agility_ref_yaw = RewTerm(func=mdp.agility_ref_yaw, weight=1.5 if ramp else 0.0, params={"std": math.sqrt(0.05)})
        r.agility_sparse = RewTerm(func=mdp.agility_sparse, weight=0.0 if ramp else 20.0)
        # R_progress (+ v3: approach rate inside transition windows, pays braking too)
        r.progress = RewTerm(func=mdp.progress, weight=0.5)
        r.approach = RewTerm(func=mdp.approach, weight=0.3)
        # v3 anti-drift (zero inside transition windows)
        r.velocity_bias_lin = RewTerm(func=mdp.velocity_bias_lin, weight=-2.0)
        r.velocity_bias_yaw = RewTerm(func=mdp.velocity_bias_yaw, weight=-1.0)
        r.heading_hold = RewTerm(func=mdp.heading_hold, weight=-1.0)
        r.path_hold = RewTerm(func=mdp.path_hold, weight=-1.0)
        # R_reg: smoothness relaxed inside transition windows
        r.action_rate = RewTerm(func=mdp.action_rate_l2_w, weight=-0.05)
        r.joint_acc = RewTerm(func=mdp.joint_acc_l2_w, weight=-2.5e-7, params={"asset_cfg": POLICY_JOINTS})
        r.yaw_acc = RewTerm(func=mdp.yaw_acc_l2_w, weight=-5e-5)
        r.gait = RewTerm(func=mdp.gait_w, weight=0.5, params={"sensor_cfg": FEET_SENSOR, "stance_ratio": 0.55})
        # stability -> CaT constraints (fall / slip / torque / balance), not rewards
        r.flat_orientation_l2 = None
        r.base_angular_velocity = None
        r.feet_slide = None
        r.undesired_contacts = None


@configclass
class SuperLoco15EnvCfg(SuperLoco13EnvCfg):
    """Full method, 15 actions (+ waist roll / pitch with the stock G1 N5020 actuator, as S6B)."""

    def __post_init__(self):
        super().__post_init__()
        acts = dict(self.scene.robot.actuators)
        del acts["waist_lock"]
        acts["waist_rp"] = ImplicitActuatorCfg(
            joint_names_expr=WAIST_RP, effort_limit_sim=25.0, velocity_limit_sim=37.0, stiffness=40.0, damping=5.0, armature=0.01
        )
        self.scene.robot = self.scene.robot.replace(actuators=acts)
        self.actions.JointPositionAction.joint_names = G1_POLICY_JOINTS + WAIST_RP
        self.actions.arms.hold_joint_names = []
        r = self.rewards
        for name in ("joint_vel", "joint_acc", "dof_pos_limits", "energy"):
            getattr(r, name).params["asset_cfg"] = POLICY_JOINTS_WAIST
        r.joint_deviation_waist_rp = RewTerm(
            func=ftp_mdp.joint_deviation_l1, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=WAIST_RP)}
        )
