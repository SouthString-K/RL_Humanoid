"""G1 29dof + Inspire FTP: lower-body velocity policy (vx, vy, wz).

Goal: smooth in-place turning, human-like walking, low torso sway.
Policy: 12 legs + waist yaw (13). Arms: ArmSwingAction (not learned). Waist roll/pitch: locked by PD.
S1 -> S2 -> S3 share the exact same observation/action spaces so each stage resumes the previous one.
"""

import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from unitree_rl_lab.assets.robots.g1_ftp import G1_LEG_JOINTS, G1_POLICY_JOINTS, UNITREE_G1_29DOF_FTP_CFG

from unitree_rl_lab.tasks.locomotion import ftp_mdp as mdp

FEET = ".*_ankle_roll_link"
POLICY_JOINTS = SceneEntityCfg("robot", joint_names=G1_POLICY_JOINTS, preserve_order=True)

FLAT_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=9,
    num_cols=21,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)},
)


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=FLAT_TERRAIN_CFG,
        max_init_terrain_level=FLAT_TERRAIN_CFG.num_rows - 1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = UNITREE_G1_29DOF_FTP_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


# ---------------------------------------------------------------- commands
@configclass
class CommandsCfg:
    base_velocity = mdp.GaitVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 8.0),
        rel_standing_envs=0.0,
        heading_command=False,
        debug_vis=False,
        # curriculum start; expanded by lin/ang_vel_cmd_levels up to limit_ranges
        ranges=mdp.GaitVelocityCommandCfg.Ranges(lin_vel_x=(-0.3, 0.5), lin_vel_y=(-0.2, 0.2), ang_vel_z=(-0.5, 0.5)),
        limit_ranges=mdp.GaitVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.0, 1.0)
        ),
        category_probs={"walk": 0.60, "turn": 0.25, "stand": 0.15, "low": 0.0, "smooth": 0.0},
    )


# ---------------------------------------------------------------- actions
@configclass
class ActionsCfg:
    # name must stay "JointPositionAction" (deploy exporter + symmetry rely on it)
    JointPositionAction = mdp.DelayedJointPositionActionCfg(
        asset_name="robot", joint_names=G1_POLICY_JOINTS, preserve_order=True, scale=0.25, use_default_offset=True
    )
    arms = mdp.ArmSwingActionCfg(asset_name="robot")


# ---------------------------------------------------------------- observations
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel_biased, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity_biased, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        gait_phase = ObsTerm(func=mdp.gait_phase)
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=mdp.last_action, params={"action_name": "JointPositionAction"})

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        gait_phase = ObsTerm(func=mdp.gait_phase)
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        last_action = ObsTerm(func=mdp.last_action, params={"action_name": "JointPositionAction"})
        feet_contact = ObsTerm(func=mdp.feet_contact, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
        base_height = ObsTerm(func=mdp.base_pos_z)

        def __post_init__(self):
            self.history_length = 5

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# ---------------------------------------------------------------- events
@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (-1.0, 1.0)},
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 5.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


# ---------------------------------------------------------------- rewards
@configclass
class RewardsCfg:
    # -- task
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.2, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    alive = RewTerm(func=mdp.is_alive, weight=0.15)

    # -- torso stability
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    base_height = RewTerm(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.78})

    # -- regularisation (policy joints only; arms are not the policy's doing)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001, params={"asset_cfg": POLICY_JOINTS})
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": POLICY_JOINTS})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0, params={"asset_cfg": POLICY_JOINTS})
    energy = RewTerm(func=mdp.energy, weight=-2e-5, params={"asset_cfg": POLICY_JOINTS})
    joint_deviation_waist = RewTerm(
        func=mdp.joint_deviation_l1, weight=-0.5, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist_yaw_joint"])}
    )
    joint_deviation_hips = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )

    # -- gait
    gait = RewTerm(
        func=mdp.gait_phase_contact,
        weight=0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET), "stance_ratio": 0.55},
    )
    feet_clearance = RewTerm(
        func=mdp.foot_clearance_reward,
        weight=1.0,
        params={"std": 0.05, "tanh_mult": 2.0, "target_height": 0.1, "asset_cfg": SceneEntityCfg("robot", body_names=FEET)},
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
        },
    )
    stand_still = RewTerm(
        func=mdp.stand_still,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
            "asset_cfg": SceneEntityCfg("robot", joint_names=G1_LEG_JOINTS),
        },
    )
    feet_too_near = RewTerm(
        func=mdp.feet_too_near, weight=0.0, params={"threshold": 0.18, "asset_cfg": SceneEntityCfg("robot", body_names=FEET)}
    )

    # -- other
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"threshold": 1, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"])},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.2})
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})
    physics_blowup = DoneTerm(func=mdp.physics_blowup)


@configclass
class CurriculumCfg:
    lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)
    ang_vel_cmd_levels = CurrTerm(mdp.ang_vel_cmd_levels)


# ================================================================ stages
@configclass
class S1EnvCfg(ManagerBasedRLEnvCfg):
    """S1 baseline: walk / in-place turn / stand, arms static, light randomisation."""

    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.terrain.terrain_generator.curriculum = False


@configclass
class S2EnvCfg(S1EnvCfg):
    """S2 natural gait: arm swing, tighter tracking, more sway penalty, feet spacing (+ symmetry in agent cfg)."""

    def __post_init__(self):
        super().__post_init__()
        # resumed from S1: curriculum state is not in the checkpoint, start at the full command range
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges.copy()
        self.actions.arms.swing_scale_range = (0.0, 1.0)
        self.rewards.track_lin_vel_xy.params["std"] = math.sqrt(0.1)
        self.rewards.base_angular_velocity.weight = -0.1
        self.rewards.feet_too_near.weight = -1.0
        self.commands.base_velocity.category_probs = {"walk": 0.55, "turn": 0.25, "stand": 0.10, "low": 0.10, "smooth": 0.0}


@configclass
class S3EnvCfg(S2EnvCfg):
    """S3 robustness: low-speed + smoothly varying commands, full domain randomisation."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.category_probs = {"walk": 0.40, "turn": 0.25, "stand": 0.15, "low": 0.10, "smooth": 0.10}
        self.actions.JointPositionAction.delay_prob = 0.5
        self.actions.arms.pose_offset = 0.1
        ev = self.events
        ev.physics_material.params["static_friction_range"] = (0.3, 1.2)
        ev.physics_material.params["dynamic_friction_range"] = (0.3, 1.2)
        ev.link_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "mass_distribution_params": (0.9, 1.1),
                "operation": "scale",
            },
        )
        ev.torso_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
            },
        )
        ev.actuator_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.9, 1.1),
                "damping_distribution_params": (0.9, 1.1),
                "operation": "scale",
            },
        )
        ev.imu_bias = EventTerm(func=mdp.sample_imu_bias, mode="reset", params={"max_angle_deg": 2.0})


@configclass
class S4EnvCfg(S3EnvCfg):
    """S4 manipulation-ready: external arm poses (hold / reach), hand payload, wrist forces.

    Goal: legs stay planted while the arms manipulate (stand command), and the robot walks/turns
    while holding an object in a fixed arm pose. Observation/action spaces unchanged -> resumes S3.
    """

    def __post_init__(self):
        super().__post_init__()
        arms = self.actions.arms
        arms.mode_probs = {"swing": 0.3, "hold": 0.4, "reach": 0.3}
        arms.pose_offset = 0.05
        self.commands.base_velocity.category_probs = {"walk": 0.35, "turn": 0.20, "stand": 0.25, "low": 0.10, "smooth": 0.10}
        self.rewards.stand_still.weight = -1.0
        hands = SceneEntityCfg("robot", body_names=["left_base_link", "right_base_link"])
        self.events.hand_payload = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="reset",
            params={"asset_cfg": hands, "mass_distribution_params": (0.0, 1.0), "operation": "add"},
        )
        self.events.wrist_force = EventTerm(
            func=mdp.apply_external_force_torque,
            mode="interval",
            interval_range_s=(1.0, 3.0),
            params={"asset_cfg": hands, "force_range": (-5.0, 5.0), "torque_range": (-0.5, 0.5)},
        )


@configclass
class S4bEnvCfg(S4EnvCfg):
    """S4b: S4 halved the in-place turn rate (tracking reward 0.73 -> 0.38): with extended arms and
    payload, turning slowly was the cheap way to stay stable under the loose yaw kernel (sigma^2=0.25).
    Sharpen and up-weight yaw tracking, restore the in-place-turn share; keep all S4 arm/payload terms."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_ang_vel_z.params["std"] = math.sqrt(0.1)
        self.rewards.track_ang_vel_z.weight = 1.8
        self.commands.base_velocity.category_probs = {"walk": 0.30, "turn": 0.25, "stand": 0.25, "low": 0.10, "smooth": 0.10}


@configclass
class S5EnvCfg(S4bEnvCfg):
    """S5: freer in-place turning and side-stepping, steadier stance under faster arm motion, mild bumps.

    - hip roll/yaw deviation penalty (-1.0, L1) fought exactly the joints turning / side-stepping use:
      relax it in proportion to |vy| / |wz| command.
    - lateral range 0.3 -> 0.4 m/s plus a pure side-step command category.
    - arms up to 2.5 rad/s (VLA-like), more reach, larger wrist forces; stand penalty x1.5.
    - 20% of terrain tiles carry 0-1.5 cm random bumps, the rest stays flat.
    Observation/action spaces unchanged -> resumes S4b.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = FLAT_TERRAIN_CFG.replace(
            sub_terrains={
                "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.8),
                "bumps": terrain_gen.HfRandomUniformTerrainCfg(
                    proportion=0.2, noise_range=(0.0, 0.015), noise_step=0.005, downsampled_scale=0.1
                ),
            }
        )
        cmd = self.commands.base_velocity
        cmd.limit_ranges.lin_vel_y = (-0.4, 0.4)
        cmd.ranges = cmd.limit_ranges.copy()
        cmd.category_probs = {"walk": 0.25, "turn": 0.20, "stand": 0.25, "low": 0.10, "smooth": 0.10, "side": 0.10}
        self.rewards.joint_deviation_hips = RewTerm(
            func=mdp.joint_deviation_hips_gated,
            weight=-1.0,
            params={
                "roll_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint"]),
                "yaw_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint"]),
            },
        )
        self.rewards.stand_still.weight = -1.5
        arms = self.actions.arms
        arms.mode_probs = {"swing": 0.3, "hold": 0.35, "reach": 0.35}
        arms.arm_speed_range = (0.5, 2.5)
        self.events.wrist_force.params["force_range"] = (-8.0, 8.0)
        self.events.wrist_force.params["torque_range"] = (-0.8, 0.8)


@configclass
class S5bEnvCfg(S5EnvCfg):
    """S5b: S5 under-tracked forward speed by ~10% (0.8 -> 0.71) and slow in-place turns became jerky
    (yaw-rate std 0.08 -> 0.19 at 0.3 rad/s). Sharpen + up-weight linear tracking, penalise yaw acceleration."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy.params["std"] = math.sqrt(0.05)
        self.rewards.track_lin_vel_xy.weight = 1.4
        self.rewards.yaw_acc = RewTerm(func=mdp.yaw_acc_l2, weight=-5e-5)


@configclass
class S6EnvCfg(S5bEnvCfg):
    """S6: emergency brake / back-step / side-step on an `urgency` input, trained together.

    At random times (every 4-10 s) the command jumps to brake (0.4), back-step (0.3) or side-step (0.3) with
    urgency=1 for 1-2.5 s, then ramps back. Brake: react at once and stop quickly; back/side-step: moderate
    speed, smooth. Arms freeze during the event (upper body paused) and the legs keep the torso, and so the
    held object, steady. Observation = S5b + urgency appended last (policy and critic) -> resume from S5b
    after zero-padding the first layer (scripts/train/expand_ckpt.py).
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.emergency = True
        self.observations.policy.urgency = ObsTerm(func=mdp.urgency)
        self.observations.critic.urgency = ObsTerm(func=mdp.urgency)
        # mostly carrying something after manipulation
        self.actions.arms.mode_probs = {"swing": 0.2, "hold": 0.55, "reach": 0.25}
        self.events.hand_payload.params["mass_distribution_params"] = (0.0, 1.5)

        r = self.rewards
        hands = SceneEntityCfg("robot", body_names=["left_base_link", "right_base_link"])
        # existing terms, re-weighted during an emergency
        r.flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2_u, weight=-5.0, params={"urgent_scale": 2.0})
        r.base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2_u, weight=-0.1, params={"urgent_scale": 2.0})
        r.action_rate = RewTerm(func=mdp.action_rate_l2_u, weight=-0.05, params={"urgent_scale": 0.5})
        r.yaw_acc.params["urgent_scale"] = 0.5
        # emergency-only terms
        r.emg_react = RewTerm(func=mdp.emergency_react, weight=-1.0, params={"window": 0.1})
        r.emg_brake_stop = RewTerm(func=mdp.emergency_brake_stop, weight=-2.0)
        r.emg_track_lin_vel = RewTerm(func=mdp.emergency_track_lin_vel, weight=1.0, params={"std": math.sqrt(0.05)})
        r.emg_base_lin_acc = RewTerm(func=mdp.emergency_base_lin_acc, weight=-0.02, params={"brake_scale": 0.5})
        r.emg_base_jerk = RewTerm(func=mdp.emergency_base_jerk, weight=-5e-5)
        r.emg_hand_lin_acc = RewTerm(func=mdp.emergency_hand_lin_acc, weight=-0.01, params={"asset_cfg": hands})
        r.emg_hand_tilt = RewTerm(func=mdp.emergency_hand_tilt, weight=-2.0, params={"asset_cfg": hands})


@configclass
class S6AEnvCfg(S5bEnvCfg):
    """S6A agile velocity response (13-dim actions, same policy obs as S5b -> resumes S5b; critic + v_ref).

    One policy, no skills: command categories (start / stop / reverse / dodge / jitter / combo on top of the
    S5b ones) only shape the command sequence; the policy sees (vx, vy, wz) only and no reward depends on the
    category. Speed of response is defined by v_ref (command chased at a_max, curriculum 1.0->2.0 m/s^2,
    2.0->4.0 rad/s^2). Ranges grow from the S5b limits to vx -0.8~1.5, vy +-0.6, wz +-2.0.
    """

    def __post_init__(self):
        super().__post_init__()
        old = self.commands.base_velocity
        self.commands.base_velocity = mdp.AgileVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(2.0, 5.0),
            rel_standing_envs=0.0,
            heading_command=False,
            debug_vis=False,
            ranges=old.limit_ranges.copy(),
            limit_ranges=mdp.AgileVelocityCommandCfg.Ranges(lin_vel_x=(-0.8, 1.5), lin_vel_y=(-0.6, 0.6), ang_vel_z=(-2.0, 2.0)),
        )
        self.observations.critic.v_ref = ObsTerm(func=mdp.velocity_reference)

        r = self.rewards
        feet_contact = SceneEntityCfg("contact_forces", body_names=FEET)
        # response: follow v_ref (fast) + shaping; precision: wide kernels on the raw command
        r.track_ref_lin = RewTerm(func=mdp.track_ref_lin_exp, weight=1.5, params={"std": math.sqrt(0.03)})
        r.track_ref_yaw = RewTerm(func=mdp.track_ref_yaw_exp, weight=1.5, params={"std": math.sqrt(0.05)})
        r.error_progress = RewTerm(func=mdp.velocity_error_progress, weight=0.5)
        r.track_lin_vel_xy.weight = 0.5
        r.track_lin_vel_xy.params["std"] = math.sqrt(0.25)
        r.track_ang_vel_z.weight = 0.5
        r.track_ang_vel_z.params["std"] = math.sqrt(0.25)
        # smoothness: relaxed during command transients (k from |cmd - v_ref|, never below 0.3)
        r.action_rate = RewTerm(func=mdp.action_rate_l2_k, weight=-0.05)
        r.joint_acc = RewTerm(func=mdp.joint_acc_l2_k, weight=-2.5e-7, params={"asset_cfg": POLICY_JOINTS})
        r.base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2_k, weight=-0.1)
        r.yaw_acc = RewTerm(func=mdp.yaw_acc_l2_k, weight=-5e-5)
        r.gait = RewTerm(func=mdp.gait_phase_contact_k, weight=0.5, params={"sensor_cfg": feet_contact, "stance_ratio": 0.55})
        # hardware limits: agility must not come from saturating the motors
        r.torque_limit = RewTerm(func=mdp.torque_limit_ratio, weight=-1.0, params={"soft_ratio": 0.85, "asset_cfg": POLICY_JOINTS})
        r.joint_vel_limit = RewTerm(func=mdp.joint_vel_limits, weight=-1.0, params={"soft_ratio": 0.9, "asset_cfg": POLICY_JOINTS})
        r.feet_slide.weight = -0.5

        # thresholds = fraction of the term weight; set from the achievable plateau (S6A @17300: lin 0.52, yaw 0.21 -
        # yaw is capped by the gait's own yaw sway), i.e. "widen while tracking is not worse than now"
        self.curriculum.lin_vel_cmd_levels = CurrTerm(func=mdp.agile_lin_levels, params={"threshold": 0.45})
        self.curriculum.ang_vel_cmd_levels = CurrTerm(func=mdp.agile_ang_levels, params={"threshold": 0.18})


WAIST_RP = ["waist_roll_joint", "waist_pitch_joint"]
POLICY_JOINTS_WAIST = SceneEntityCfg("robot", joint_names=G1_POLICY_JOINTS + WAIST_RP, preserve_order=True)


@configclass
class S6BEnvCfg(S6AEnvCfg):
    """S6B = S6A + waist roll / pitch learned (15 actions, appended last). Same command / reward design.

    Waist roll/pitch get the stock G1 29dof actuator (N5020: kp 40, kd 5, 25 Nm) instead of the stiff lock PD,
    and the arm controller no longer holds them. Resume: scripts/expand_ckpt_waist.py on the S6A-layout
    S5b checkpoint (new outputs start at 0 -> same behaviour as S5b at iteration 0).
    """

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
        for name in ("joint_vel", "joint_acc", "dof_pos_limits", "energy", "torque_limit", "joint_vel_limit"):
            getattr(r, name).params["asset_cfg"] = POLICY_JOINTS_WAIST
        r.joint_deviation_waist_rp = RewTerm(
            func=mdp.joint_deviation_l1, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=WAIST_RP)}
        )


@configclass
class PlayEnvCfg(S3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
