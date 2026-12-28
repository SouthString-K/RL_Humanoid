"""G1 29dof + Inspire FTP hands, configured for lower-body locomotion training.

- Finger joints are converted to fixed joints (hand mass/inertia kept, finger collisions removed).
- Waist roll/pitch stay as joints (so the 29-joint SDK mapping in deploy stays valid) but are held
  at 0 by a stiff PD, emulating the physical waist lock. They are not part of the policy action.
"""

import os
import xml.etree.ElementTree as ET

import numpy as np

from isaaclab.actuators import ImplicitActuatorCfg

from unitree_rl_lab.assets.robots.unitree import UNITREE_G1_29DOF_CFG, UNITREE_ROS_DIR, UnitreeUrdfFileCfg

FTP_SRC_URDF = f"{UNITREE_ROS_DIR}/robots/g1_description/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf"
# written next to the source so the relative `meshes/` paths still resolve
FTP_LOCKED_URDF = f"{UNITREE_ROS_DIR}/robots/g1_description/g1_29dof_ftp_locked_fingers.urdf"

HAND_BASE_LINKS = ("left_base_link", "right_base_link")  # Inspire hand roots; everything below is lumped


def _vec(s, n=3):
    return np.array([float(x) for x in (s or " ".join(["0"] * n)).split()])


def _rpy_to_R(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
         [-sp, cp * sr, cp * cr]]
    )


def _origin(el):
    o = el.find("origin") if el is not None else None
    if o is None:
        return np.zeros(3), np.eye(3)
    return _vec(o.get("xyz")), _rpy_to_R(_vec(o.get("rpy")))


def _inertial(link):
    """(mass, com, inertia about com) expressed in the link frame."""
    i = link.find("inertial")
    if i is None or i.find("mass") is None:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    m = float(i.find("mass").get("value"))
    c, R = _origin(i)
    a = i.find("inertia").attrib if i.find("inertia") is not None else {}
    g = lambda k: float(a.get(k, 0.0))  # noqa: E731
    I = np.array([[g("ixx"), g("ixy"), g("ixz")], [g("ixy"), g("iyy"), g("iyz")], [g("ixz"), g("iyz"), g("izz")]])
    return m, c, R @ I @ R.T


def make_locked_finger_urdf(src: str = FTP_SRC_URDF, dst: str = FTP_LOCKED_URDF) -> str:
    """Lump each Inspire hand (all finger/sensor links under the hand base) into its base link:
    mass, COM and inertia are combined exactly; finger collision geometry is dropped. Idempotent."""
    if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(__file__):
        return dst
    tree = ET.parse(src)
    root = tree.getroot()
    links = {l.get("name"): l for l in root.findall("link")}
    children = {}
    for j in root.findall("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j)

    for base in HAND_BASE_LINKS:
        # collect subtree with each link's pose in the base frame
        parts, stack = [], [(base, np.zeros(3), np.eye(3))]
        drop_links, drop_joints = [], []
        while stack:
            name, p, R = stack.pop()
            m, c, I = _inertial(links[name])
            if m > 0:
                parts.append((m, p + R @ c, R @ I @ R.T))
            for j in children.get(name, []):
                child = j.find("child").get("link")
                jp, jR = _origin(j)
                stack.append((child, p + R @ jp, R @ jR))
                drop_links.append(child)
                drop_joints.append(j)
        M = sum(m for m, _, _ in parts)
        com = sum(m * c for m, c, _ in parts) / M
        I = np.zeros((3, 3))
        for m, c, Ic in parts:  # parallel-axis theorem
            d = c - com
            I += Ic + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        link = links[base]
        for el in link.findall("inertial"):
            link.remove(el)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz=" ".join(f"{x:.6g}" for x in com), rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=f"{M:.6g}")
        ET.SubElement(
            inertial, "inertia",
            ixx=f"{I[0,0]:.6g}", ixy=f"{I[0,1]:.6g}", ixz=f"{I[0,2]:.6g}",
            iyy=f"{I[1,1]:.6g}", iyz=f"{I[1,2]:.6g}", izz=f"{I[2,2]:.6g}",
        )
        for j in drop_joints:
            root.remove(j)
        for n in drop_links:
            root.remove(links[n])
    tree.write(dst)
    return dst


make_locked_finger_urdf()

_actuators = {k: v.copy() for k, v in UNITREE_G1_29DOF_CFG.actuators.items()}
# remove waist roll/pitch from the shared 5020 group and lock them with a stiff dedicated group
_actuators["N5020-16"].joint_names_expr = [
    ".*_shoulder_.*",
    ".*_elbow_.*",
    ".*_wrist_roll.*",
    ".*_ankle_.*",
]
_actuators["N5020-16"].damping = {
    ".*_shoulder_.*": 1.0,
    ".*_elbow_.*": 1.0,
    ".*_wrist_roll.*": 1.0,
    ".*_ankle_.*": 2.0,
}
_actuators["waist_lock"] = ImplicitActuatorCfg(
    joint_names_expr=["waist_roll_joint", "waist_pitch_joint"],
    effort_limit_sim=100.0,
    velocity_limit_sim=37.0,
    stiffness=500.0,
    damping=10.0,
    armature=0.01,
)

UNITREE_G1_29DOF_FTP_CFG = UNITREE_G1_29DOF_CFG.replace(
    spawn=UnitreeUrdfFileCfg(asset_path=FTP_LOCKED_URDF),
    actuators=_actuators,
)

# joints driven by the policy (order = action order)
G1_POLICY_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
]
G1_LEG_JOINTS = G1_POLICY_JOINTS[:12]
G1_ARM_JOINTS = [
    ".*_shoulder_pitch_joint",
    ".*_shoulder_roll_joint",
    ".*_shoulder_yaw_joint",
    ".*_elbow_joint",
    ".*_wrist_.*_joint",
]
