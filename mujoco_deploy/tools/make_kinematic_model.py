"""生成腿部里程计用的纯运动学模型 models/g1_kinematic.xml（固定骨盆、无网格、无碰撞，真机上不需要 g1_description）。

  python tools/make_kinematic_model.py [--desc unitree_ros/robots/g1_description]

脚底点 <side>_sole：踝 roll 连杆坐标系下 (0.039, 0, -0.035)，即 MuJoCo 仿真里四个脚底接触球围成的矩形中心、球底面高度。
"""
import argparse
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

ap = argparse.ArgumentParser()
ap.add_argument("--desc", default=os.environ.get("G1_DESC", str(Path(__file__).resolve().parents[1] / "unitree_ros/robots/g1_description")))
a = ap.parse_args()
out = Path(__file__).resolve().parents[1] / "models" / "g1_kinematic.xml"

urdf = ET.parse(f"{a.desc}/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf").getroot()
for j in urdf.findall("joint"):
    if any(k in j.get("name") for k in ("thumb", "index", "middle", "ring", "little")):
        j.set("type", "fixed")
        for t in ("mimic", "limit", "axis", "dynamics"):
            for e in j.findall(t):
                j.remove(e)
for link in urdf.findall("link"):  # geometry is irrelevant for kinematics
    for t in ("visual", "collision"):
        for e in link.findall(t):
            link.remove(e)
mjx = urdf.find("mujoco") if urdf.find("mujoco") is not None else ET.SubElement(urdf, "mujoco")
comp = mjx.find("compiler") if mjx.find("compiler") is not None else ET.SubElement(mjx, "compiler")
comp.attrib.pop("meshdir", None)
comp.attrib.update(discardvisual="true", fusestatic="true", balanceinertia="true")
tmp = f"{a.desc}/_g1kin_{os.getpid()}.urdf"
ET.ElementTree(urdf).write(tmp)
try:
    spec = mujoco.MjSpec.from_file(tmp)
finally:
    os.remove(tmp)
for side in ("left", "right"):
    s = spec.body(f"{side}_ankle_roll_link").add_site()
    s.name, s.pos = f"{side}_sole", [0.039, 0.0, -0.035]
m = spec.compile()
out.write_text(spec.to_xml())
m2 = mujoco.MjModel.from_xml_path(str(out))
print(f"写出 {out}: nq={m2.nq} nv={m2.nv} njnt={m2.njnt} nsite={m2.nsite}")
