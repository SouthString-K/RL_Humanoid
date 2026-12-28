#!/usr/bin/env python3
"""上机前只读检查：谁在控制 G1 的电机？（本脚本不发送任何指令，机器人不会动）

  python3 tools/check_robot.py --net <连 G1 的网卡名>

检查三件事：
  1. rt/lowstate 是否收得到（网线 / 网卡 / 机器人开机）
  2. MotionSwitcher 当前运控模式（空 = 已是调试 / 低层模式；"ai"、"normal" 等 = 内置运控在跑）
  3. rt/lowcmd 上有没有别的发布者（本脚本自己不发，所以收到的全是"外来"指令），并按来源分类：
     带 SL03 标签 = super_loco_v3 部署程序（报出 pid，可 kill）；无标签 = 机载运控 / deploy_g1.py / 其他 SDK 程序
只要第 3 项有指令在发，部署程序发的低层指令就会被覆盖（上次腿软、乱动就是这种情况），必须先让它停掉。
"""
import argparse
import threading
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--net", default="eth0")
ap.add_argument("--domain", type=int, default=0)
ap.add_argument("--seconds", type=float, default=3.0)
a = ap.parse_args()

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber  # noqa: E402
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_  # noqa: E402

ChannelFactoryInitialize(a.domain, a.net)
lock = threading.Lock()
n_state, cmds = [0], []


def on_state(m):
    with lock:
        n_state[0] += 1


def on_cmd(m):
    mc = m.motor_cmd
    r = m.reserve
    tag = int(r[1]) if int(r[0]) == 0x534C3033 else None  # super_loco_v3 部署程序的 pid
    with lock:
        cmds.append((time.monotonic(), np.array([mc[i].kp for i in range(29)]), np.array([mc[i].kd for i in range(29)]),
                     np.array([mc[i].mode for i in range(29)]), tag))


s1 = ChannelSubscriber("rt/lowstate", LowState_)
s1.Init(on_state, 10)
s2 = ChannelSubscriber("rt/lowcmd", LowCmd_)
s2.Init(on_cmd, 10)

mode = "（未查询）"
try:
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

    msc = MotionSwitcherClient()
    msc.SetTimeout(3.0)
    msc.Init()
    code, res = msc.CheckMode()  # 只读查询，不切换模式
    mode = f"'{(res or {}).get('name', '')}'" if code == 0 else f"查询失败 code={code}"
except Exception as e:  # noqa: BLE001
    mode = f"查询异常 {e}"

time.sleep(a.seconds)
with lock:
    ns, C = n_state[0], list(cmds)
print(f"\n1. rt/lowstate：{ns / a.seconds:.0f} 条/秒  " + ("正常" if ns > 0 else "✗ 收不到：检查网卡名 / 网线 / 机器人是否开机"))
print(f"2. 运控模式：{mode}  " + ("（空 = 低层可用）" if mode in ("''",) else "（不为空说明内置运控在跑：用遥控器 L2+R2 进调试模式）"))
if not C:
    print("3. rt/lowcmd：没有其他程序在发低层指令 ✓  可以运行部署程序（加 --skip-release）")
else:
    kp = np.array([c[1] for c in C]).mean(0)
    kd = np.array([c[2] for c in C]).mean(0)
    md = np.array([c[3] for c in C]).max(0)
    rate = len(C) / a.seconds
    grp = {"腿(0-11)": slice(0, 12), "腰(12-14)": slice(12, 15), "手臂(15-28)": slice(15, 29)}
    print(f"3. rt/lowcmd：✗ 有别的控制器在发低层指令，约 {rate:.0f} 条/秒（本脚本没有发送任何指令）")
    pids = sorted({c[4] for c in C if c[4] is not None})
    n_tag = sum(c[4] is not None for c in C)
    if pids:
        print(f"     其中 {n_tag / a.seconds:.0f} 条/秒带 SL03 标签 = super_loco_v3 部署程序，pid {pids}（在发指令的电脑上：kill <pid>）")
    if n_tag < len(C):
        print(f"     其中 {(len(C) - n_tag) / a.seconds:.0f} 条/秒没有标签 = 机载运控 / deploy_g1.py / 其他 SDK 程序")
    for name, sl in grp.items():
        print(f"     {name:10s} kp≈{kp[sl].mean():6.1f}  kd≈{kd[sl].mean():5.1f}  电机使能 mode={int(md[sl].max())}")
    print("   必须先让它停掉，否则部署程序的指令会被覆盖（腿软、乱动）：")
    print("     · 关掉本机 / 机载 PC 上其他部署或控制程序（ps aux | grep -iE 'deploy|cylinder|g1_|sdk'）")
    print("     · 遥控器：L2+B 阻尼 → L2+R2 调试模式；仍有指令就重启机器人后直接进调试模式，再运行本脚本确认")
