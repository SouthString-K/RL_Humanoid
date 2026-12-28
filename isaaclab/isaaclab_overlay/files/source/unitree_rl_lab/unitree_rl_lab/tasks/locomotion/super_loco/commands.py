"""super_loco 指令生成：运动转换（方案 4.5 / 5.2）。

一个指令“段”结束时发生一次切换 (c_{t-1} -> c_t)。段来自三种来源（方案 5.2）：
  STEP   课程采样的阶跃转换。目标格子由 Transition Critic 预测成功率加权 p(1-p) 选出（难样本），
         其余均匀采样（含显式的停止目标）；Critic 未就绪时用网格内实测成功率代替（方案 4.5）。
         只有 STEP 转换会产生 Transition Critic 的训练标签（段长 >= 窗口 T_w，窗口不会被下一次切换截断）。
  SMOOTH 平滑变化的连续指令（按随机加速度斜坡过渡）。
  NAV    模拟导航层的高频指令流：短段 + 10 Hz 抖动（+ L4 的更新延迟）。

切换时刻相对步态相位随机化：段长是连续随机数，切换落在步态周期的任意位置；相位被记录进网格。
短时意图（方案 4.2）：每次切换前以 50% 概率提前 0.3 s 决定下一条指令并作为 intent 输入，否则屏蔽。

转换网格 = 当前运动状态（7 类，按实测速度）x 目标指令格子（vx 6 x vy 5 x wz 5）x 切换时刻步态相位（4 + 静止）。
课程阶段 L1-L4（方案 4.5 表）只放开不同范围的目标格子 / 指令流频率 / 扰动。
敏捷上限课程：进入全指令范围（L3 起）后，R_agility (b) 的参考斜坡加速度 a_max 按网格成功率自适应升降
（成功率高且不摔 -> x factor，成功率掉 -> / factor），用来逼出策略的响应极限；ref_scale 记录在日志里。
v3：a_max 按轴（vx / vy / wz）分别自适应，某轴切换后的超调过大时降该轴；
去漂移参考：转换窗口外，按指令积分参考航向 psi_ref 与参考路径 p_ref，给出航向误差（策略输入）、路径误差与
一个步态周期低通的速度偏差（奖励）；窗口内参考跟随实际状态（不惩罚转换过程）。
起步：静止 -> 运动时步态相位直接跳到一条腿的抬脚点；STEP 段以一定概率为 6-10 s 的长保持段（让偏差累积可见）。

标签（方案 4.3）：每次 STEP 切换后跟踪 T_w 秒：
  success  在 T_w 内进入目标 eps 带并保持 HOLD 秒，且未跌倒、未严重滑移
  t_resp   进入（并保持）eps 带的时刻；未进入记为 T_w
  risk     窗口内归一化约束代价（滑移 / 力矩 / 倾角 / 角速度，取最差一项）的时间平均，单步截断到 [0, 3]
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse, yaw_quat

from ..ftp_mdp.commands import WALK, GaitVelocityCommand, GaitVelocityCommandCfg

SRC_STEP, SRC_SMOOTH, SRC_NAV = 0, 1, 2
VX_EDGES = (-0.8, -0.4, -0.1, 0.1, 0.6, 1.1, 1.3, 1.5)
VY_EDGES = (-0.6, -0.3, -0.1, 0.1, 0.3, 0.6)
WZ_EDGES = (-2.0, -1.5, -1.0, -0.3, 0.3, 1.0, 1.5, 2.0)
CUR_BINS = ("stand", "fwd", "fwd_fast", "back", "left", "right", "turn")
N_CUR, N_PHASE = len(CUR_BINS), 5  # phase: 4 quarters of the gait clock + standing (clock frozen)
# (vx_lo, vx_hi, |vy|max, |wz|max) of the target cells each stage may sample
STAGE_LIMITS = ((-0.4, 1.1, 0.3, 1.0), (-0.8, 1.1, 0.6, 2.0), (-0.8, 1.5, 0.6, 2.0), (-0.8, 1.5, 0.6, 2.0))
CSTR_NAMES = ("slip", "torque", "tilt", "angvel", "fall")


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def _cells(device):
    """(C, 2, 3) lower / upper corner of every target cell."""
    lo, hi = [], []
    for i in range(len(VX_EDGES) - 1):
        for j in range(len(VY_EDGES) - 1):
            for k in range(len(WZ_EDGES) - 1):
                lo.append((VX_EDGES[i], VY_EDGES[j], WZ_EDGES[k]))
                hi.append((VX_EDGES[i + 1], VY_EDGES[j + 1], WZ_EDGES[k + 1]))
    return torch.stack([torch.tensor(lo), torch.tensor(hi)], dim=1).to(device)


class TransitionCommand(GaitVelocityCommand):
    cfg: TransitionCommandCfg

    def __init__(self, cfg: TransitionCommandCfg, env):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        z3 = lambda: torch.zeros(n, 3, device=dev)  # noqa: E731
        zb = lambda: torch.zeros(n, dtype=torch.bool, device=dev)  # noqa: E731
        self.cells = _cells(dev)
        self.n_cells = len(self.cells)
        c = (self.cells[:, 0] + self.cells[:, 1]) / 2
        self._stop_cell = int(torch.argmin(c.abs().sum(1)))
        self.stage_mask = torch.stack([self._cell_mask(lim) for lim in STAGE_LIMITS])  # (4, C)
        self.stage = 0
        self._stage_iters = 0
        self.ref_scale = torch.ones(3, device=dev)  # a_max multiplier per axis (vx, vy, wz): agility ceiling curriculum
        self.over_ema = torch.zeros(3, device=dev)  # mean overshoot per axis after a switch (fraction of |dc|)
        self._agi_iters = 0
        # -- drift references (outside transition windows)
        self.psi_ref, self.p_ref = torch.zeros(n, device=dev), torch.zeros(n, 2, device=dev)
        self.head_err, self.head_err_obs = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        self.path_err, self.vel_err_lp = torch.zeros(n, 2, device=dev), z3()
        self._imu_drift, self._drift_t = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        self._ref_reset = torch.ones(n, dtype=torch.bool, device=dev)
        self._v_prev, self.approach = z3(), torch.zeros(n, device=dev)
        self.v_lp = z3()  # velocity low-passed over ~half a gait period: overshoot measure without the gait sway
        self._was_standing = torch.ones(n, dtype=torch.bool, device=dev)
        # -- segment state
        self.prev_cmd = z3()  # c_{t-1}: command before the last switch
        self.seg_left = torch.zeros(n, device=dev)
        self.source = torch.zeros(n, dtype=torch.long, device=dev)
        self.next_cmd, self.next_cell = z3(), torch.full((n,), -1, dtype=torch.long, device=dev)
        self.next_source = torch.zeros(n, dtype=torch.long, device=dev)
        self.next_ready, self.preview_on = zb(), zb()
        self.intent, self.intent_mask = z3(), torch.zeros(n, 1, device=dev)
        self.t_since = torch.full((n,), 1e3, device=dev)
        self.switch_mag = torch.zeros(n, device=dev)
        self._ramp_acc = torch.ones(n, 2, device=dev)
        self._jitter, self._base = z3(), z3()
        self.v_ref = z3()
        self._zero_time = torch.zeros(n, device=dev)
        self._feet_ids = None
        self._vhist = torch.zeros(n, cfg.smooth_steps, 3, device=dev)
        self.v_smooth = z3()
        # -- transition labels (one open window per env)
        self.win_open = zb()
        self.win_t = torch.zeros(n, device=dev)
        self.win_inband = torch.zeros(n, device=dev)
        self.win_tresp = torch.full((n,), -1.0, device=dev)
        self.win_risk = torch.zeros(n, device=dev)
        self.win_slip_n = torch.zeros(n, device=dev)
        self.agility_bonus = torch.zeros(n, device=dev)
        self.win_prev, self.win_new = z3(), z3()
        self.win_peak = z3()
        self.win_cell = torch.zeros(n, dtype=torch.long, device=dev)
        self.win_cur = torch.zeros(n, dtype=torch.long, device=dev)
        self.win_phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.win_hist = None  # (n, H, F) snapshot of the deployable history at the switch
        self._pending: list[dict] = []
        # -- push inside the transition window (L4)
        self._push_at = torch.full((n,), -1.0, device=dev)
        # -- grid statistics (fallback curriculum signal + stage gates)
        self.grid_succ = torch.full((N_CUR, N_PHASE, self.n_cells), 0.5, device=dev)
        self.grid_cnt = torch.zeros(N_CUR, N_PHASE, self.n_cells, device=dev)
        self.track_err_ema = torch.tensor(1.0, device=dev)
        self.fall_ema = torch.tensor(1.0, device=dev)
        self.stats = {}
        # constraint raw measures of the last step (N, 5): slip, torque ratio, tilt, roll/pitch rate, fall
        self.cstr = torch.zeros(n, len(CSTR_NAMES), device=dev)
        self._undesired_ids = None

    # ================================================================ helpers
    def _cell_mask(self, lim):
        lo, hi = self.cells[:, 0], self.cells[:, 1]
        e = 1e-4
        return (lo[:, 0] >= lim[0] - e) & (hi[:, 0] <= lim[1] + e) & (hi[:, 1].abs().maximum(lo[:, 1].abs()) <= lim[2] + e) & (
            hi[:, 2].abs().maximum(lo[:, 2].abs()) <= lim[3] + e
        )

    def _sample_in_cell(self, cell: torch.Tensor) -> torch.Tensor:
        lo, hi = self.cells[cell, 0], self.cells[cell, 1]
        v = lo + (hi - lo) * torch.rand_like(lo)
        v[cell == self._stop_cell] = 0.0  # the centre cell is an exact stop
        return v

    def cur_bin(self, ids=None) -> torch.Tensor:
        v = self.v_smooth if ids is None else self.v_smooth[ids]
        lin, wz = v[:, :2].norm(dim=1), v[:, 2].abs()
        b = torch.where(v[:, 0].abs() >= v[:, 1].abs(), torch.where(v[:, 0] > 0.8, 2, torch.where(v[:, 0] > 0, 1, 3)), torch.where(v[:, 1] > 0, 4, 5))
        b = torch.where((wz >= 0.5) & (lin < 0.3), 6, b)
        return torch.where((lin < 0.15) & (wz < 0.3), 0, b)

    def phase_bin(self, ids=None) -> torch.Tensor:
        ph = self.phase if ids is None else self.phase[ids]
        st = self.standing if ids is None else self.standing[ids]
        return torch.where(st, 4, (ph * 4).long().clamp(0, 3))

    def in_band(self, v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        cf = self.cfg
        e_lin = (v[:, :2] - c[:, :2]).norm(dim=1) <= cf.eps_lin + cf.eps_lin_rel * c[:, :2].norm(dim=1)
        # yaw band also widens with walking speed: the gait itself sways the heading (S5b: ~0.4 rad/s at 1.2 m/s)
        e_yaw = (v[:, 2] - c[:, 2]).abs() <= cf.eps_yaw + cf.eps_yaw_rel * c[:, 2].abs() + cf.eps_yaw_lin * c[:, :2].norm(dim=1)
        return e_lin & e_yaw

    def in_window(self) -> torch.Tensor:
        return (self.t_since < self.cfg.window) & (self.switch_mag > self.cfg.window_min_switch)

    def transition_scale(self, gait: bool = False) -> torch.Tensor:
        """Weight of smoothness regularisers (gait=True: of the gait-clock reward) inside a transition window, 1 otherwise (方案 4.4 / 4.6)."""
        return torch.where(self.in_window(), self.cfg.window_gait_scale if gait else self.cfg.window_scale, 1.0)

    def _both_feet_down(self) -> torch.Tensor:
        sensor = self._env.scene.sensors[self.cfg.sensor_name]
        if self._feet_ids is None:
            self._feet_ids = sensor.find_bodies(self.cfg.feet_body_names)[0]
        return torch.all(sensor.data.current_contact_time[:, self._feet_ids] > 0, dim=1)

    # ================================================================ overrides
    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        # a window cut by a fall is a failed transition; by a time-out / first reset it is discarded
        if len(ids) > 0 and hasattr(self._env, "termination_manager"):
            fell = self.win_open[ids] & self._env.termination_manager.terminated[ids]
            if fell.any():
                f = ids[fell]
                self._emit(f, torch.zeros(len(f), dtype=torch.bool, device=self.device), torch.full((len(f),), self.cfg.window, device=self.device), torch.full((len(f),), 3.0, device=self.device))
            n_done = len(ids)
            self.fall_ema = 0.99 * self.fall_ema + 0.01 * (self._env.termination_manager.terminated[ids].float().mean() if n_done else 0.0)
        self.win_open[ids] = False
        self.prev_cmd[ids] = 0.0
        self.next_ready[ids] = False
        self.preview_on[ids] = False
        self.intent[ids] = 0.0
        self.intent_mask[ids] = 0.0
        self.t_since[ids] = 1e3
        self.switch_mag[ids] = 0.0
        self.source[ids] = SRC_STEP
        self._jitter[ids] = 0.0
        self._zero_time[ids] = 0.0
        self._push_at[ids] = -1.0
        self._vhist[ids] = 0.0
        self.v_smooth[ids] = 0.0
        self._ref_reset[ids] = True
        self.vel_err_lp[ids] = 0.0
        self.head_err[ids] = 0.0
        self.head_err_obs[ids] = 0.0
        self.path_err[ids] = 0.0
        self._imu_drift[ids] = torch.empty(len(ids), device=self.device).uniform_(-self.cfg.imu_yaw_drift, self.cfg.imu_yaw_drift)
        self._v_prev[ids] = 0.0
        self.v_lp[ids] = 0.0
        self.approach[ids] = 0.0
        self._was_standing[ids] = True
        out = super().reset(env_ids)
        self.vel_command_b[ids] = 0.0
        self.target[ids] = 0.0
        self.category[ids] = WALK
        self.v_ref[ids] = 0.0
        self.seg_left[ids] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.first_segment_range)
        self.standing[ids] = True
        return out

    def _resample_command(self, env_ids: Sequence[int]):
        # segments are scheduled in _update_command; the base class only resamples on reset
        pass

    def _update_command(self):
        c, dt = self.cfg, self._env.step_dt
        d = self.robot.data
        # smoothed measured velocity (yaw frame) over `smooth_steps`
        v = torch.cat([quat_apply_inverse(yaw_quat(d.root_quat_w), d.root_lin_vel_w)[:, :2], d.root_ang_vel_b[:, 2:3]], 1)
        self._vhist = torch.roll(self._vhist, 1, dims=1)
        self._vhist[:, 0] = v
        self.v_smooth = self._vhist.mean(1)
        self.t_since += dt
        self.seg_left -= dt
        self._measure_constraints()

        # 1) decide the next segment (0.3 s early when the preview is on, else at the switch)
        need = (~self.next_ready) & ((self.preview_on & (self.seg_left <= c.preview_time)) | (self.seg_left <= 0))
        if need.any():
            self._decide(need.nonzero().flatten())
        # 2) switch
        sw = (self.seg_left <= 0).nonzero().flatten()
        if len(sw) > 0:
            self._switch(sw)
        # 3) evolve the command inside the segment
        self._evolve(dt)
        # 4) intent = command 0.3 s ahead (masked when the preview is off)
        show = self.preview_on & self.next_ready & (self.seg_left <= c.preview_time)
        self.intent = torch.where(show.unsqueeze(1), self.next_cmd, self.vel_command_b) * self.preview_on.unsqueeze(1)
        self.intent_mask = self.preview_on.float().unsqueeze(1)
        # 5) reference ramp for R_agility (b)
        a = torch.tensor([c.ref_lin_acc, c.ref_lin_acc, c.ref_yaw_acc], device=self.device) * self.ref_scale * dt
        self.v_ref += torch.clamp(self.vel_command_b - self.v_ref, -a, a)
        # 6) gait clock: frozen once settled, or `settle_timeout` s after the command went to zero
        dz = self._in_deadzone(self.vel_command_b)
        self._zero_time = torch.where(dz, self._zero_time + dt, torch.zeros_like(self._zero_time))
        settled = (d.root_lin_vel_b[:, :2].norm(dim=1) < c.settle_lin) & (d.root_ang_vel_b[:, 2].abs() < c.settle_ang) & self._both_feet_down()
        self.standing = dz & (self.standing | settled | (self._zero_time > c.settle_timeout))
        # start: standing -> moving puts the clock at the lift-off of a (random) leg, no wait for the frozen phase
        started = self._was_standing & ~self.standing
        if started.any():
            ph = torch.where(torch.rand(self.num_envs, device=self.device) < 0.5, c.start_phase, (c.start_phase + 0.5) % 1.0)
            self.phase = torch.where(started, ph, self.phase)
        self._was_standing = self.standing.clone()
        # drift references, low-pass velocity bias, approach rate
        self._update_drift(v, dt)
        # 7) transition windows -> labels; pushes inside windows (L4)
        self._update_windows(dt)
        if self.stage >= 3:
            self._window_push()
        # 8) steady tracking error (outside windows, moving commands) for the L1 gate
        steady = (self.t_since > c.window) & (self.source != SRC_NAV)
        if steady.any():
            e = (self.v_smooth[steady, :2] - self.vel_command_b[steady, :2]).norm(dim=1).mean()
            self.track_err_ema = 0.995 * self.track_err_ema + 0.005 * e
        self._flush()

    # ================================================================ segments
    def _decide(self, ids: torch.Tensor):
        c, n, dev = self.cfg, len(ids), self.device
        src = torch.multinomial(torch.tensor(c.source_probs, device=dev), n, replacement=True)
        allowed = self.stage_mask[self.stage]
        cell = torch.full((n,), -1, dtype=torch.long, device=dev)
        # STEP: hard (critic / grid weighted) or uniform (with explicit stops)
        step = src == SRC_STEP
        hard = step & (torch.rand(n, device=dev) < c.hard_frac)
        uni = step & ~hard
        if uni.any():
            m = int(uni.sum())
            u = torch.multinomial(allowed.float(), m, replacement=True)
            stop = torch.rand(m, device=dev) < c.stop_frac
            cell[uni] = torch.where(stop, torch.full_like(u, self._stop_cell), u)
        if hard.any():
            cell[hard] = self._hard_cells(ids[hard], allowed)
        cmd = torch.zeros(n, 3, device=dev)
        cmd[step] = self._sample_in_cell(cell[step])
        # SMOOTH / NAV: uniform target cell
        other = ~step
        if other.any():
            u = torch.multinomial(allowed.float(), int(other.sum()), replacement=True)
            cmd[other] = self._sample_in_cell(u)
        cmd[self._in_deadzone(cmd)] = 0.0
        self.next_cmd[ids], self.next_cell[ids], self.next_source[ids] = cmd, cell, src
        self.next_ready[ids] = True

    def _hard_cells(self, ids: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        """Pick target cells with weight p(1-p): Transition Critic if ready, else the measured grid success."""
        c, n, dev = self.cfg, len(ids), self.device
        fn = getattr(self._env, "_sl_tc_fn", None)
        if fn is not None and getattr(self._env, "_sl_tc_ready", False):
            K = c.num_candidates
            cand = torch.multinomial(allowed.float().expand(n, -1), K, replacement=True)  # (n, K)
            cmd = self._sample_in_cell(cand.flatten()).view(n, K, 3)
            p = fn(ids, self.vel_command_b[ids], cmd)  # (n, K) predicted success, no grad
            w = p * (1 - p) + 1e-3
            pick = torch.multinomial(w, 1).squeeze(1)
            self.stats["tc_pick_p"] = p.gather(1, pick[:, None]).mean().item()
            return cand.gather(1, pick[:, None]).squeeze(1)
        p = self.grid_succ[self.cur_bin(ids), self.phase_bin(ids)]  # (n, C)
        w = (p * (1 - p) + 1e-3) * allowed.float()
        return torch.multinomial(w, 1).squeeze(1)

    def _switch(self, ids: torch.Tensor):
        c, dev = self.cfg, self.device
        # no decision yet (can't happen, guard)
        nd = ids[~self.next_ready[ids]]
        if len(nd):
            self._decide(nd)
        old = self.vel_command_b[ids].clone()
        new, src, cell = self.next_cmd[ids], self.next_source[ids], self.next_cell[ids]
        self.prev_cmd[ids] = old
        dv = new - old
        self.switch_mag[ids] = dv[:, :2].norm(dim=1) + 0.5 * dv[:, 2].abs()
        self.t_since[ids] = 0.0
        self.source[ids] = src
        self.target[ids] = new
        self._base[ids] = new
        self._jitter[ids] = 0.0
        smooth = src == SRC_SMOOTH
        self.category[ids] = WALK
        self.vel_command_b[ids] = torch.where(smooth.unsqueeze(1), old, new)
        acc = torch.empty(len(ids), 2, device=dev)
        acc[:, 0].uniform_(*c.smooth_lin_acc_range)
        acc[:, 1].uniform_(*c.smooth_ang_acc_range)
        self._ramp_acc[ids] = acc
        # segment length
        u = lambda r: torch.empty(len(ids), device=dev).uniform_(*r)  # noqa: E731
        nav_range = c.nav_hold_range_fast if self.stage >= 2 else c.nav_hold_range
        hold = torch.where(src == SRC_STEP, u((c.window, c.window + c.step_extra_hold)), torch.where(smooth, u(c.smooth_hold_range), u(nav_range)))
        long = (src == SRC_STEP) & (torch.rand(len(ids), device=dev) < c.long_hold_prob)
        hold = torch.where(long, u(c.long_hold_range), hold)
        self.seg_left[ids] = hold
        self.next_ready[ids] = False
        self.preview_on[ids] = torch.rand(len(ids), device=dev) < c.preview_prob
        # open a labelled window for STEP switches
        step = ids[src == SRC_STEP]
        if len(step):
            self._open_window(step, old[src == SRC_STEP], new[src == SRC_STEP], cell[src == SRC_STEP])
            if self.stage >= 3:
                pushed = torch.rand(len(step), device=dev) < c.window_push_prob
                self._push_at[step] = torch.where(pushed, torch.empty(len(step), device=dev).uniform_(*c.window_push_time), torch.full((len(step),), -1.0, device=dev))

    def _evolve(self, dt: float):
        c = self.cfg
        sm = self.source == SRC_SMOOTH
        if sm.any():
            step = torch.stack([self._ramp_acc[:, 0], self._ramp_acc[:, 0], self._ramp_acc[:, 1]], 1) * dt
            delta = torch.clamp(self.target - self.vel_command_b, -step, step)
            self.vel_command_b[sm] += delta[sm]
            dz = sm & self._in_deadzone(self.vel_command_b) & self._in_deadzone(self.target)
            self.vel_command_b[dz] = 0.0
        nav = self.source == SRC_NAV
        if nav.any():
            redraw = nav & (torch.rand(self.num_envs, device=self.device) < c.jitter_hz * dt)
            amp = torch.tensor(c.jitter_amp, device=self.device)
            noise = (torch.rand(self.num_envs, 3, device=self.device) * 2 - 1) * amp
            self._jitter = torch.where(redraw.unsqueeze(1), noise, self._jitter)
            upd = nav
            if self.stage >= 3:  # L4: stale command updates (latency / dropped packets)
                upd = nav & (torch.rand(self.num_envs, device=self.device) < c.nav_update_prob)
            cmd = self._base + self._jitter
            cmd[self._in_deadzone(self._base)] = 0.0
            self.vel_command_b[upd] = cmd[upd]

    # ================================================================ drift references (v3)
    def _update_drift(self, v: torch.Tensor, dt: float):
        c, d = self.cfg, self.robot.data
        yaw = euler_xyz_from_quat(d.root_quat_w)[2]
        pos = d.root_pos_w[:, :2]
        cmd = self.vel_command_b
        track = (self.t_since < c.window) | self._ref_reset  # inside a window the references follow the robot
        self.psi_ref = torch.where(track, yaw, self.psi_ref + cmd[:, 2] * dt)
        cs, sn = torch.cos(self.psi_ref), torch.sin(self.psi_ref)
        vw = torch.stack([cs * cmd[:, 0] - sn * cmd[:, 1], sn * cmd[:, 0] + cs * cmd[:, 1]], 1)
        self.p_ref = torch.where(track.unsqueeze(1), pos, self.p_ref + vw * dt)
        self._drift_t = torch.where(track, torch.zeros_like(self._drift_t), self._drift_t + dt)
        self._ref_reset[:] = False
        self.head_err = _wrap(yaw - self.psi_ref)
        # deployable version: IMU yaw with a slow per-episode drift
        self.head_err_obs = (self.head_err + self._imu_drift * self._drift_t).clamp(-c.head_err_clip, c.head_err_clip)
        e = pos - self.p_ref
        self.path_err = torch.stack([cs * e[:, 0] + sn * e[:, 1], -sn * e[:, 0] + cs * e[:, 1]], 1)  # (along, cross)
        a = dt / c.bias_tau
        self.vel_err_lp = torch.where(track.unsqueeze(1), torch.zeros_like(self.vel_err_lp), self.vel_err_lp + a * (v - cmd - self.vel_err_lp))
        # approach rate towards the current command (same command on both sides: no jump at a switch), windows only
        w = torch.tensor([1.0, 1.0, 0.5], device=self.device)
        e_prev = ((self._v_prev - cmd) * w).norm(dim=1)
        e_now = ((self.v_smooth - cmd) * w).norm(dim=1)
        r = ((e_prev - e_now) / (dt * c.approach_norm)).clamp(-2.0, 2.0)
        self.approach = torch.where(self.in_window() & (self.t_since > dt + 1e-6), r, torch.zeros_like(r))
        self._v_prev = self.v_smooth.clone()
        self.v_lp += (dt / c.over_tau) * (v - self.v_lp)

    # ================================================================ labels
    def _open_window(self, ids, old, new, cell):
        hist = getattr(self._env, "_sl_hist", None)
        if hist is None:
            return
        if self.win_hist is None:
            self.win_hist = torch.zeros(self.num_envs, *hist.shape[1:], device=self.device)
        self.win_hist[ids] = hist[ids]
        self.win_open[ids] = True
        self.win_t[ids] = 0.0
        self.win_inband[ids] = 0.0
        self.win_tresp[ids] = -1.0
        self.win_risk[ids] = 0.0
        self.win_slip_n[ids] = 0.0
        self.win_prev[ids], self.win_new[ids] = old, new
        self.win_peak[ids] = 0.0
        self.win_cell[ids] = cell
        self.win_cur[ids] = self.cur_bin(ids)
        self.win_phase[ids] = self.phase_bin(ids)

    def _update_windows(self, dt: float):
        c = self.cfg
        o = self.win_open
        if not o.any():
            self.agility_bonus = torch.zeros_like(self.win_t)
            return
        self.win_t += dt * o
        inb = self.in_band(self.v_smooth, self.win_new) & o
        self.win_inband = torch.where(inb, self.win_inband + dt, torch.zeros_like(self.win_inband))
        hit = o & (self.win_tresp < 0) & (self.win_inband >= c.hold - 1e-6)
        self.win_tresp = torch.where(hit, self.win_t - self.win_inband, self.win_tresp)
        # R_agility (a): one-off bonus when the band is reached, inversely related to the response time
        self.agility_bonus = torch.where(hit, (1.0 - self.win_tresp / c.window).clamp(0, 1), torch.zeros_like(self.win_t))
        # risk = window mean (方案 4.3: "最大值或累计值" -> accumulated) of the worst normalised constraint cost
        b = torch.tensor(c.risk_norm, device=self.device)
        risk = (self.cstr[:, :4] / b).amax(1).clamp(0, 3)
        self.win_risk = torch.where(o, self.win_risk + risk * dt, self.win_risk)
        self.win_slip_n += (o & (self.cstr[:, 0] > c.severe_slip)).float()
        # overshoot along each changed axis, as a fraction of the change (on the low-passed velocity: gait sway excluded)
        dc = self.win_new - self.win_prev
        over = (self.v_lp - self.win_new) * dc.sign() / dc.abs().clamp(min=1e-3)
        self.win_peak = torch.where(o.unsqueeze(1), torch.maximum(self.win_peak, over), self.win_peak)
        done = (o & (self.win_t >= c.window - 1e-6)).nonzero().flatten()
        if len(done):
            ok = (self.win_tresp[done] >= 0) & (self.win_slip_n[done] < c.severe_slip_steps)
            dcd = (self.win_new[done] - self.win_prev[done]).abs()
            valid = dcd > torch.tensor(c.over_min_change, device=self.device)
            pk = self.win_peak[done].clamp(min=0) * valid
            cnt = valid.float().sum(0)
            mean_pk = pk.sum(0) / cnt.clamp(min=1)
            self.over_ema = torch.where(cnt > 0, self.over_ema + c.over_ema_rate * (mean_pk - self.over_ema), self.over_ema)
            t = torch.where(self.win_tresp[done] >= 0, self.win_tresp[done], torch.full_like(self.win_t[done], c.window))
            self._emit(done, ok, t, self.win_risk[done] / self.win_t[done].clamp(min=dt))

    def _emit(self, ids, success, t_resp, risk):
        if self.win_hist is None:
            return
        self._pending.append(
            {
                "hist": self.win_hist[ids].clone(),
                "c_prev": self.win_prev[ids].clone(),
                "c_new": self.win_new[ids].clone(),
                "success": success.float(),
                "t_resp": t_resp.clone(),
                "risk": risk.clone(),
                "cell": self.win_cell[ids].clone(),
                "cur": self.win_cur[ids].clone(),
                "phase": self.win_phase[ids].clone(),
            }
        )
        # grid statistics (fallback curriculum signal, stage gates)
        idx = (self.win_cur[ids], self.win_phase[ids], self.win_cell[ids])
        g = self.grid_succ[idx]
        self.grid_succ[idx] = g + self.cfg.grid_ema * (success.float() - g)
        self.grid_cnt.index_put_(idx, torch.ones_like(g), accumulate=True)
        self.win_open[ids] = False

    def _flush(self):
        ex = self._env.extras
        if self._pending:
            ex["sl_tc"] = {k: torch.cat([p[k] for p in self._pending]) for k in self._pending[0]}
            self._pending = []
        else:
            ex.pop("sl_tc", None)
        ex["sl_cstr"] = self.cstr

    def _window_push(self):
        c = self.cfg
        due = (self._push_at >= 0) & (self.t_since >= self._push_at)
        if due.any():
            ids = due.nonzero().flatten()
            vel = self.robot.data.root_vel_w[ids].clone()
            vel[:, :2] += torch.empty(len(ids), 2, device=self.device).uniform_(-c.window_push_vel, c.window_push_vel)
            self.robot.write_root_velocity_to_sim(vel, env_ids=ids)
            self._push_at[ids] = -1.0

    # ================================================================ constraints (raw measures)
    def _measure_constraints(self):
        d = self.robot.data
        sensor = self._env.scene.sensors[self.cfg.sensor_name]
        if self._feet_ids is None:
            self._feet_ids = sensor.find_bodies(self.cfg.feet_body_names)[0]
        if self._undesired_ids is None:
            self._undesired_ids, names = sensor.find_bodies(self.cfg.undesired_body_names)
            self._undesired_body_ids = self.robot.find_bodies(names, preserve_order=True)[0]
            self._feet_body_ids = self.robot.find_bodies(self.cfg.feet_body_names)[0]
            pj = self._env.action_manager.get_term("JointPositionAction")._joint_ids
            self._pj = pj if isinstance(pj, slice) else torch.as_tensor(pj, device=self.device)
        f = sensor.data.net_forces_w_history
        # slip: only feet in contact *now* (the 3-substep history also catches the lift-off, when the foot already moves)
        contact = sensor.data.net_forces_w[:, self._feet_ids].norm(dim=-1) > 1.0
        slip = (d.body_lin_vel_w[:, self._feet_body_ids, :2].norm(dim=-1) * contact).amax(1)
        tau = (d.computed_torque[:, self._pj].abs() / d.joint_effort_limits[:, self._pj]).amax(1)
        g = d.projected_gravity_b
        tilt = g[:, :2].norm(dim=1)
        angvel = d.root_ang_vel_b[:, :2].norm(dim=1)
        # non-foot body touching the *ground* (self-collisions, e.g. hand vs thigh, do not count)
        near = (d.body_pos_w[:, self._undesired_body_ids, 2] - self._env.scene.env_origins[:, 2:3]) < self.cfg.ground_contact_height
        bad_contact = ((f[:, :, self._undesired_ids].norm(dim=-1).amax(1) > 1.0) & near).any(1)
        low = (self.cfg.fall_height - d.root_pos_w[:, 2]).clamp(min=0) / 0.1
        fall = torch.maximum(bad_contact.float(), low)
        self.cstr = torch.stack([slip, tau, tilt, angvel, fall], 1)

    # ================================================================ curriculum stage (方案 4.5 表)
    def stage_score(self, stage: int) -> tuple[float, float]:
        """Mean grid success over the cells of `stage` that have samples, and the visited fraction."""
        m = self.stage_mask[stage]
        cnt = self.grid_cnt[:, :, m]
        seen = cnt >= self.cfg.gate_min_count
        if seen.sum() == 0:
            return 0.0, 0.0
        succ = (self.grid_succ[:, :, m] * seen).sum() / seen.sum()
        cell_seen = seen.any(0).any(0).float().mean()
        return succ.item(), cell_seen.item()

    def advance_stage(self) -> int:
        c = self.cfg
        self._stage_iters += 1
        if self.stage >= 3 or self._stage_iters < c.stage_min_iters:
            return self.stage
        if self.stage == 0:
            ok = self.track_err_ema.item() < c.l1_track_err and self.fall_ema.item() < c.l1_fall
        else:
            s, seen = self.stage_score(self.stage)
            ok = s > c.stage_success[self.stage] and seen > c.gate_min_coverage
        if ok:
            self.stage += 1
            self._stage_iters = 0
        return self.stage

    def advance_agility(self) -> torch.Tensor:
        """Agility ceiling curriculum, per axis: scale a_max up while transitions succeed and that axis does not overshoot."""
        c = self.cfg
        if self.stage < c.agility_min_stage:
            return self.ref_scale
        self._agi_iters += 1
        if self._agi_iters < c.agility_check_iters:
            return self.ref_scale
        self._agi_iters = 0
        s, _ = self.stage_score(self.stage)
        good = s > c.agility_up and self.fall_ema.item() < c.agility_max_fall
        bad = s < c.agility_down
        up = (self.over_ema < c.over_ok) & good
        down = (self.over_ema > c.over_bad) | bad
        f = c.agility_factor
        self.ref_scale = torch.where(
            down, (self.ref_scale / f).clamp(min=1.0), torch.where(up, (self.ref_scale * f).clamp(max=c.agility_max_scale), self.ref_scale)
        )
        return self.ref_scale

    # ================================================================ checkpoint state
    def state(self) -> dict:
        return {
            "stage": self.stage, "stage_iters": self._stage_iters, "ref_scale": self.ref_scale.tolist(), "agi_iters": self._agi_iters,
            "over_ema": self.over_ema.tolist(),
            "grid_succ": self.grid_succ.cpu(), "grid_cnt": self.grid_cnt.cpu(),
            "track_err_ema": self.track_err_ema.item(), "fall_ema": self.fall_ema.item(),
        }  # fmt: skip

    def load_state(self, s: dict):
        self.stage, self._stage_iters, self._agi_iters = s["stage"], s["stage_iters"], s["agi_iters"]
        self.ref_scale[:] = torch.as_tensor(s["ref_scale"], device=self.device, dtype=torch.float)  # v2: one scalar for all axes
        if "over_ema" in s:
            self.over_ema[:] = torch.as_tensor(s["over_ema"], device=self.device)
        if s["grid_succ"].shape == self.grid_succ.shape:  # v3 refined the grid: v2 statistics are dropped
            self.grid_succ[:] = s["grid_succ"].to(self.device)
            self.grid_cnt[:] = s["grid_cnt"].to(self.device)
        self.track_err_ema.fill_(s["track_err_ema"])
        self.fall_ema.fill_(s["fall_ema"])


@configclass
class TransitionCommandCfg(GaitVelocityCommandCfg):
    class_type: type = TransitionCommand
    limit_ranges: GaitVelocityCommandCfg.Ranges = MISSING
    source_probs: tuple[float, float, float] = (0.6, 0.2, 0.2)
    """(STEP, SMOOTH, NAV) 段来源概率（方案 5.2）。"""
    hard_frac: float = 0.6
    """STEP 中按难度加权采样的比例；其余 0.4 均匀（方案 4.5：保留 30-50% 均匀）。"""
    stop_frac: float = 0.2
    """均匀部分中显式的“停止”目标比例（测试矩阵的停止列）。"""
    num_candidates: int = 16
    preview_time: float = 0.3
    preview_prob: float = 0.5
    window: float = 1.5
    """Transition Critic 窗口 T_w（方案 5.4：1-1.5 s）。"""
    hold: float = 0.2
    eps_lin: float = 0.15
    eps_lin_rel: float = 0.1
    eps_yaw: float = 0.3
    eps_yaw_rel: float = 0.15
    eps_yaw_lin: float = 0.0
    """v2 为 0.15（偏航带随线速度放宽）；v3 去掉，否则高速时转不足被当作成功。"""
    severe_slip: float = 0.6
    severe_slip_steps: int = 3
    risk_norm: tuple[float, float, float, float] = (0.3, 3.0, 0.2, 1.5)
    """slip / torque / tilt / angvel 的名义上限，用于把风险归一化。"""
    fall_height: float = 0.55
    ground_contact_height: float = 0.25
    step_extra_hold: float = 1.5
    smooth_hold_range: tuple[float, float] = (2.0, 5.0)
    smooth_lin_acc_range: tuple[float, float] = (0.5, 1.5)
    smooth_ang_acc_range: tuple[float, float] = (1.0, 3.0)
    nav_hold_range: tuple[float, float] = (1.0, 2.0)
    nav_hold_range_fast: tuple[float, float] = (0.3, 1.0)
    nav_update_prob: float = 0.5
    jitter_hz: float = 10.0
    jitter_amp: tuple[float, float, float] = (0.05, 0.05, 0.1)
    first_segment_range: tuple[float, float] = (0.5, 2.0)
    window_scale: float = 0.15
    window_gait_scale: float = 0.0
    """转换窗口内步态时钟奖励的系数（v3：窗口内不约束落脚节律，允许急停 / 急转时打破节拍）。"""
    """转换窗口内平滑类正则的系数（v1 为 0.3；v2 放松以利于爆发性响应）。"""
    window_min_switch: float = 0.2
    window_push_prob: float = 0.3
    window_push_time: tuple[float, float] = (0.1, 0.6)
    window_push_vel: float = 0.4
    ref_lin_acc: float = 2.5
    ref_yaw_acc: float = 5.0
    """参考斜坡的初始 a_max；实际值 = 初始值 x ref_scale（敏捷上限课程）。"""
    agility_min_stage: int = 2
    """从 L3（全指令范围）开始提升 a_max。"""
    agility_check_iters: int = 100
    agility_up: float = 0.75
    agility_down: float = 0.65
    agility_max_fall: float = 0.03
    agility_factor: float = 1.15
    over_min_change: tuple[float, float, float] = (0.4, 0.3, 0.8)
    """只统计该轴变化量超过此值的切换的超调。"""
    over_ok: float = 0.10
    over_bad: float = 0.20
    over_tau: float = 0.35
    """超调测量用的低通时间常数（约半个步态周期）。v3a 前 1200 轮用 0.2 s 滑动平均，步态横摆 / 偏航摆动被算成超调
    （约 0.3），三个轴的 a_max 都被压回 1.0。"""
    over_ema_rate: float = 0.02
    agility_max_scale: float = 2.4
    """a_max 上限：线 6 m/s^2，偏航 12 rad/s^2。"""
    smooth_steps: int = 10
    long_hold_prob: float = 0.15
    long_hold_range: tuple[float, float] = (6.0, 10.0)
    bias_tau: float = 0.7
    """速度偏差低通时间常数（约一个步态周期，滤掉步态摆动）。"""
    head_err_clip: float = 0.5
    imu_yaw_drift: float = 0.01
    """航向误差输入上的 IMU 慢漂移（rad/s，每回合随机）。"""
    approach_norm: float = 2.5
    start_phase: float = 0.55
    """起步时步态相位跳到的值（左腿支撑结束 = 抬脚点；或右腿的对应相位）。"""
    settle_lin: float = 0.15
    settle_ang: float = 0.3
    settle_timeout: float = 0.8
    grid_ema: float = 0.05
    gate_min_count: int = 10
    gate_min_coverage: float = 0.7
    stage_min_iters: int = 200
    l1_track_err: float = 0.25
    l1_fall: float = 0.05
    stage_success: tuple[float, float, float, float] = (0.0, 0.8, 0.7, 1.0)
    """L2 -> L3 需要 L2 网格成功率 > 0.8，L3 -> L4 需要 > 0.7（方案 4.5 表）。"""
    sensor_name: str = "contact_forces"
    feet_body_names: str = ".*_ankle_roll_link"
    undesired_body_names: list[str] = ["(?!.*ankle.*).*"]
