"""
dwa_planner.py
==============
Forward-biased Dynamic Window Approach (DWA) local planner
with ordered fixed-base recovery yaw scanning.

Behavior:
  - Normal: sample forward/lateral body-frame velocities and execute best one
  - If stuck: start a recovery episode from a FIXED neutral yaw
  - Recovery tries an ordered sequence from the same base yaw:
      right 15 -> right 25 -> left 15 -> left 25
    (or mirrored if recovery_primary_side = left)
  - After each yaw attempt, resume forward motion
  - If still stuck, advance to the next candidate in the sequence
"""

import math
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import OccupancyGrid
from px4_msgs.msg import TrajectorySetpoint, VehicleLocalPosition
from std_msgs.msg import String


class DWAPlanner(Node):
    def __init__(self):
        super().__init__('dwa_planner')

        # ── Motion constraints ────────────────────────────────────── #
        self.declare_parameter('max_fwd_speed', 0.45)
        self.declare_parameter('max_lat_speed', 0.20)
        self.declare_parameter('max_accel', 0.30)
        self.declare_parameter('cruise_speed', 0.35)
        self.declare_parameter('takeoff_height', 1.50)

        # ── DWA sampling ─────────────────────────────────────────── #
        self.declare_parameter('v_samples', 7)
        self.declare_parameter('vy_samples', 5)
        self.declare_parameter('sim_time', 2.0)
        self.declare_parameter('sim_steps', 20)

        # ── Scoring weights ──────────────────────────────────────── #
        self.declare_parameter('w_goal', 3.5)
        self.declare_parameter('w_clearance', 1.5)
        self.declare_parameter('w_speed', 0.8)
        self.declare_parameter('w_smooth', 1.0)
        self.declare_parameter('w_lateral', 2.5)
        self.declare_parameter('w_heading', 1.5)

        # ── Safety ───────────────────────────────────────────────── #
        self.declare_parameter('hard_stop_dist', 0.55)
        self.declare_parameter('slow_zone_dist', 1.50)
        self.declare_parameter('goal_tolerance', 0.25)

        # ── Ordered recovery yaw scan ────────────────────────────── #
        self.declare_parameter('enable_recovery_yaw', True)
        self.declare_parameter('stuck_time_sec', 1.8)
        self.declare_parameter('min_progress_m', 0.06)

        # right -> [15,25] means: +15, +25, -15, -25
        # left  -> [15,25] means: -15, -25, +15, +25
        self.declare_parameter('recovery_primary_side', 'right')
        self.declare_parameter('recovery_yaw_levels_deg', [15.0, 25.0])

        self.declare_parameter('recovery_yaw_tol_deg', 4.0)
        self.declare_parameter('recovery_hold_max_sec', 2.0)
        self.declare_parameter('recovery_cooldown_sec', 1.0)
        self.declare_parameter('recovery_scan_dist_m', 2.0)
        self.declare_parameter('recovery_step_m', 0.10)

        self.V_MAX = float(self.get_parameter('max_fwd_speed').value)
        self.VY_MAX = float(self.get_parameter('max_lat_speed').value)
        self.A_MAX = float(self.get_parameter('max_accel').value)
        self.V_CRUISE = float(self.get_parameter('cruise_speed').value)
        self.ALT = float(self.get_parameter('takeoff_height').value)

        self.V_SMP = int(self.get_parameter('v_samples').value)
        self.VY_SMP = int(self.get_parameter('vy_samples').value)
        self.SIM_T = float(self.get_parameter('sim_time').value)
        self.SIM_S = int(self.get_parameter('sim_steps').value)

        self.W_G = float(self.get_parameter('w_goal').value)
        self.W_C = float(self.get_parameter('w_clearance').value)
        self.W_S = float(self.get_parameter('w_speed').value)
        self.W_SM = float(self.get_parameter('w_smooth').value)
        self.W_LAT = float(self.get_parameter('w_lateral').value)
        self.W_H = float(self.get_parameter('w_heading').value)

        self.HARD_STOP = float(self.get_parameter('hard_stop_dist').value)
        self.SLOW_ZONE = float(self.get_parameter('slow_zone_dist').value)
        self.GOAL_TOL = float(self.get_parameter('goal_tolerance').value)

        self.EN_REC = bool(self.get_parameter('enable_recovery_yaw').value)
        self.STUCK_T = float(self.get_parameter('stuck_time_sec').value)
        self.MIN_PROGRESS = float(self.get_parameter('min_progress_m').value)

        self.REC_PRIMARY_SIDE = str(
            self.get_parameter('recovery_primary_side').value
        ).lower()
        self.REC_LEVELS_DEG = [
            abs(float(x)) for x in self.get_parameter('recovery_yaw_levels_deg').value
        ]

        self.REC_YAW_TOL = math.radians(
            float(self.get_parameter('recovery_yaw_tol_deg').value)
        )
        self.REC_HOLD_MAX = float(self.get_parameter('recovery_hold_max_sec').value)
        self.REC_COOLDOWN = float(self.get_parameter('recovery_cooldown_sec').value)
        self.REC_SCAN_DIST = float(self.get_parameter('recovery_scan_dist_m').value)
        self.REC_STEP = float(self.get_parameter('recovery_step_m').value)

        # State
        self.pos = [0.0, 0.0, 0.0]
        self.vel_world = [0.0, 0.0]
        self.yaw = 0.0

        self.goal = None
        self.grid = None
        self.last_cmd = [0.0, 0.0]

        self.active = False
        self.blocked_cnt = 0
        self.have_pos = False
        self.last_wait_reason = None

        # FSM
        self.mode = 'FORWARD'   # FORWARD / RECOVERY_YAW
        self.commanded_yaw = None
        self.recovery_target_yaw = None
        self.recovery_start_time = None
        self.recovery_cooldown_until = 0.0

        # Ordered recovery episode state
        self.recovery_base_yaw = None
        self.recovery_seq_deg = []
        self.recovery_seq_index = 0
        self.recovery_episode_active = False

        # Progress tracking
        self.last_progress_check_time = None
        self.last_progress_dist = None

        # QoS
        px4_sub_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        px4_pub_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Subscribers
        self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            self.pos_cb,
            px4_sub_qos
        )

        self.create_subscription(
            OccupancyGrid,
            '/local_occupancy_grid',
            self.grid_cb,
            10
        )

        self.create_subscription(
            TrajectorySetpoint,
            '/mission/goal',
            self.goal_cb,
            10
        )

        # Publishers
        self.cmd_pub = self.create_publisher(
            TrajectorySetpoint,
            '/fmu/in/trajectory_setpoint',
            px4_pub_qos
        )

        self.status_pub = self.create_publisher(String, '/dwa/status', 10)

        self.create_timer(0.10, self.plan)
        self.get_logger().info(
            'DWA Planner ready (ordered fixed-base recovery: right15/right25/left15/left25).'
        )

    # ─── Callbacks ───────────────────────────────────────────────── #
    def pos_cb(self, msg: VehicleLocalPosition):
        self.pos = [msg.x, msg.y, msg.z]
        self.vel_world = [msg.vx, msg.vy]
        self.yaw = msg.heading
        self.have_pos = True

    def grid_cb(self, msg: OccupancyGrid):
        self.grid = msg

    def goal_cb(self, msg: TrajectorySetpoint):
        gx, gy = msg.position[0], msg.position[1]
        if not (math.isnan(gx) or math.isnan(gy)):
            new_goal = [gx, gy]
            if self.goal != new_goal:
                self.get_logger().info(f'New goal: ({gx:.2f}, {gy:.2f})')
                self.goal = new_goal
                self.active = True
                self.blocked_cnt = 0
                self.mode = 'FORWARD'
                self.commanded_yaw = self.yaw
                self.recovery_target_yaw = None
                self.recovery_start_time = None
                self.recovery_cooldown_until = 0.0
                self._reset_recovery_episode()
                self.last_progress_check_time = None
                self.last_progress_dist = None

    # ─── Main planning loop ──────────────────────────────────────── #
    def plan(self):
        reason = None
        if not self.have_pos:
            reason = 'WAIT_POS'
        elif self.goal is None:
            reason = 'WAIT_GOAL'
        elif not self.active:
            reason = 'INACTIVE'
        elif self.grid is None:
            reason = 'WAIT_GRID'

        if reason is not None:
            if reason != self.last_wait_reason:
                self.get_logger().warn(f'DWA not publishing: {reason}')
                self.last_wait_reason = reason
            return

        self.last_wait_reason = None

        dist = self._dist_to_goal()

        if dist < self.GOAL_TOL:
            self._publish_vel_world(0.0, 0.0, self.commanded_yaw)
            self.active = False
            self.mode = 'FORWARD'
            self._pub_status('GOAL_REACHED')
            self._reset_recovery_episode()
            self.get_logger().info(
                f'Goal reached at ({self.pos[0]:.2f}, {self.pos[1]:.2f})'
            )
            return

        if self.commanded_yaw is None:
            self.commanded_yaw = self.yaw

        if self.mode == 'RECOVERY_YAW':
            self._run_recovery_yaw()
            return

        self._run_forward(dist)

    # ─── Forward mode ────────────────────────────────────────────── #
    def _run_forward(self, dist: float):
        speed_cap = self._adaptive_speed(dist)
        dw = self._dynamic_window(speed_cap)
        best = self._best_sample(dw)

        front_clear = self._directional_clearance(
            self.commanded_yaw, self.REC_SCAN_DIST
        )

        stuck = self._update_stuck_state(dist)
        if stuck:
            self.get_logger().warn(
                f'STUCK detected: dist={dist:.2f}, front_clear={front_clear:.2f}, '
                f'cmd_yaw_deg={math.degrees(self.commanded_yaw):.1f}, '
                f'seq_idx={self.recovery_seq_index}/{len(self.recovery_seq_deg) if self.recovery_episode_active else 0}'
            )

        now = self._now_sec()

        if best is None:
            self.blocked_cnt += 1
            self._publish_vel_world(0.0, 0.0, self.commanded_yaw)
            self._pub_status('BLOCKED')

            if self.EN_REC and now >= self.recovery_cooldown_until:
                self._start_recovery('NO_FEASIBLE_TRAJ')
                return
            return

        if self.EN_REC and stuck and now >= self.recovery_cooldown_until:
            self._publish_vel_world(0.0, 0.0, self.commanded_yaw)
            self._start_recovery('STUCK')
            return

        self.blocked_cnt = 0
        v_fwd, v_lat = best
        self.last_cmd = [v_fwd, v_lat]

        vx_w, vy_w = self._body_to_world(v_fwd, v_lat, self.commanded_yaw)
        self._publish_vel_world(vx_w, vy_w, self.commanded_yaw)

        self._pub_status(
            f'OK mode=FORWARD vf={v_fwd:.2f} vl={v_lat:.2f} '
            f'vx={vx_w:.2f} vy={vy_w:.2f} dist={dist:.2f} '
            f'front_clr={front_clear:.2f}'
        )

        # DO NOT reset recovery episode here.
        # We want the sequence to continue:
        # right15 -> right25 -> left15 -> left25
        # from the SAME neutral yaw until the episode is exhausted
        # or a new mission/goal starts.

    # ─── Ordered recovery logic ──────────────────────────────────── #
    def _start_recovery(self, reason: str):
        # Start a recovery episode only once
        if not self.recovery_episode_active:
            self.recovery_base_yaw = (
                self.commanded_yaw if self.commanded_yaw is not None else self.yaw
            )

            if self.REC_PRIMARY_SIDE == 'right':
                self.recovery_seq_deg = []
                for d in self.REC_LEVELS_DEG:
                    self.recovery_seq_deg.append(+d)
                for d in self.REC_LEVELS_DEG:
                    self.recovery_seq_deg.append(-d)
            else:
                self.recovery_seq_deg = []
                for d in self.REC_LEVELS_DEG:
                    self.recovery_seq_deg.append(-d)
                for d in self.REC_LEVELS_DEG:
                    self.recovery_seq_deg.append(+d)

            self.recovery_seq_index = 0
            self.recovery_episode_active = True

            self.get_logger().warn(
                f'Starting recovery episode from neutral yaw '
                f'{math.degrees(self.recovery_base_yaw):.1f} deg, '
                f'sequence={self.recovery_seq_deg}'
            )

        # No more candidates left
        if self.recovery_seq_index >= len(self.recovery_seq_deg):
            self.get_logger().warn(
                f'Recovery requested ({reason}) but sequence exhausted.'
            )
            self._pub_status('RECOVERY_FAIL')
            self.recovery_cooldown_until = self._now_sec() + self.REC_COOLDOWN
            self._reset_recovery_episode()
            return

        dyaw_deg = self.recovery_seq_deg[self.recovery_seq_index]
        self.recovery_seq_index += 1

        self.recovery_target_yaw = self._wrap_angle(
            self.recovery_base_yaw + math.radians(dyaw_deg)
        )
        self.recovery_start_time = self._now_sec()
        self.mode = 'RECOVERY_YAW'

        self.get_logger().warn(
            f'Entering RECOVERY_YAW ({reason}) -> try dyaw={dyaw_deg:.1f} deg '
            f'from base={math.degrees(self.recovery_base_yaw):.1f} deg, '
            f'target={math.degrees(self.recovery_target_yaw):.1f} deg'
        )
        self._pub_status(
            f'RECOVERY_START dyaw_deg={dyaw_deg:.1f} '
            f'target_yaw_deg={math.degrees(self.recovery_target_yaw):.1f}'
        )

    def _run_recovery_yaw(self):
        if self.recovery_target_yaw is None:
            self.mode = 'FORWARD'
            return

        yaw_err = self._wrap_angle(self.recovery_target_yaw - self.yaw)
        elapsed = self._now_sec() - self.recovery_start_time

        self._publish_vel_world(0.0, 0.0, self.recovery_target_yaw)
        self._pub_status(
            f'RECOVERY_YAW err_deg={math.degrees(yaw_err):.1f} '
            f'target_deg={math.degrees(self.recovery_target_yaw):.1f}'
        )

        if abs(yaw_err) < self.REC_YAW_TOL:
            self.commanded_yaw = self.recovery_target_yaw
            self.recovery_target_yaw = None
            self.recovery_start_time = None
            self.recovery_cooldown_until = self._now_sec() + self.REC_COOLDOWN
            self.mode = 'FORWARD'
            self.blocked_cnt = 0
            self.last_progress_check_time = None
            self.last_progress_dist = None

            # Keep the same neutral yaw for the whole recovery episode.
            self.get_logger().info(
                f'Recovery yaw reached. Resume FORWARD at '
                f'{math.degrees(self.commanded_yaw):.1f} deg'
            )
            return

        if elapsed > self.REC_HOLD_MAX:
            self.commanded_yaw = self.recovery_target_yaw
            self.recovery_target_yaw = None
            self.recovery_start_time = None
            self.recovery_cooldown_until = self._now_sec() + self.REC_COOLDOWN
            self.mode = 'FORWARD'
            self.blocked_cnt = 0
            self.last_progress_check_time = None
            self.last_progress_dist = None

            self.get_logger().warn(
                'Recovery yaw timeout. Proceeding with commanded yaw anyway.'
            )

    def _reset_recovery_episode(self):
        self.recovery_base_yaw = None
        self.recovery_seq_deg = []
        self.recovery_seq_index = 0
        self.recovery_episode_active = False

    # ─── Adaptive speed ──────────────────────────────────────────── #
    def _adaptive_speed(self, dist_to_goal: float) -> float:
        clearance = self._clearance_at(self.pos[0], self.pos[1])

        if clearance <= self.HARD_STOP:
            obs_factor = 0.0
        elif clearance < self.SLOW_ZONE:
            t = (clearance - self.HARD_STOP) / max(1e-6, (self.SLOW_ZONE - self.HARD_STOP))
            obs_factor = max(0.15, t)
        else:
            obs_factor = 1.0

        goal_factor = min(1.0, dist_to_goal / 2.0)
        return self.V_CRUISE * min(obs_factor, goal_factor)

    # ─── Coordinate helpers ──────────────────────────────────────── #
    def _world_to_body(self, vx_w: float, vy_w: float, yaw: float):
        c = math.cos(yaw)
        s = math.sin(yaw)
        v_fwd = c * vx_w + s * vy_w
        v_lat = -s * vx_w + c * vy_w
        return v_fwd, v_lat

    def _body_to_world(self, v_fwd: float, v_lat: float, yaw: float):
        c = math.cos(yaw)
        s = math.sin(yaw)
        vx_w = c * v_fwd - s * v_lat
        vy_w = s * v_fwd + c * v_lat
        return vx_w, vy_w

    @staticmethod
    def _wrap_angle(a: float) -> float:
        return math.atan2(math.sin(a), math.cos(a))

    def _dist_to_goal(self) -> float:
        return math.hypot(self.pos[0] - self.goal[0], self.pos[1] - self.goal[1])

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ─── Dynamic window in BODY frame ────────────────────────────── #
    def _dynamic_window(self, speed_cap: float) -> dict:
        dt = 0.10

        cur_vf, cur_vl = self._world_to_body(
            self.vel_world[0], self.vel_world[1], self.commanded_yaw
        )

        vf_min = max(0.0, cur_vf - self.A_MAX * dt)
        vf_max = min(speed_cap, cur_vf + self.A_MAX * dt)

        vl_min = max(-self.VY_MAX, cur_vl - self.A_MAX * dt)
        vl_max = min(self.VY_MAX, cur_vl + self.A_MAX * dt)

        return {
            'vf': np.linspace(vf_min, vf_max, self.V_SMP),
            'vl': np.linspace(vl_min, vl_max, self.VY_SMP),
        }

    # ─── Sample best command ─────────────────────────────────────── #
    def _best_sample(self, dw: dict):
        best_score = -np.inf
        best_cmd = None

        for v_fwd in dw['vf']:
            for v_lat in dw['vl']:
                traj = self._rollout(v_fwd, v_lat)
                score = self._score(traj, v_fwd, v_lat)
                if score > best_score:
                    best_score = score
                    best_cmd = (v_fwd, v_lat)

        return best_cmd if best_score > -np.inf else None

    # ─── Trajectory rollout in WORLD frame from BODY command ─────── #
    def _rollout(self, v_fwd: float, v_lat: float) -> list:
        dt = self.SIM_T / self.SIM_S
        x, y = self.pos[0], self.pos[1]
        vx_w, vy_w = self._body_to_world(v_fwd, v_lat, self.commanded_yaw)

        traj = [(x, y)]
        for _ in range(self.SIM_S):
            x += vx_w * dt
            y += vy_w * dt
            traj.append((x, y))
        return traj

    # ─── Scoring ─────────────────────────────────────────────────── #
    def _score(self, traj: list, v_fwd: float, v_lat: float) -> float:
        for px, py in traj:
            if self._is_occupied(px, py):
                return -np.inf

        ex, ey = traj[-1]

        d0 = math.hypot(traj[0][0] - self.goal[0], traj[0][1] - self.goal[1])
        d1 = math.hypot(ex - self.goal[0], ey - self.goal[1])
        goal_score = (d0 - d1) / (self.SIM_T + 1e-6)

        pts = traj[::4]
        clrs = [self._clearance_at(px, py) for px, py in pts]
        clr_score = float(np.mean(clrs)) if clrs else 0.0

        spd_score = v_fwd / (self.V_MAX + 1e-6)
        lat_penalty = abs(v_lat) / (self.VY_MAX + 1e-6)

        vx_w, vy_w = self._body_to_world(v_fwd, v_lat, self.commanded_yaw)
        vel_norm = math.hypot(vx_w, vy_w)
        goal_dx = self.goal[0] - self.pos[0]
        goal_dy = self.goal[1] - self.pos[1]
        goal_norm = math.hypot(goal_dx, goal_dy)

        if vel_norm > 1e-6 and goal_norm > 1e-6:
            heading_score = (vx_w * goal_dx + vy_w * goal_dy) / (vel_norm * goal_norm)
        else:
            heading_score = 0.0

        smt_score = -(
            abs(v_fwd - self.last_cmd[0]) +
            abs(v_lat - self.last_cmd[1])
        )

        return (
            self.W_G * goal_score +
            self.W_C * clr_score +
            self.W_S * spd_score +
            self.W_H * heading_score +
            self.W_SM * smt_score -
            self.W_LAT * lat_penalty
        )

    # ─── Progress / stuck logic ──────────────────────────────────── #
    def _update_stuck_state(self, dist: float) -> bool:
        now = self._now_sec()

        if self.last_progress_check_time is None:
            self.last_progress_check_time = now
            self.last_progress_dist = dist
            return False

        dt = now - self.last_progress_check_time
        if dt < self.STUCK_T:
            return False

        progress = self.last_progress_dist - dist
        self.last_progress_check_time = now
        self.last_progress_dist = dist

        return progress < self.MIN_PROGRESS

    # ─── Grid queries ────────────────────────────────────────────── #
    def _grid_cell(self, wx: float, wy: float):
        if self.grid is None:
            return None

        res = self.grid.info.resolution
        ox = self.grid.info.origin.position.x
        oy = self.grid.info.origin.position.y
        W = self.grid.info.width
        H = self.grid.info.height

        gx = int((wx - ox) / res)
        gy = int((wy - oy) / res)

        if 0 <= gx < W and 0 <= gy < H:
            return gx, gy
        return None

    def _is_occupied(self, wx: float, wy: float) -> bool:
        cell = self._grid_cell(wx, wy)
        if cell is None:
            return False
        gx, gy = cell
        W = self.grid.info.width
        return self.grid.data[gy * W + gx] > 50

    def _clearance_at(self, wx: float, wy: float) -> float:
        if self.grid is None:
            return 5.0

        res = self.grid.info.resolution
        W = self.grid.info.width
        H = self.grid.info.height
        cell = self._grid_cell(wx, wy)
        if cell is None:
            return 5.0

        cx, cy = cell
        for r in range(1, 35):
            for dx in range(-r, r + 1):
                dy_iter = ([-r, r] if abs(dx) < r else range(-r, r + 1))
                for dy in dy_iter:
                    gx, gy = cx + dx, cy + dy
                    if 0 <= gx < W and 0 <= gy < H:
                        if self.grid.data[gy * W + gx] > 50:
                            return r * res
        return 3.5

    def _directional_clearance(self, yaw_dir: float, max_dist: float) -> float:
        d = 0.0
        while d <= max_dist:
            x = self.pos[0] + d * math.cos(yaw_dir)
            y = self.pos[1] + d * math.sin(yaw_dir)
            if self._is_occupied(x, y):
                return d
            d += self.REC_STEP
        return max_dist

    # ─── Publishers ──────────────────────────────────────────────── #
    def _publish_vel_world(self, vx: float, vy: float, yaw_cmd: float | None = None):
        sp = TrajectorySetpoint()
        sp.timestamp = self.get_clock().now().nanoseconds // 1000
        sp.position = [float('nan'), float('nan'), -self.ALT]
        sp.velocity = [float(vx), float(vy), 0.0]
        sp.acceleration = [float('nan'), float('nan'), float('nan')]
        sp.jerk = [float('nan'), float('nan'), float('nan')]
        sp.yaw = float(yaw_cmd) if yaw_cmd is not None else float('nan')
        sp.yawspeed = float('nan')
        self.cmd_pub.publish(sp)

    def _pub_status(self, s: str):
        msg = String()
        msg.data = s
        self.status_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = DWAPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()