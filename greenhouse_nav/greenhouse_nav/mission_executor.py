"""
mission_executor.py
===================
Air-start mission controller for: forward 10 m -> done.

Phase flow:
  IDLE -> FORWARD -> DONE

Behavior:
  - Assumes vehicle is already airborne and stable
  - Does NOT arm
  - Does NOT take off
  - Does NOT land
  - Requests OFFBOARD mode only
  - Locks current pose and heading as mission start
  - Sends one forward goal to the planner
  - Holds position after reaching the goal

Key behavior in this version:
  - Mission goal is generated along CURRENT YAW direction
    (true "fly forward 10 m"), not world +X
  - No U-turn
  - No return
  - Continues publishing Offboard heartbeat at 10 Hz
"""

import math
import time
from enum import Enum, auto

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from px4_msgs.msg import (
    TrajectorySetpoint,
    VehicleLocalPosition,
    OffboardControlMode,
    VehicleCommand,
)
from std_msgs.msg import String


class Phase(Enum):
    IDLE = auto()
    FORWARD = auto()
    DONE = auto()


class MissionExecutor(Node):
    def __init__(self):
        super().__init__('mission_executor')

        # Mission parameters
        self.declare_parameter('takeoff_height', 1.50)
        self.declare_parameter('mission_distance', 10.0)
        self.declare_parameter('position_tol', 0.30)
        self.declare_parameter('hover_settle_sec', 2.0)
        self.declare_parameter('offboard_wait_sec', 1.0)
        self.declare_parameter('planner_goal_topic', '/mission/goal')

        self.ALT = float(self.get_parameter('takeoff_height').value)
        self.DIST = float(self.get_parameter('mission_distance').value)
        self.POS_TOL = float(self.get_parameter('position_tol').value)
        self.HOV_SETT = float(self.get_parameter('hover_settle_sec').value)
        self.OFFBOARD_WAIT = float(self.get_parameter('offboard_wait_sec').value)
        self.PLANNER_GOAL_TOPIC = str(self.get_parameter('planner_goal_topic').value)

        # PX4 subscriptions from /fmu/out/*
        px4_sub_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # PX4 publishers to /fmu/in/*
        px4_pub_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # PX4 publishers
        self.ocm_pub = self.create_publisher(
            OffboardControlMode,
            '/fmu/in/offboard_control_mode',
            px4_pub_qos
        )

        self.sp_pub = self.create_publisher(
            TrajectorySetpoint,
            '/fmu/in/trajectory_setpoint',
            px4_pub_qos
        )

        self.cmd_pub = self.create_publisher(
            VehicleCommand,
            '/fmu/in/vehicle_command',
            px4_pub_qos
        )

        # Planner goal publisher
        self.goal_pub = self.create_publisher(
            TrajectorySetpoint,
            self.PLANNER_GOAL_TOPIC,
            10
        )

        # Status publisher
        self.status_pub = self.create_publisher(String, '/mission/status', 10)

        # PX4 subscriptions
        self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            self.pos_cb,
            px4_sub_qos
        )

        # State
        self.pos = [0.0, 0.0, 0.0]
        self.yaw = 0.0
        self.have_pos = False

        self.phase = Phase.IDLE
        self.phase_t = time.time()

        self.start_xy = [0.0, 0.0]
        self.goal_xy = [0.0, 0.0]
        self.hold_yaw = 0.0

        self.offboard_requested = False
        self.offboard_request_time = 0.0

        self.loop_dt = 0.10  # 10 Hz
        self.create_timer(self.loop_dt, self.loop)

        self.get_logger().info(
            f'Air-start MissionExecutor ready: alt={self.ALT}m  '
            f'dist={self.DIST}m  tol={self.POS_TOL}m  '
            f'planner_goal_topic={self.PLANNER_GOAL_TOPIC}'
        )

    # ────────────────────────────────────────────────────────────── #
    # Callbacks
    # ────────────────────────────────────────────────────────────── #
    def pos_cb(self, msg: VehicleLocalPosition):
        self.pos = [msg.x, msg.y, msg.z]
        self.yaw = msg.heading
        self.have_pos = True

    # ────────────────────────────────────────────────────────────── #
    # Helpers
    # ────────────────────────────────────────────────────────────── #
    def _dist_to(self, x: float, y: float) -> float:
        return math.hypot(self.pos[0] - x, self.pos[1] - y)

    def _send_cmd(self, cmd: int, p1: float = 0.0, p2: float = 0.0):
        msg = VehicleCommand()
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        msg.command = int(cmd)
        msg.param1 = float(p1)
        msg.param2 = float(p2)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.cmd_pub.publish(msg)

    def _heartbeat(self, use_position: bool = True):
        """
        Publish Offboard heartbeat continuously.

        FORWARD is delegated to planner, so advertise velocity control.
        IDLE / DONE use direct position hold.
        """
        msg = OffboardControlMode()
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        msg.position = bool(use_position)
        msg.velocity = bool(not use_position)
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.ocm_pub.publish(msg)

    def _pos_setpoint(self, x: float, y: float, z_ned: float, yaw: float):
        sp = TrajectorySetpoint()
        sp.timestamp = self.get_clock().now().nanoseconds // 1000
        sp.position = [float(x), float(y), float(z_ned)]
        sp.velocity = [float('nan'), float('nan'), float('nan')]
        sp.acceleration = [float('nan'), float('nan'), float('nan')]
        sp.jerk = [float('nan'), float('nan'), float('nan')]
        sp.yaw = float(yaw)
        sp.yawspeed = float('nan')
        self.sp_pub.publish(sp)

    def _send_goal(self, x: float, y: float):
        """
        Send planner goal.
        Height is fixed at mission altitude (NED negative).
        """
        sp = TrajectorySetpoint()
        sp.timestamp = self.get_clock().now().nanoseconds // 1000
        sp.position = [float(x), float(y), -float(self.ALT)]
        sp.velocity = [float('nan'), float('nan'), float('nan')]
        sp.acceleration = [float('nan'), float('nan'), float('nan')]
        sp.jerk = [float('nan'), float('nan'), float('nan')]
        sp.yaw = float('nan')
        sp.yawspeed = float('nan')
        self.goal_pub.publish(sp)

    def _pub_status(self, s: str):
        msg = String()
        msg.data = f'[{self.phase.name}] {s}'
        self.status_pub.publish(msg)
        self.get_logger().info(msg.data, throttle_duration_sec=1.0)

    # ────────────────────────────────────────────────────────────── #
    # Main loop
    # ────────────────────────────────────────────────────────────── #
    def loop(self):
        if not self.have_pos:
            self.get_logger().warn(
                'Waiting for /fmu/out/vehicle_local_position_v1...',
                throttle_duration_sec=2.0
            )
            return

        # Always publish heartbeat at loop rate
        use_position = self.phase in (Phase.IDLE, Phase.DONE)
        self._heartbeat(use_position=use_position)

        # ── IDLE: hold in air, request OFFBOARD, then start FORWARD ── #
        if self.phase == Phase.IDLE:
            # Hold current pose so PX4 sees a valid offboard stream
            self._pos_setpoint(self.pos[0], self.pos[1], self.pos[2], self.yaw)

            elapsed = time.time() - self.phase_t

            # Let PX4 receive stable heartbeat + setpoint before switching mode
            if elapsed > self.HOV_SETT and not self.offboard_requested:
                self.get_logger().info('Requesting OFFBOARD mode (no arm)...')
                self._send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                self.offboard_requested = True
                self.offboard_request_time = time.time()
                return

            # After OFFBOARD request, keep holding briefly, then start mission
            if self.offboard_requested and (time.time() - self.offboard_request_time) > self.OFFBOARD_WAIT:
                self.start_xy = [self.pos[0], self.pos[1]]
                self.hold_yaw = self.yaw

                # True forward goal: DIST meters along current heading
                self.goal_xy = [
                    self.pos[0] + self.DIST * math.cos(self.hold_yaw),
                    self.pos[1] + self.DIST * math.sin(self.hold_yaw)
                ]

                self.get_logger().info(
                    f'Mission start locked at ({self.pos[0]:.2f}, {self.pos[1]:.2f}, {self.pos[2]:.2f}), '
                    f'yaw={math.degrees(self.hold_yaw):.1f} deg. '
                    f'Forward goal = ({self.goal_xy[0]:.2f}, {self.goal_xy[1]:.2f})'
                )

                self.phase = Phase.FORWARD
                self.phase_t = time.time()

        # ── FORWARD: planner handles the motion ── #
        elif self.phase == Phase.FORWARD:
            self._send_goal(*self.goal_xy)
            self._pub_status(f'forward dist={self._dist_to(*self.goal_xy):.2f} m')

            if self._dist_to(*self.goal_xy) < self.POS_TOL:
                self.get_logger().info('Forward goal reached. Mission complete, switching to HOLD.')
                self.phase = Phase.DONE
                self.phase_t = time.time()

        # ── DONE: hold final position ── #
        elif self.phase == Phase.DONE:
            self._pos_setpoint(self.pos[0], self.pos[1], self.pos[2], self.hold_yaw)
            self._pub_status('holding at final position')


def main(args=None):
    rclpy.init(args=args)
    node = MissionExecutor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Mission interrupted by user.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()