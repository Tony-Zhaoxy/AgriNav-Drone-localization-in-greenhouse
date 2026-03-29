"""
marker_pose_bridge.py
=====================
VIO backup / absolute-position correction using known-position ArUco markers.

When OpenVINS is running normally (publishing /poseimu), this node stays
silent.  When VIO goes silent for longer than ``vio_fallback_timeout_sec``,
this node activates: it computes the drone's absolute NED position from
ArUco solvePnP detections combined with a YAML marker world map, and
publishes that position to PX4 EKF2 via uXRCE-DDS.

Frame conventions:
  Camera optical : x=right, y=down,    z=forward
  Body FRD       : x=forward, y=right, z=down
  World NED      : x=North, y=East,    z=Down

The camera is tilted downward by ``camera_tilt_deg`` from the body x-axis
(positive tilt = nose-down look).

NED origin: same as vio_bridge, i.e. the drone position at the moment
VIO first initialises (should be while hovering near marker ID 0).
Marker NED positions in the map file must use the same origin.

Topic map:
  SUB  /marker/pose                       (geometry_msgs/PoseStamped)
       frame_id encodes the marker ID as a decimal string.
  SUB  /poseimu                           (geometry_msgs/PoseWithCovarianceStamped)
       VIO health heartbeat for OpenVINS backend.
  SUB  /orb_slam3/camera_pose             (geometry_msgs/PoseStamped)
       VIO health heartbeat for ORB-SLAM3 backend (data ignored, timestamp only).
  SUB  /fmu/out/vehicle_local_position_v1 (px4_msgs/VehicleLocalPosition)
       Provides current heading so FRD→NED rotation is accurate.
  PUB  /fmu/in/vehicle_visual_odometry    (px4_msgs/VehicleOdometry)
  PUB  /marker_bridge/status              (std_msgs/String)   JSON heartbeat

Both VIO health subscriptions update the same _last_vio_time, so the bridge
works correctly with either vio_backend without any parameter change.
"""

import json
import math
import os

import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import String
from px4_msgs.msg import VehicleOdometry, VehicleLocalPosition


class MarkerPoseBridge(Node):
    """Publishes VehicleOdometry corrections from ArUco detections when VIO is lost."""

    def __init__(self):
        super().__init__('marker_pose_bridge')

        # ── Parameters ─────────────────────────────────────────────────── #
        self.declare_parameter('camera_tilt_deg',          10.0)
        self.declare_parameter('vio_fallback_timeout_sec',  0.5)
        self.declare_parameter('max_marker_dist_m',         4.0)
        self.declare_parameter('pos_variance',              0.05)
        self.declare_parameter('pos_variance_d',            0.25)
        self.declare_parameter('rot_variance',              0.20)
        self.declare_parameter('marker_map_file',           '')

        tilt_deg = float(self.get_parameter('camera_tilt_deg').value)
        self.TILT_RAD    = math.radians(tilt_deg)
        self.VIO_TIMEOUT = float(self.get_parameter('vio_fallback_timeout_sec').value)
        self.MAX_DIST    = float(self.get_parameter('max_marker_dist_m').value)
        self.POS_VAR     = float(self.get_parameter('pos_variance').value)
        self.POS_VAR_D   = float(self.get_parameter('pos_variance_d').value)
        self.ROT_VAR     = float(self.get_parameter('rot_variance').value)

        # ── Marker world map ─────────────────────────────────────────── #
        map_file = str(self.get_parameter('marker_map_file').value)
        self._marker_map: dict = {}     # int -> np.array([N, E, D])
        if map_file and os.path.isfile(map_file):
            self._load_marker_map(map_file)
        else:
            self.get_logger().warn(
                f'marker_map_file not set or not found: "{map_file}". '
                'Marker pose corrections disabled.'
            )

        # ── QoS profiles ─────────────────────────────────────────────── #
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.VOLATILE,
            depth=10,
        )

        # ── Subscriptions ────────────────────────────────────────────── #
        self.create_subscription(
            PoseStamped,
            '/marker/pose',
            self._marker_pose_cb,
            sensor_qos,
        )
        # Monitor BOTH VIO backends for health.
        # OpenVINS publishes PoseWithCovarianceStamped on /poseimu.
        # ORB-SLAM3 publishes PoseStamped on /orb_slam3/camera_pose.
        # Both callbacks touch the same _last_vio_time so the bridge
        # works with either backend without any configuration change.
        self.create_subscription(
            PoseWithCovarianceStamped,
            '/poseimu',
            self._vio_health_cb,
            10,
        )
        self.create_subscription(
            PoseStamped,
            '/orb_slam3/camera_pose',
            self._orb_health_cb,
            10,
        )
        self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            self._local_pos_cb,
            px4_qos,
        )

        # ── Publishers ───────────────────────────────────────────────── #
        self.odom_pub = self.create_publisher(
            VehicleOdometry,
            '/fmu/in/vehicle_visual_odometry',
            px4_qos,
        )
        self.status_pub = self.create_publisher(String, '/marker_bridge/status', 10)

        # ── State ────────────────────────────────────────────────────── #
        self._last_vio_time: float = 0.0
        self._heading: float = 0.0          # NED heading, radians
        self._heading_valid: bool = False
        self._active: bool = False
        self._pub_count: int = 0

        self.create_timer(1.0, self._status_cb)

        self.get_logger().info(
            f'MarkerPoseBridge ready | tilt={tilt_deg:.1f}° | '
            f'vio_timeout={self.VIO_TIMEOUT}s | max_dist={self.MAX_DIST}m | '
            f'markers: {sorted(self._marker_map.keys())}'
        )

    # ──────────────────────────────────────────────────────────────── #
    # Map loader
    # ──────────────────────────────────────────────────────────────── #
    def _load_marker_map(self, path: str):
        try:
            with open(path, 'r') as f:
                data = yaml.safe_load(f)
            for mid, entry in data.get('markers', {}).items():
                ned = entry.get('ned', [0.0, 0.0, 0.0])
                self._marker_map[int(mid)] = np.array(ned, dtype=np.float64)
            self.get_logger().info(
                f'Loaded {len(self._marker_map)} markers from {path}: '
                f'{sorted(self._marker_map.keys())}'
            )
        except Exception as exc:
            self.get_logger().error(f'Failed to load marker map "{path}": {exc}')

    # ──────────────────────────────────────────────────────────────── #
    # Subscriptions
    # ──────────────────────────────────────────────────────────────── #
    def _vio_health_cb(self, _msg: PoseWithCovarianceStamped):
        """Touch the VIO timestamp on every OpenVINS /poseimu message."""
        self._last_vio_time = self.get_clock().now().nanoseconds * 1e-9

    def _orb_health_cb(self, _msg: PoseStamped):
        """Touch the VIO timestamp on every ORB-SLAM3 /orb_slam3/camera_pose message."""
        self._last_vio_time = self.get_clock().now().nanoseconds * 1e-9

    def _local_pos_cb(self, msg: VehicleLocalPosition):
        """Cache current heading from PX4 EKF2 (magnetometer + VIO fusion)."""
        if math.isfinite(msg.heading):
            self._heading = float(msg.heading)
            self._heading_valid = True

    def _marker_pose_cb(self, msg: PoseStamped):
        """Compute and publish absolute NED position when VIO is lost."""

        # Decode marker ID encoded in frame_id
        try:
            marker_id = int(msg.header.frame_id)
        except ValueError:
            return

        # Only process markers in our world map
        if marker_id not in self._marker_map:
            return

        # Check VIO health — stay silent while VIO is running
        now = self.get_clock().now().nanoseconds * 1e-9
        vio_age = now - self._last_vio_time if self._last_vio_time > 0.0 else float('inf')
        if vio_age < self.VIO_TIMEOUT:
            self._active = False
            return

        self._active = True

        # tvec in camera optical frame: x=right, y=down, z=forward
        tvec = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z,
        ], dtype=np.float64)

        dist = float(np.linalg.norm(tvec))
        if not (0.1 <= dist <= self.MAX_DIST):
            self.get_logger().warn(
                f'Marker {marker_id} dist={dist:.2f}m outside [0.1, {self.MAX_DIST}]m — skip',
                throttle_duration_sec=2.0,
            )
            return

        # ── Optical → body FRD  (camera pitched down by tilt_deg) ─── #
        #
        # With camera tilted forward-down by angle t:
        #   body_fwd   = +opt_z * cos(t) - opt_y * sin(t)
        #   body_right = +opt_x
        #   body_down  = +opt_z * sin(t) + opt_y * cos(t)
        #
        cos_t = math.cos(self.TILT_RAD)
        sin_t = math.sin(self.TILT_RAD)
        marker_frd = np.array([
             tvec[2] * cos_t - tvec[1] * sin_t,   # forward
             tvec[0],                               # right
             tvec[2] * sin_t + tvec[1] * cos_t,   # down
        ])

        # tvec = marker relative to camera in optical frame.
        # drone (camera) relative to marker in FRD = -marker_frd
        drone_rel_marker_frd = -marker_frd

        # ── FRD → NED using drone heading ────────────────────────── #
        if not self._heading_valid:
            self.get_logger().warn(
                'Heading not yet available from PX4 — using 0.0 rad',
                throttle_duration_sec=5.0,
            )
        psi = self._heading
        cos_psi = math.cos(psi)
        sin_psi = math.sin(psi)
        # R_ned_frd: rotates a vector from FRD to NED
        R_ned_frd = np.array([
            [cos_psi, -sin_psi, 0.0],
            [sin_psi,  cos_psi, 0.0],
            [0.0,      0.0,     1.0],
        ])

        p_marker_ned = self._marker_map[marker_id]
        drone_ned = p_marker_ned + R_ned_frd @ drone_rel_marker_frd

        # ── Build VehicleOdometry message ────────────────────────── #
        odom = VehicleOdometry()
        odom.timestamp        = self.get_clock().now().nanoseconds // 1000
        odom.timestamp_sample = odom.timestamp
        odom.pose_frame       = VehicleOdometry.POSE_FRAME_NED

        odom.position          = drone_ned.tolist()
        odom.position_variance = [self.POS_VAR, self.POS_VAR, self.POS_VAR_D]

        # Yaw-only quaternion [w, x, y, z]; large rot_variance lets EKF2
        # prefer its own magnetometer-derived heading over this.
        odom.q                    = self._yaw_to_quat_wxyz(psi)
        odom.orientation_variance = [self.ROT_VAR, self.ROT_VAR, self.ROT_VAR]

        # No velocity from a single-frame observation
        odom.velocity       = [float('nan'), float('nan'), float('nan')]
        odom.velocity_frame = VehicleOdometry.VELOCITY_FRAME_UNKNOWN

        self.odom_pub.publish(odom)

        self._pub_count += 1
        if self._pub_count % 30 == 0:
            self.get_logger().info(
                f'[FALLBACK] marker={marker_id} '
                f'NED=({drone_ned[0]:.2f},{drone_ned[1]:.2f},{drone_ned[2]:.2f}) '
                f'dist={dist:.2f}m  vio_age={vio_age:.1f}s'
            )

    # ──────────────────────────────────────────────────────────────── #
    # Helpers
    # ──────────────────────────────────────────────────────────────── #
    @staticmethod
    def _yaw_to_quat_wxyz(yaw: float) -> list:
        """Pure yaw rotation → quaternion [w, x, y, z] (NED convention)."""
        half = yaw * 0.5
        return [math.cos(half), 0.0, 0.0, math.sin(half)]

    def _status_cb(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        vio_age = (
            now - self._last_vio_time if self._last_vio_time > 0.0 else float('inf')
        )
        msg = String()
        msg.data = json.dumps({
            'active':        self._active,
            'vio_age_sec':   round(min(vio_age, 9999.0), 2),
            'heading_valid': self._heading_valid,
            'heading_deg':   round(math.degrees(self._heading), 1),
            'markers_in_map': sorted(self._marker_map.keys()),
        })
        self.status_pub.publish(msg)

        if self._active:
            self.get_logger().warn(
                f'VIO FALLBACK ACTIVE — silent for {vio_age:.1f}s',
                throttle_duration_sec=2.0,
            )


def main(args=None):
    rclpy.init(args=args)
    node = MarkerPoseBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
