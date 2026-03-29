#!/usr/bin/env python3
"""
sim_marker_bridge.py
====================
ROS 2 integration simulation for marker_pose_bridge.

Runs a scripted scenario against the live marker_pose_bridge node and
prints a PASS/FAIL report for each test case.

Requirements
------------
  - ROS 2 Humble
  - px4_msgs built and sourced
  - greenhouse_nav built and sourced
  - marker_map.yaml installed (colcon build already done)

Run (two terminals)
-------------------
  Terminal 1 — launch the bridge:
    source install/setup.bash
    ros2 run greenhouse_nav marker_pose_bridge \
      --ros-args \
      -p marker_map_file:=$(ros2 pkg prefix greenhouse_nav)/share/greenhouse_nav/config/marker_map.yaml \
      -p camera_tilt_deg:=10.0 \
      -p vio_fallback_timeout_sec:=0.5 \
      -p max_marker_dist_m:=4.0

  Terminal 2 — run this simulation:
    source install/setup.bash
    python3 test/sim_marker_bridge.py

Or use the combined launcher:
    source install/setup.bash
    python3 test/sim_marker_bridge.py --launch

Scenario
--------
  T0   VIO healthy at 30 Hz → bridge must stay silent             [SILENT]
  T3   VIO drops out → bridge activates within 0.5 s              [ACTIVATE]
  T3.5 Marker 0 at 1.5m above, heading=0 → NED≈[0,0,-1.5]        [POSITION]
  T5   Marker 0 approaching (1m south), heading=0 → NED≈[-1,0,-1.5] [APPROACH]
  T7   Marker 10 approaching (1m south), heading=0 → NED≈[9,0,-1.5] [ROW_END]
  T9   Unknown marker ID=5 → bridge stays silent                  [UNKNOWN]
  T11  Marker 0 at 5m distance → rejected (> max_dist)            [TOO_FAR]
  T13  VIO recovers → bridge goes silent within 0.5 s             [RECOVER]

Position tolerance: 0.05 m (geometric, exact inputs used — only floating-
point error is expected).
"""

import argparse
import math
import subprocess
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import String
from px4_msgs.msg import VehicleOdometry, VehicleLocalPosition


# ─── Geometry helpers (same as in marker_pose_bridge) ─────────────────────────

def frd_to_optical(frd_fwd, frd_right, frd_down, tilt_deg):
    """Inverse tilt transform: FRD → camera optical tvec."""
    t = math.radians(tilt_deg)
    ct, st = math.cos(t), math.sin(t)
    tz =  frd_fwd * ct + frd_down * st
    ty = -frd_fwd * st + frd_down * ct
    tx =  frd_right
    return float(tx), float(ty), float(tz)


# ─── Simulation node ──────────────────────────────────────────────────────────

TILT   = 10.0     # camera_tilt_deg
POS_TOL = 0.05    # m


class SimMarkerBridge(Node):

    def __init__(self):
        super().__init__('sim_marker_bridge')

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=5)
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.VOLATILE, depth=10)

        # ── Publishers (fake sensors) ──────────────────────────────── #
        self.poseimu_pub = self.create_publisher(
            PoseWithCovarianceStamped, '/poseimu', 10)
        self.marker_pose_pub = self.create_publisher(
            PoseStamped, '/marker/pose', sensor_qos)
        self.local_pos_pub = self.create_publisher(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1', px4_qos)

        # ── Subscribers (observe bridge output) ───────────────────── #
        self.odom_sub = self.create_subscription(
            VehicleOdometry,
            '/fmu/in/vehicle_visual_odometry',
            self._odom_cb, px4_qos)
        self.status_sub = self.create_subscription(
            String, '/marker_bridge/status',
            self._status_cb, 10)

        # ── State ─────────────────────────────────────────────────── #
        self._received_odoms: list = []    # VehicleOdometry messages
        self._last_status: dict = {}
        self._lock = threading.Lock()
        self._vio_publishing = False

        # Publish a heading of 0° (North) continuously
        self._heading_timer = self.create_timer(0.1, self._pub_heading)

        self.get_logger().info('SimMarkerBridge ready')

    # ── Callback ──────────────────────────────────────────────────────

    def _odom_cb(self, msg: VehicleOdometry):
        with self._lock:
            self._received_odoms.append(msg)

    def _status_cb(self, msg: String):
        import json
        try:
            with self._lock:
                self._last_status = json.loads(msg.data)
        except Exception:
            pass

    def _pub_heading(self):
        lp = VehicleLocalPosition()
        lp.timestamp = self.get_clock().now().nanoseconds // 1000
        lp.heading = 0.0   # North
        lp.heading_good_for_control = True
        self.local_pos_pub.publish(lp)

    # ── Helpers ───────────────────────────────────────────────────────

    def clear_odoms(self):
        with self._lock:
            self._received_odoms.clear()

    def get_odoms(self):
        with self._lock:
            return list(self._received_odoms)

    def publish_vio(self):
        """Publish one /poseimu heartbeat (just a timestamp touch)."""
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.orientation.w = 1.0
        msg.pose.covariance = [0.01] * 36
        self.poseimu_pub.publish(msg)

    def publish_marker_pose(self, marker_id: int, tvec):
        """Publish a /marker/pose message (as marker_detector would)."""
        ps = PoseStamped()
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.header.frame_id = str(marker_id)
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (
            float(tvec[0]), float(tvec[1]), float(tvec[2]))
        ps.pose.orientation.w = 1.0
        self.marker_pose_pub.publish(ps)

    def spin_hz(self, duration_sec: float, hz: float = 30.0):
        """Spin + publish VIO for duration_sec at hz rate."""
        interval = 1.0 / hz
        end = time.time() + duration_sec
        while time.time() < end:
            if self._vio_publishing:
                self.publish_vio()
            rclpy.spin_once(self, timeout_sec=interval)

    def spin_silent(self, duration_sec: float):
        """Spin without publishing VIO."""
        end = time.time() + duration_sec
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_for_status(self, timeout: float = 5.0) -> bool:
        """Block until at least one /marker_bridge/status is received."""
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                if self._last_status:
                    return True
            rclpy.spin_once(self, timeout_sec=0.1)
        return False


# ─── Test runner ──────────────────────────────────────────────────────────────

PASS = '\033[92mPASS\033[0m'
FAIL = '\033[91mFAIL\033[0m'
INFO = '\033[94mINFO\033[0m'


def run_scenario(node: SimMarkerBridge):
    results = []

    def check(name, cond, detail=''):
        sym = PASS if cond else FAIL
        msg = f'  [{sym}]  {name}'
        if detail:
            msg += f'\n         {detail}'
        print(msg)
        results.append(cond)

    def wait_and_publish_marker(mid, tvec, n=10, hz=30.0):
        for _ in range(n):
            node.publish_marker_pose(mid, tvec)
            node.spin_silent(1.0 / hz)

    # ── Warmup: wait for DDS discovery + first status message ────────
    print(f'[{INFO}] Waiting for bridge status topic (DDS discovery) ...')
    node._vio_publishing = True
    got_status = node.wait_for_status(timeout=8.0)
    if not got_status:
        print(f'  [{FAIL}]  Cannot reach marker_pose_bridge — is it running?')
        return False

    # ── T0: VIO healthy → bridge must be silent ─────────────────────
    print(f'\n[{INFO}] T0  VIO publishing at 30 Hz for 3 s ...')
    node.clear_odoms()
    node.spin_hz(3.0)

    status = node._last_status
    bridge_active = status.get('active', False)  # default False (not activated)
    check('T0  Bridge inactive while VIO is healthy',
          not bridge_active,
          f'status.active={bridge_active}  (expect False)')

    # ── T3: VIO drops → bridge activates ────────────────────────────
    print(f'\n[{INFO}] T3  Dropping VIO, waiting 1.5 s ...')
    node._vio_publishing = False
    node.clear_odoms()
    node.spin_silent(1.5)

    status = node._last_status
    vio_age = status.get('vio_age_sec', 0.0)
    check('T3  VIO age > timeout after silence',
          vio_age > 0.5,
          f'vio_age_sec={vio_age:.2f}  (expect > 0.5)')

    # ── T3.5: Marker 0 directly above, heading=0 ─────────────────────
    print(f'\n[{INFO}] T3.5 Publishing marker 0 at 1.5m altitude (directly above) ...')
    tx, ty, tz = frd_to_optical(0.0, 0.0, 1.5, TILT)
    node.clear_odoms()
    wait_and_publish_marker(0, [tx, ty, tz], n=30)

    odoms = node.get_odoms()
    if odoms:
        p = odoms[-1].position
        ned = np.array(p)
        expected = np.array([0.0, 0.0, -1.5])
        err = np.linalg.norm(ned - expected)
        check('T3.5 Marker 0 above: NED ≈ [0, 0, -1.5]',
              err < POS_TOL,
              f'got NED=({ned[0]:.3f},{ned[1]:.3f},{ned[2]:.3f})  '
              f'expected ({expected[0]:.3f},{expected[1]:.3f},{expected[2]:.3f})  '
              f'err={err:.4f}m')
    else:
        check('T3.5 Marker 0 above: received odometry', False, 'no messages')

    # ── T5: Marker 0 with 1m south approach ─────────────────────────
    print(f'\n[{INFO}] T5  Drone 1m south of marker 0, heading=0 ...')
    tx, ty, tz = frd_to_optical(1.0, 0.0, 1.5, TILT)
    node.clear_odoms()
    wait_and_publish_marker(0, [tx, ty, tz], n=30)

    odoms = node.get_odoms()
    if odoms:
        p = odoms[-1].position
        ned = np.array(p)
        expected = np.array([-1.0, 0.0, -1.5])
        err = np.linalg.norm(ned - expected)
        check('T5   Marker 0 approach: NED ≈ [-1, 0, -1.5]',
              err < POS_TOL,
              f'got NED=({ned[0]:.3f},{ned[1]:.3f},{ned[2]:.3f})  err={err:.4f}m')
    else:
        check('T5   Marker 0 approach: received odometry', False, 'no messages')

    # ── T7: Marker 10 (row end) ──────────────────────────────────────
    print(f'\n[{INFO}] T7  Drone 1m south of marker 10 (NED=[10,0,0]), heading=0 ...')
    tx, ty, tz = frd_to_optical(1.0, 0.0, 1.5, TILT)
    node.clear_odoms()
    wait_and_publish_marker(10, [tx, ty, tz], n=30)

    odoms = node.get_odoms()
    if odoms:
        p = odoms[-1].position
        ned = np.array(p)
        expected = np.array([9.0, 0.0, -1.5])
        err = np.linalg.norm(ned - expected)
        check('T7   Marker 10 row-end: NED ≈ [9, 0, -1.5]',
              err < POS_TOL,
              f'got NED=({ned[0]:.3f},{ned[1]:.3f},{ned[2]:.3f})  err={err:.4f}m')
    else:
        check('T7   Marker 10 row-end: received odometry', False, 'no messages')

    # ── T9: Unknown marker ID=5 should be ignored ─────────────────────
    print(f'\n[{INFO}] T9  Publishing unknown marker ID=5 ...')
    tx, ty, tz = frd_to_optical(1.0, 0.0, 1.5, TILT)
    node.clear_odoms()
    wait_and_publish_marker(5, [tx, ty, tz], n=30)

    odoms_id5 = node.get_odoms()
    check('T9   Unknown marker ID=5: bridge stays silent',
          len(odoms_id5) == 0,
          f'received {len(odoms_id5)} odometry messages (expect 0)')

    # ── T11: Marker 0 at 5m → rejected (beyond max_marker_dist_m=4m) ─
    print(f'\n[{INFO}] T11 Publishing marker 0 at 5m distance (too far) ...')
    # FRD: marker 5m ahead
    tx, ty, tz = frd_to_optical(5.0, 0.0, 1.5, TILT)
    dist = math.sqrt(tx**2 + ty**2 + tz**2)
    node.clear_odoms()
    wait_and_publish_marker(0, [tx, ty, tz], n=30)

    odoms_far = node.get_odoms()
    check('T11  Marker at 5m: rejected by distance gate',
          len(odoms_far) == 0,
          f'dist={dist:.2f}m  received {len(odoms_far)} messages (expect 0)')

    # ── T13: VIO recovers → bridge goes silent ────────────────────────
    print(f'\n[{INFO}] T13 Resuming VIO for 2 s — bridge should go silent ...')
    node._vio_publishing = True
    node.clear_odoms()
    # Spin while VIO publishes AND keep sending marker poses
    for _ in range(60):
        node.publish_vio()
        tx, ty, tz = frd_to_optical(1.0, 0.0, 1.5, TILT)
        node.publish_marker_pose(0, [tx, ty, tz])
        node.spin_silent(1.0 / 30.0)

    status = node._last_status
    bridge_active_after_recovery = status.get('active', True)
    check('T13  Bridge inactive after VIO recovery',
          not bridge_active_after_recovery,
          f'status.active={bridge_active_after_recovery}  (expect False)')

    # ── Summary ───────────────────────────────────────────────────────
    passed = sum(results)
    total  = len(results)
    print(f'\n{"="*55}')
    color = '\033[92m' if passed == total else '\033[91m'
    print(f'  {color}{passed}/{total} tests passed\033[0m')
    print('='*55)
    return passed == total


# ─── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Simulation test for marker_pose_bridge')
    parser.add_argument(
        '--launch', action='store_true',
        help='Also launch marker_pose_bridge in a subprocess')
    parser.add_argument(
        '--tilt', type=float, default=10.0,
        help='camera_tilt_deg (default: 10.0)')
    args = parser.parse_args()

    bridge_proc = None
    if args.launch:
        import os
        # Find installed marker_map.yaml
        try:
            result = subprocess.run(
                ['ros2', 'pkg', 'prefix', 'greenhouse_nav'],
                capture_output=True, text=True, check=True)
            pkg_prefix = result.stdout.strip()
            map_file = os.path.join(
                pkg_prefix, 'share', 'greenhouse_nav', 'config', 'marker_map.yaml')
        except subprocess.CalledProcessError:
            print('ERROR: greenhouse_nav not found. Did you source install/setup.bash?')
            sys.exit(1)

        print(f'[INFO] Launching marker_pose_bridge (map: {map_file}) ...')
        bridge_proc = subprocess.Popen([
            'ros2', 'run', 'greenhouse_nav', 'marker_pose_bridge',
            '--ros-args',
            '-p', f'marker_map_file:={map_file}',
            '-p', f'camera_tilt_deg:={args.tilt}',
            '-p', 'vio_fallback_timeout_sec:=0.5',
            '-p', 'max_marker_dist_m:=4.0',
        ])
        time.sleep(2.0)   # let node start

    rclpy.init()
    node = SimMarkerBridge()
    try:
        ok = run_scenario(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        if bridge_proc is not None:
            bridge_proc.terminate()
            bridge_proc.wait()

    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
