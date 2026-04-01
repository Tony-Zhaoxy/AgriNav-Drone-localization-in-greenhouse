#!/usr/bin/env python3
"""
sim_orb_slam3_bridge.py
=======================
ROS 2 integration simulation for orb_slam3_bridge.

Runs a scripted scenario against the live orb_slam3_bridge node (and
optionally marker_pose_bridge) and prints a PASS/FAIL report for each test.

Requirements
------------
  - ROS 2 Humble
  - px4_msgs built and sourced
  - greenhouse_nav built and sourced

Run (two terminals)
-------------------
  Terminal 1 — launch the bridge:
    source install/setup.bash
    ros2 run greenhouse_nav orb_slam3_bridge \\
      --ros-args \\
      -p tracking_timeout_sec:=0.5 \\
      -p max_jump_m:=0.5

  Terminal 2 — run this simulation:
    source install/setup.bash
    python3 test/sim_orb_slam3_bridge.py

Or use the combined launcher:
    source install/setup.bash
    python3 test/sim_orb_slam3_bridge.py --launch

Scenario
--------
  T0   ORB-SLAM3 running (stationary at origin) → VehicleOdometry published
  T1   ENU [1,0,0] (1m East)  → NED ≈ [0.0, 1.0, 0.0]
  T2   ENU [0,1,0] (1m North) → NED ≈ [1.0, 0.0, 0.0]
  T3   ENU [0,0,1.5] (1.5m Up) → NED[2] ≈ -1.5
  T4   Pose goes silent → watchdog fires, status = TRACKING_LOST
  T5   Resume publishing → VehicleOdometry resumes
  T6   Large jump (>0.5m) → status contains JUMP, odom continues
  T7   ORB-SLAM3 poses update marker_pose_bridge._last_vio_time

Position tolerance: 0.05 m
"""

import argparse
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy,
                       HistoryPolicy, DurabilityPolicy)

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from px4_msgs.msg import VehicleOdometry


# ─── Constants ────────────────────────────────────────────────────────────────

POS_TOL = 0.05          # m — position tolerance for NED checks
TRACKING_TIMEOUT = 0.5  # s — must match --ros-args param passed to node
MAX_JUMP_M = 0.5        # m — must match --ros-args param passed to node

PASS = '\033[92mPASS\033[0m'
FAIL = '\033[91mFAIL\033[0m'
INFO = '\033[94mINFO\033[0m'


# ─── Simulation node ──────────────────────────────────────────────────────────

class SimOrbSlam3Bridge(Node):
    """Publishes fake ORB-SLAM3 pose messages and observes bridge output."""

    def __init__(self):
        super().__init__('sim_orb_slam3_bridge')

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.VOLATILE,
            depth=10,
        )

        # ── Publisher: fake ORB-SLAM3 camera_pose ─────────────────── #
        self.pose_pub = self.create_publisher(
            PoseStamped, '/orb_slam3/camera_pose', 10)

        # ── Subscribers: observe bridge outputs ───────────────────── #
        self.odom_sub = self.create_subscription(
            VehicleOdometry,
            '/fmu/in/vehicle_visual_odometry',
            self._odom_cb, px4_qos)

        self.orb_status_sub = self.create_subscription(
            String, '/orb_slam3/status',
            self._orb_status_cb, 10)

        self.marker_status_sub = self.create_subscription(
            String, '/marker_bridge/status',
            self._marker_status_cb, 10)

        # ── State ─────────────────────────────────────────────────── #
        self._odoms: list = []
        self._orb_status_msgs: list = []    # collect all status strings
        self._last_marker_status: dict = {}
        self._min_vio_age_seen: float = float('inf')   # min across all instances
        self._lock = threading.Lock()

        self.get_logger().info('SimOrbSlam3Bridge ready')

    # ── Callbacks ─────────────────────────────────────────────────────

    def _odom_cb(self, msg: VehicleOdometry):
        with self._lock:
            self._odoms.append(msg)

    def _orb_status_cb(self, msg: String):
        with self._lock:
            self._orb_status_msgs.append(msg.data)

    def _marker_status_cb(self, msg: String):
        import json
        try:
            d = json.loads(msg.data)
            with self._lock:
                self._last_marker_status = d
                # Track min vio_age seen across all instances (avoids stale
                # leftover processes from previous runs inflating the value)
                age = d.get('vio_age_sec', float('inf'))
                prev = self._min_vio_age_seen
                self._min_vio_age_seen = min(prev, age)
        except Exception:
            pass

    # ── Helpers ───────────────────────────────────────────────────────

    def clear_odoms(self):
        with self._lock:
            self._odoms.clear()

    def clear_orb_status(self):
        with self._lock:
            self._orb_status_msgs.clear()

    def get_odoms(self):
        with self._lock:
            return list(self._odoms)

    def get_orb_status_msgs(self):
        with self._lock:
            return list(self._orb_status_msgs)

    def get_last_marker_status(self):
        with self._lock:
            return dict(self._last_marker_status)

    def reset_min_vio_age(self):
        with self._lock:
            self._min_vio_age_seen = float('inf')

    def get_min_vio_age(self) -> float:
        with self._lock:
            return self._min_vio_age_seen

    def publish_pose_enu(self, pos_enu, q_xyzw=None, n=10, hz=10.0):
        """Publish n PoseStamped messages in ENU convention at the given rate.

        pos_enu : [x, y, z] in ENU (same convention as ROS REP-103)
        q_xyzw  : orientation quaternion [x,y,z,w] (default: identity)
        n       : number of messages to publish
        hz      : publishing rate (Hz)
        """
        if q_xyzw is None:
            q_xyzw = [0.0, 0.0, 0.0, 1.0]
        interval = 1.0 / hz
        for _ in range(n):
            msg = PoseStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'map'
            msg.pose.position.x = float(pos_enu[0])
            msg.pose.position.y = float(pos_enu[1])
            msg.pose.position.z = float(pos_enu[2])
            msg.pose.orientation.x = float(q_xyzw[0])
            msg.pose.orientation.y = float(q_xyzw[1])
            msg.pose.orientation.z = float(q_xyzw[2])
            msg.pose.orientation.w = float(q_xyzw[3])
            self.pose_pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=interval)

    def spin_silent(self, duration_sec: float):
        """Spin (receive callbacks) without publishing anything."""
        end = time.time() + duration_sec
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_for_odom(self, timeout: float = 5.0) -> bool:
        """Block until at least one VehicleOdometry message arrives."""
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                if self._odoms:
                    return True
            rclpy.spin_once(self, timeout_sec=0.1)
        return False

    def wait_for_orb_status(self, keyword: str, timeout: float = 3.0) -> bool:
        """Block until any /orb_slam3/status message contains keyword."""
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                if any(keyword in s for s in self._orb_status_msgs):
                    return True
            rclpy.spin_once(self, timeout_sec=0.1)
        return False


# ─── Test scenario ────────────────────────────────────────────────────────────

def run_scenario(node: SimOrbSlam3Bridge) -> bool:
    results = []

    def check(name, cond, detail=''):
        sym = PASS if cond else FAIL
        line = f'  [{sym}]  {name}'
        if detail:
            line += f'\n         {detail}'
        print(line)
        results.append(cond)

    # ── Warmup: establish origin (must receive at least one odom first) ──────

    print(f'\n[{INFO}] Warmup: publishing 20 stationary poses at ENU [0,0,0] '
          f'to lock origin ...')
    node.clear_odoms()
    node.clear_orb_status()
    node.publish_pose_enu([0.0, 0.0, 0.0], n=20, hz=10.0)

    got_first = node.wait_for_odom(timeout=5.0)
    if not got_first:
        print(f'  [{FAIL}]  Cannot reach orb_slam3_bridge — is it running?')
        return False

    # ── T0: Basic publish — stationary at origin ──────────────────────────────

    print(f'\n[{INFO}] T0   ORB-SLAM3 running (stationary at origin) → odom published')
    odoms = node.get_odoms()
    latest = odoms[-1]

    check('T0   VehicleOdometry received',
          len(odoms) > 0,
          f'{len(odoms)} messages received')

    check('T0   pose_frame == POSE_FRAME_NED',
          latest.pose_frame == VehicleOdometry.POSE_FRAME_NED,
          f'pose_frame={latest.pose_frame} '
          f'(POSE_FRAME_NED={VehicleOdometry.POSE_FRAME_NED})')

    ned = np.array(latest.position)
    err = np.linalg.norm(ned - np.array([0.0, 0.0, 0.0]))
    check('T0   NED position ≈ [0, 0, 0] (at origin)',
          err < POS_TOL,
          f'NED=({ned[0]:.3f},{ned[1]:.3f},{ned[2]:.3f})  err={err:.4f}m')

    # ── T1: ENU [1,0,0] (1m East) → NED [0,1,0] ──────────────────────────────

    print(f'\n[{INFO}] T1   Publishing pose at ENU [1.0, 0.0, 0.0] (1m East) ...')
    node.clear_odoms()
    node.publish_pose_enu([1.0, 0.0, 0.0], n=10, hz=10.0)
    node.spin_silent(0.2)

    odoms = node.get_odoms()
    if odoms:
        ned = np.array(odoms[-1].position)
        expected = np.array([0.0, 1.0, 0.0])
        err = np.linalg.norm(ned - expected)
        check('T1   ENU [1,0,0] → NED ≈ [0.0, 1.0, 0.0]',
              err < POS_TOL,
              f'got NED=({ned[0]:.3f},{ned[1]:.3f},{ned[2]:.3f})  '
              f'expected ({expected[0]:.3f},{expected[1]:.3f},{expected[2]:.3f})  '
              f'err={err:.4f}m')
    else:
        check('T1   ENU [1,0,0] → received odometry', False, 'no messages')

    # ── T2: ENU [0,1,0] (1m North) → NED [1,0,0] ─────────────────────────────

    print(f'\n[{INFO}] T2   Publishing pose at ENU [0.0, 1.0, 0.0] (1m North) ...')
    node.clear_odoms()
    node.publish_pose_enu([0.0, 1.0, 0.0], n=10, hz=10.0)
    node.spin_silent(0.2)

    odoms = node.get_odoms()
    if odoms:
        ned = np.array(odoms[-1].position)
        expected = np.array([1.0, 0.0, 0.0])
        err = np.linalg.norm(ned - expected)
        check('T2   ENU [0,1,0] → NED ≈ [1.0, 0.0, 0.0]',
              err < POS_TOL,
              f'got NED=({ned[0]:.3f},{ned[1]:.3f},{ned[2]:.3f})  '
              f'expected ({expected[0]:.3f},{expected[1]:.3f},{expected[2]:.3f})  '
              f'err={err:.4f}m')
    else:
        check('T2   ENU [0,1,0] → received odometry', False, 'no messages')

    # ── T3: ENU [0,0,1.5] (1.5m Up) → NED[2] ≈ -1.5 ─────────────────────────

    print(f'\n[{INFO}] T3   Publishing pose at ENU [0.0, 0.0, 1.5] (1.5m Up) ...')
    node.clear_odoms()
    node.publish_pose_enu([0.0, 0.0, 1.5], n=10, hz=10.0)
    node.spin_silent(0.2)

    odoms = node.get_odoms()
    if odoms:
        ned = np.array(odoms[-1].position)
        check('T3   ENU [0,0,1.5] → NED[2] ≈ -1.5 (D = -altitude)',
              abs(ned[2] - (-1.5)) < POS_TOL,
              f'NED[2]={ned[2]:.3f}  expected ≈ -1.5  diff={abs(ned[2]+1.5):.4f}m')
    else:
        check('T3   ENU [0,0,1.5] → received odometry', False, 'no messages')

    # ── T4: Tracking loss — pose goes silent → watchdog fires ─────────────────

    print(f'\n[{INFO}] T4   Stopping pose publication, waiting 1.5s for watchdog ...')
    node.clear_orb_status()
    # Wait long enough for watchdog (tracking_timeout_sec=0.5, watchdog fires at 0.2s interval)
    node.spin_silent(1.5)

    status_msgs = node.get_orb_status_msgs()
    tracking_lost = any('TRACKING_LOST' in s for s in status_msgs)
    check('T4   TRACKING_LOST status published after silence',
          tracking_lost,
          f'status messages received: {status_msgs}')

    # ── T5: Tracking recovery — resume publishing → odom resumes ─────────────

    print(f'\n[{INFO}] T5   Resuming pose publication after tracking loss ...')
    node.clear_odoms()
    node.publish_pose_enu([0.0, 0.0, 1.5], n=20, hz=10.0)
    node.spin_silent(0.3)

    odoms = node.get_odoms()
    check('T5   VehicleOdometry resumes after tracking recovery',
          len(odoms) > 0,
          f'{len(odoms)} messages received after recovery')

    # ── T6: Jump detection — large position jump → status 'JUMP' ─────────────

    print(f'\n[{INFO}] T6   Publishing current position, then a 1.0m jump (> {MAX_JUMP_M}m) ...')
    node.clear_odoms()
    node.clear_orb_status()

    # Stabilise at current position (after recovery; use ENU [0,0,1.5])
    node.publish_pose_enu([0.0, 0.0, 1.5], n=5, hz=10.0)

    # Now emit a single large jump: 1.0m East in ENU (> 0.5m threshold)
    # The bridge sees this as a 1.0m NED East jump.
    node.publish_pose_enu([1.0, 0.0, 1.5], n=1, hz=10.0)
    node.spin_silent(0.5)

    status_msgs = node.get_orb_status_msgs()
    jump_detected = any('JUMP' in s for s in status_msgs)
    check('T6   JUMP status published for >0.5m position jump',
          jump_detected,
          f'status messages received: {status_msgs}')

    # After a jump the bridge should continue publishing (only velocity resets)
    odoms_after_jump = node.get_odoms()
    check('T6   VehicleOdometry continues after jump (bridge does not stop)',
          len(odoms_after_jump) > 0,
          f'{len(odoms_after_jump)} messages received after jump')

    # ── T7: marker_pose_bridge health — ORB-SLAM3 updates _last_vio_time ──────

    print(f'\n[{INFO}] T7   Publishing ORB-SLAM3 poses for 2.5s — checking '
          f'marker_pose_bridge vio_age_sec < 0.5 ...')
    # marker_pose_bridge subscribes to /orb_slam3/camera_pose and calls
    # _orb_health_cb on each message.
    #
    # spin_once(timeout=0.1) returns early when odom arrives, so the "2s"
    # publish loop can finish in <100ms. We use a wall-clock loop here to
    # guarantee at least 2.5s of real time so the 1Hz status timer fires
    # at least twice.  We track the MINIMUM vio_age seen to handle multiple
    # concurrent bridge instances (leftover processes from previous runs).
    node.reset_min_vio_age()
    t_end = time.time() + 2.5
    while time.time() < t_end:
        node.publish_pose_enu([0.0, 0.0, 0.0], n=1, hz=20.0)
        if node.get_min_vio_age() < 0.5:
            break  # already confirmed

    # Final drain — give up to 1.5s for the status timer to fire
    t_drain = time.time() + 1.5
    while time.time() < t_drain and node.get_min_vio_age() >= float('inf'):
        node.spin_silent(0.1)

    min_age = node.get_min_vio_age()
    if min_age < float('inf'):
        check('T7   marker_bridge vio_age_sec < 0.5 while ORB-SLAM3 at 10Hz',
              min_age < 0.5,
              f'min vio_age_sec seen={min_age:.3f}  (expect < 0.5)')
    else:
        print(f'  [{INFO}] T7   /marker_bridge/status not received — '
              f'marker_pose_bridge may not be running (skip)')
        # Do not append to results (not a hard failure if bridge absent)

    # ── Summary ───────────────────────────────────────────────────────────────

    passed = sum(results)
    total = len(results)
    print(f'\n{"=" * 60}')
    color = '\033[92m' if passed == total else '\033[91m'
    print(f'  {color}{passed}/{total} tests passed\033[0m')
    print('=' * 60)
    return passed == total


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Integration simulation test for orb_slam3_bridge')
    parser.add_argument(
        '--launch', action='store_true',
        help='Also launch orb_slam3_bridge (and marker_pose_bridge) as subprocesses')
    args = parser.parse_args()

    procs = []

    if args.launch:
        # Find installed marker_map.yaml (needed for marker_pose_bridge)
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

        print(f'[{INFO}] Launching orb_slam3_bridge ...')
        orb_proc = subprocess.Popen([
            'ros2', 'run', 'greenhouse_nav', 'orb_slam3_bridge',
            '--ros-args',
            '-p', f'tracking_timeout_sec:={TRACKING_TIMEOUT}',
            '-p', f'max_jump_m:={MAX_JUMP_M}',
        ])
        procs.append(orb_proc)

        print(f'[{INFO}] Launching marker_pose_bridge (map: {map_file}) ...')
        marker_proc = subprocess.Popen([
            'ros2', 'run', 'greenhouse_nav', 'marker_pose_bridge',
            '--ros-args',
            '-p', f'marker_map_file:={map_file}',
            '-p', 'vio_fallback_timeout_sec:=0.5',
        ])
        procs.append(marker_proc)

        print(f'[{INFO}] Waiting 3.0s for DDS discovery ...')
        time.sleep(3.0)

    rclpy.init()
    node = SimOrbSlam3Bridge()
    try:
        ok = run_scenario(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        for p in procs:
            p.terminate()
            p.wait()

    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
