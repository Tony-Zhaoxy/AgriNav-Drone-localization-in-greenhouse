#!/usr/bin/env python3
"""
plot_flight.py — Offline flight data visualiser for AgriNav bags.

Usage:
    python3 plot_flight.py ~/bags/flight_20260331_143022/

Produces:
    1. 2-D top-down trajectory (VIO path + PX4 EKF2 path)
    2. Altitude vs time
    3. Obstacle clearance vs time  (from /fmu/in/obstacle_distance)
    4. Safety / mission / DWA events on a timeline

Requirements (x86 or Jetson, no full ROS install needed):
    pip install mcap-ros2-support matplotlib numpy

The bag must be in MCAP format (ROS 2 Humble default).
If your bag is in sqlite3 format, convert first:
    ros2 bag convert -i <bag_dir> -o <out_dir> --storage mcap
"""

import argparse
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')          # headless-safe; change to 'TkAgg' for interactive
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── MCAP reader ───────────────────────────────────────────────────────── #
try:
    from mcap_ros2.reader import read_ros2_messages
except ImportError:
    sys.exit(
        'ERROR: mcap-ros2-support not installed.\n'
        'Run: pip install mcap-ros2-support matplotlib numpy'
    )


# ── Helpers ───────────────────────────────────────────────────────────── #

def find_mcap(bag_dir: str) -> str:
    """Return path to the first .mcap file in bag_dir."""
    files = glob.glob(os.path.join(bag_dir, '*.mcap'))
    if not files:
        sys.exit(f'ERROR: No .mcap file found in {bag_dir}')
    return files[0]


def quat_to_yaw(w, x, y, z) -> float:
    """Quaternion → yaw (radians)."""
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny, cosy)


# ── Data extraction ───────────────────────────────────────────────────── #

def read_bag(bag_dir: str) -> dict:
    mcap_path = find_mcap(bag_dir)
    print(f'Reading: {mcap_path}')

    data = {
        'vio_t': [], 'vio_x': [], 'vio_y': [], 'vio_z': [], 'vio_yaw': [],
        'px4_t': [], 'px4_x': [], 'px4_y': [], 'px4_z': [],
        'obs_t': [], 'obs_min': [],
        'safety': [],   # (t, str)
        'dwa':    [],   # (t, str)
        'mission':[],   # (t, str)
        'marker': [],   # (t, x, y, z, marker_id)
    }

    t0 = None

    for msg in read_ros2_messages(mcap_path):
        topic = msg.channel.topic
        m     = msg.ros_msg

        # normalise time
        try:
            ts = msg.log_time * 1e-9   # nanoseconds → seconds
        except Exception:
            continue
        if t0 is None:
            t0 = ts
        t = ts - t0

        # ── VIO (OpenVINS) ── #
        if topic == '/poseimu':
            p = m.pose.pose.position
            q = m.pose.pose.orientation
            data['vio_t'].append(t)
            data['vio_x'].append(p.x)
            data['vio_y'].append(p.y)
            data['vio_z'].append(p.z)
            data['vio_yaw'].append(quat_to_yaw(q.w, q.x, q.y, q.z))

        # ── VIO (ORB-SLAM3) ── #
        elif topic == '/orb_slam3/camera_pose':
            p = m.pose.position
            q = m.pose.orientation
            data['vio_t'].append(t)
            data['vio_x'].append(p.x)
            data['vio_y'].append(p.y)
            data['vio_z'].append(p.z)
            data['vio_yaw'].append(quat_to_yaw(q.w, q.x, q.y, q.z))

        # ── PX4 EKF2 fused position ── #
        elif topic == '/fmu/out/vehicle_local_position_v1':
            data['px4_t'].append(t)
            data['px4_x'].append(m.x)
            data['px4_y'].append(m.y)
            data['px4_z'].append(-m.z)   # NED z → altitude (positive up)

        # ── Obstacle distance (forward sector minimum) ── #
        elif topic == '/fmu/in/obstacle_distance':
            distances = [d for d in m.distances if 0 < d < 65535]
            if distances:
                # distances are in cm in PX4 ObstacleDistance
                data['obs_t'].append(t)
                data['obs_min'].append(min(distances) / 100.0)   # cm → m

        # ── Status strings ── #
        elif topic == '/safety/status':
            data['safety'].append((t, m.data))
        elif topic == '/dwa/status':
            data['dwa'].append((t, m.data))
        elif topic == '/mission/status':
            data['mission'].append((t, m.data))

        # ── Marker poses ── #
        elif topic == '/marker/pose':
            try:
                mid = int(m.header.frame_id)
            except ValueError:
                mid = -1
            p = m.pose.position
            data['marker'].append((t, p.x, p.y, p.z, mid))

    print(f'Duration: {t:.1f}s  |  VIO msgs: {len(data["vio_t"])}  '
          f'|  PX4 msgs: {len(data["px4_t"])}  '
          f'|  Obstacle msgs: {len(data["obs_t"])}')
    return data


# ── Plotting ──────────────────────────────────────────────────────────── #

def plot(data: dict, out_path: str):
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('AgriNav Flight Analysis', fontsize=14, fontweight='bold')

    # ── 1. Top-down 2-D trajectory ─────────────────────────────────── #
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.set_title('Top-Down Trajectory (X-Y)')
    ax1.set_xlabel('X  [m]  (East / Right)')
    ax1.set_ylabel('Y  [m]  (North / Forward)')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)

    if data['vio_x']:
        ax1.plot(data['vio_x'], data['vio_y'],
                 color='deepskyblue', linewidth=1.0, label='VIO', zorder=2)
        ax1.plot(data['vio_x'][0], data['vio_y'][0],
                 'go', markersize=8, label='Start', zorder=3)
        ax1.plot(data['vio_x'][-1], data['vio_y'][-1],
                 'rs', markersize=8, label='End', zorder=3)

    if data['px4_x']:
        ax1.plot(data['px4_x'], data['px4_y'],
                 color='orange', linewidth=0.8, alpha=0.7, label='PX4 EKF2', zorder=2)

    # marker detection positions
    for t, mx, my, mz, mid in data['marker']:
        ax1.plot(mx, my, 'y*', markersize=10, zorder=4)
        ax1.annotate(f'ID{mid}', (mx, my), textcoords='offset points',
                     xytext=(4, 4), fontsize=7, color='yellow')

    ax1.legend(fontsize=8)

    # ── 2. Altitude vs time ────────────────────────────────────────── #
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.set_title('Altitude vs Time')
    ax2.set_xlabel('Time  [s]')
    ax2.set_ylabel('Altitude  [m]  (positive up)')
    ax2.grid(True, alpha=0.3)

    if data['vio_t']:
        ax2.plot(data['vio_t'], [-z for z in data['vio_z']],
                 color='deepskyblue', linewidth=1.0, label='VIO alt')
    if data['px4_t']:
        ax2.plot(data['px4_t'], data['px4_z'],
                 color='orange', linewidth=0.8, alpha=0.7, label='PX4 EKF2 alt')

    # safety ceiling line
    ax2.axhline(2.20, color='red', linestyle='--', linewidth=0.8, alpha=0.6,
                label='Ceiling 2.2m')
    ax2.legend(fontsize=8)

    # ── 3. Obstacle clearance vs time ─────────────────────────────── #
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.set_title('Forward Obstacle Clearance vs Time')
    ax3.set_xlabel('Time  [s]')
    ax3.set_ylabel('Min distance  [m]')
    ax3.grid(True, alpha=0.3)

    if data['obs_t']:
        ax3.plot(data['obs_t'], data['obs_min'],
                 color='tomato', linewidth=0.8, label='Obstacle dist')
        ax3.axhline(0.55, color='red',    linestyle='--', linewidth=0.8,
                    label='Hard stop 0.55m')
        ax3.axhline(1.50, color='orange', linestyle='--', linewidth=0.8,
                    label='Slow zone 1.50m')
        ax3.axhline(0.20, color='darkred', linestyle=':', linewidth=1.0,
                    label='PX4 CP 0.20m')
        ax3.legend(fontsize=8)
    else:
        ax3.text(0.5, 0.5, 'No obstacle data recorded',
                 ha='center', va='center', transform=ax3.transAxes, color='grey')

    # ── 4. Event timeline ─────────────────────────────────────────── #
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.set_title('Event Timeline')
    ax4.set_xlabel('Time  [s]')
    ax4.set_yticks([1, 2, 3])
    ax4.set_yticklabels(['Safety', 'DWA', 'Mission'])
    ax4.grid(True, alpha=0.2, axis='x')
    ax4.set_ylim(0.5, 3.5)

    t_max = max(
        [data['vio_t'][-1]] if data['vio_t'] else [0],
        [data['px4_t'][-1]] if data['px4_t'] else [0],
        [data['obs_t'][-1]] if data['obs_t'] else [0],
    )
    if isinstance(t_max, list):
        t_max = max(t_max)
    ax4.set_xlim(0, t_max if t_max > 0 else 60)

    _plot_events(ax4, data['safety'],  y=1, color='red')
    _plot_events(ax4, data['dwa'],     y=2, color='steelblue')
    _plot_events(ax4, data['mission'], y=3, color='green')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {out_path}')


def _plot_events(ax, events, y: float, color: str):
    """Draw vertical tick marks and short labels for a list of (t, label) events."""
    seen = set()
    for t, label in events:
        # deduplicate repeated identical labels
        key = label[:30]
        if key in seen:
            continue
        seen.add(key)
        ax.axvline(t, ymin=(y - 1) / 3.0, ymax=y / 3.0,
                   color=color, linewidth=1.0, alpha=0.7)
        ax.text(t, y + 0.05, label[:20], fontsize=5, color=color,
                rotation=90, va='bottom', ha='center')


# ── Entry point ───────────────────────────────────────────────────────── #

def main():
    parser = argparse.ArgumentParser(description='Plot AgriNav flight bag')
    parser.add_argument('bag_dir', help='Path to the bag directory (contains *.mcap)')
    parser.add_argument('-o', '--output', default='',
                        help='Output PNG path (default: <bag_dir>/flight_plot.png)')
    args = parser.parse_args()

    bag_dir = os.path.expanduser(args.bag_dir)
    if not os.path.isdir(bag_dir):
        sys.exit(f'ERROR: Not a directory: {bag_dir}')

    out_path = args.output or os.path.join(bag_dir, 'flight_plot.png')

    data = read_bag(bag_dir)
    plot(data, out_path)


if __name__ == '__main__':
    main()
