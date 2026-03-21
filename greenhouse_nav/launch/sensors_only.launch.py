"""
sensors_only.launch.py
=======================
Bench-test launch: sensors + VIO backend + bridge only.
No flight nodes, no planner, no mission executor.

Use this to:
  1. Verify camera-IMU calibration (move drone by hand)
  2. Check VIO pose quality before flight
  3. Confirm PX4 EKF2 is fusing the VIO output

Steps
-----
  1. Place drone on desk — props OFF or removed
  2. ros2 launch greenhouse_nav sensors_only.launch.py
     # or for ORB_SLAM3:
     # ros2 launch greenhouse_nav sensors_only.launch.py vio_backend:=orbslam3
  3. Move drone slowly by hand and verify:
       OpenVINS:  ros2 topic echo /poseimu
       ORB_SLAM3: ros2 topic echo /orb_slam3/camera_pose
  4. Verify PX4 EKF2 fusion:
       ros2 topic echo /fmu/out/vehicle_local_position_v1
       → x/y/z should mirror VIO output after bridge
  5. Check bridge status:
       OpenVINS:  (no status topic — check vio_bridge logs)
       ORB_SLAM3: ros2 topic echo /orb_slam3/status
  6. Check marker detection:
       ros2 topic echo /marker/event
       ros2 topic echo /marker/debug_image  # view in rqt_image_view

Launch arguments
----------------
vio_backend   openvins | orbslam3          (default: openvins)
orb_vocab     Path to ORBvoc.txt
orb_pkg       ORB_SLAM3 package name       (default: orb_slam3_ros2)
orb_exe       ORB_SLAM3 executable name    (default: stereo_inertial)
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg         = get_package_share_directory('greenhouse_nav')
    mission_cfg = os.path.join(pkg, 'config', 'mission.yaml')
    vio_cfg     = os.path.join(pkg, 'config', 'd455_vio.yaml')
    orb_cfg     = os.path.join(pkg, 'config', 'd455_orbslam3.yaml')

    args = [
        DeclareLaunchArgument(
            'vio_backend', default_value='openvins',
            description='VIO backend: openvins | orbslam3'),
        DeclareLaunchArgument(
            'orb_vocab', default_value='/opt/ORB_SLAM3/Vocabulary/ORBvoc.txt',
            description='Path to ORBvoc.txt (orbslam3 backend only)'),
        DeclareLaunchArgument(
            'orb_pkg', default_value='orb_slam3_ros2',
            description='ORB_SLAM3 ROS 2 wrapper package name'),
        DeclareLaunchArgument(
            'orb_exe', default_value='stereo_inertial',
            description='ORB_SLAM3 ROS 2 wrapper executable'),
    ]

    use_openvins = IfCondition(
        PythonExpression(["'", LaunchConfiguration('vio_backend'), "' == 'openvins'"]))
    use_orbslam3 = IfCondition(
        PythonExpression(["'", LaunchConfiguration('vio_backend'), "' == 'orbslam3'"]))

    # ── D455 — colour + depth + stereo IR + IMU ───────────────────────── #
    d455_node = Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        name='d455',
        namespace='d455',
        parameters=[{
            'enable_color':         True,
            'enable_depth':         True,
            'enable_infra1':        True,
            'enable_infra2':        True,
            'enable_gyro':          True,
            'enable_accel':         True,
            'unite_imu_method':     'linear_interpolation',
            'align_depth.enable':   True,
            'depth_fps':            30,
            'color_fps':            30,
            'infra_fps':            30,
            'gyro_fps':             400,
            'accel_fps':            250,
            'depth_width':          640,
            'depth_height':         480,
            'color_width':          640,
            'color_height':         480,
            'infra_width':          640,
            'infra_height':         480,
            'emitter_enabled':      0,
        }],
        output='screen',
    )

    # ── t=1: OpenVINS ─────────────────────────────────────────────────── #
    openvins_node = TimerAction(
        period=1.0,
        actions=[
            Node(
                condition=use_openvins,
                package='ov_msckf',
                executable='run_subscribe_msckf',
                name='openvins',
                parameters=[vio_cfg],
                output='screen',
            )
        ],
    )

    # ── t=1: ORB_SLAM3 ────────────────────────────────────────────────── #
    orbslam3_node = TimerAction(
        period=1.0,
        actions=[
            Node(
                condition=use_orbslam3,
                package=LaunchConfiguration('orb_pkg'),
                executable=LaunchConfiguration('orb_exe'),
                name='orb_slam3',
                parameters=[{
                    'vocabulary_file_path': LaunchConfiguration('orb_vocab'),
                    'settings_file_path':   orb_cfg,
                }],
                remappings=[
                    ('/camera/left',  '/d455/infra1/image_rect_raw'),
                    ('/camera/right', '/d455/infra2/image_rect_raw'),
                    ('/imu',          '/d455/imu/data'),
                ],
                output='screen',
            )
        ],
    )

    # ── t=2: VIO bridge (OpenVINS) ────────────────────────────────────── #
    vio_bridge_node = TimerAction(
        period=2.0,
        actions=[
            Node(
                condition=use_openvins,
                package='greenhouse_nav',
                executable='vio_bridge',
                name='vio_bridge',
                output='screen',
            )
        ],
    )

    # ── t=2: ORB_SLAM3 bridge ─────────────────────────────────────────── #
    orb_bridge_node = TimerAction(
        period=2.0,
        actions=[
            Node(
                condition=use_orbslam3,
                package='greenhouse_nav',
                executable='orb_slam3_bridge',
                name='orb_slam3_bridge',
                parameters=[mission_cfg],
                output='screen',
            )
        ],
    )

    # ── t=2: Marker detector ──────────────────────────────────────────── #
    marker_node = TimerAction(
        period=2.0,
        actions=[
            Node(
                package='greenhouse_nav',
                executable='marker_detector',
                name='marker_detector',
                parameters=[mission_cfg],
                output='screen',
            )
        ],
    )

    return LaunchDescription(
        args + [
            d455_node,
            openvins_node,
            orbslam3_node,
            vio_bridge_node,
            orb_bridge_node,
            marker_node,
        ]
    )
