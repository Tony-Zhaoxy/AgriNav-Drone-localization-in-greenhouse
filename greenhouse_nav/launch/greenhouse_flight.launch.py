"""
greenhouse_flight.launch.py
============================
Full autonomous greenhouse mission launch file.

Starts all nodes with staggered timing so each layer is ready before the
next depends on it:

  t=0 s  ─ RealSense D455 (colour + depth + stereo IR + IMU)
  t=1 s  ─ VIO backend  (OpenVINS  OR  ORB_SLAM3 stereo-inertial)
  t=2 s  ─ VIO → PX4 bridge  (vio_bridge  OR  orb_slam3_bridge)
  t=2 s  ─ Occupancy grid builder
  t=2 s  ─ Obstacle avoidance CP bridge
  t=2 s  ─ DWA local planner
  t=2 s  ─ Safety monitor
  t=2 s  ─ Marker detector
  t=5 s  ─ Mission executor  (OpenVINS default)
  t=10 s ─ Mission executor  (ORB_SLAM3: extra time to load vocabulary + init)

Usage examples
--------------
# Default — OpenVINS backend, 10 m row length
ros2 launch greenhouse_nav greenhouse_flight.launch.py

# ORB_SLAM3 backend
ros2 launch greenhouse_nav greenhouse_flight.launch.py \\
    vio_backend:=orbslam3 \\
    orb_vocab:=/path/to/ORBvoc.txt

# Custom row length / altitude
ros2 launch greenhouse_nav greenhouse_flight.launch.py \\
    mission_distance:=15.0 takeoff_height:=1.8

Launch arguments
----------------
vio_backend          openvins | orbslam3          (default: openvins)
orb_vocab            Path to ORBvoc.txt            (required if vio_backend=orbslam3)
orb_pkg              ORB_SLAM3 ROS 2 package name  (default: orb_slam3_ros2)
orb_exe              ORB_SLAM3 executable name     (default: stereo_inertial)
mission_distance     Row length in metres          (default: 10.0)
takeoff_height       Flight altitude AGL in metres (default: 1.5)
require_marker_init  Wait for ID-0 marker before   (default: true)
                     starting the mission
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg        = get_package_share_directory('greenhouse_nav')
    mission_cfg = os.path.join(pkg, 'config', 'mission.yaml')
    vio_cfg     = os.path.join(pkg, 'config', 'd455_vio.yaml')
    orb_cfg     = os.path.join(pkg, 'config', 'd455_orbslam3.yaml')

    # ── Launch arguments ──────────────────────────────────────────────── #
    args = [
        DeclareLaunchArgument(
            'vio_backend', default_value='openvins',
            description='VIO backend: openvins | orbslam3'),

        DeclareLaunchArgument(
            'orb_vocab', default_value='/opt/ORB_SLAM3/Vocabulary/ORBvoc.txt',
            description='Path to ORBvoc.txt (only used when vio_backend=orbslam3)'),

        DeclareLaunchArgument(
            'orb_pkg', default_value='orb_slam3_ros2',
            description='ORB_SLAM3 ROS 2 wrapper package name'),

        DeclareLaunchArgument(
            'orb_exe', default_value='stereo_inertial',
            description='ORB_SLAM3 ROS 2 wrapper executable name'),

        DeclareLaunchArgument(
            'mission_distance', default_value='10.0',
            description='Row length to fly in metres'),

        DeclareLaunchArgument(
            'takeoff_height', default_value='1.5',
            description='Flight altitude AGL in metres'),

        DeclareLaunchArgument(
            'require_marker_init', default_value='true',
            description='If true, hold until ID-0 marker is detected before flying'),
    ]

    # Convenience booleans for IfCondition
    use_openvins = IfCondition(
        PythonExpression(["'", LaunchConfiguration('vio_backend'), "' == 'openvins'"]))
    use_orbslam3 = IfCondition(
        PythonExpression(["'", LaunchConfiguration('vio_backend'), "' == 'orbslam3'"]))

    # Mission executor starts later when using ORB_SLAM3 (vocabulary load time)
    mission_delay = PythonExpression(
        ["10.0 if '", LaunchConfiguration('vio_backend'), "' == 'orbslam3' else 5.0"])

    # ── t=0: RealSense D455 ───────────────────────────────────────────── #
    # Both stereo IR cameras are enabled for stereo VIO (OpenVINS and ORB_SLAM3).
    # The IR dot projector must be disabled separately before launch:
    #   ros2 param set /camera/camera depth_module.emitter_enabled 0
    d455_node = Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        name='d455',
        namespace='d455',
        parameters=[{
            'enable_color':            True,
            'enable_depth':            True,
            'enable_infra1':           True,   # left IR  — stereo VIO input
            'enable_infra2':           True,   # right IR — stereo VIO input
            'enable_gyro':             True,
            'enable_accel':            True,
            'unite_imu_method':        'linear_interpolation',
            'align_depth.enable':      True,   # depth aligned to colour for occupancy grid
            'depth_fps':               30,
            'color_fps':               30,
            'infra_fps':               30,
            'gyro_fps':                400,
            'accel_fps':               250,
            'depth_width':             640,
            'depth_height':            480,
            'color_width':             640,
            'color_height':            480,
            'infra_width':             640,
            'infra_height':            480,
            'emitter_enabled':         0,      # disable IR projector (important!)
        }],
        output='screen',
    )

    # ── t=1: OpenVINS (stereo MSCKF) ─────────────────────────────────── #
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

    # ── t=1: ORB_SLAM3 stereo-inertial ───────────────────────────────── #
    # Remaps D455 topics to the names ORB_SLAM3 wrapper expects.
    # Topic names vary slightly between wrappers; adjust remappings if needed.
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
                    # Stereo IR images
                    ('/camera/left',  '/d455/infra1/image_rect_raw'),
                    ('/camera/right', '/d455/infra2/image_rect_raw'),
                    # IMU (united accel + gyro from D455 driver)
                    ('/imu',          '/d455/imu/data'),
                ],
                output='screen',
            )
        ],
    )

    # ── t=2: VIO → PX4 bridge (OpenVINS) ─────────────────────────────── #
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

    # ── t=2: ORB_SLAM3 → PX4 bridge ──────────────────────────────────── #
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

    # ── t=2: Occupancy grid builder ───────────────────────────────────── #
    occ_grid_node = TimerAction(
        period=2.0,
        actions=[
            Node(
                package='greenhouse_nav',
                executable='occupancy_grid',
                name='occupancy_grid_builder',
                parameters=[mission_cfg],
                output='screen',
            )
        ],
    )

    # ── t=2: Obstacle avoidance (PX4 CP bridge) ───────────────────────── #
    cp_node = TimerAction(
        period=2.0,
        actions=[
            Node(
                package='greenhouse_nav',
                executable='obstacle_avoidance',
                name='obstacle_avoidance_cp',
                parameters=[mission_cfg],
                output='screen',
            )
        ],
    )

    # ── t=2: DWA local planner ────────────────────────────────────────── #
    dwa_node = TimerAction(
        period=2.0,
        actions=[
            Node(
                package='greenhouse_nav',
                executable='dwa_planner',
                name='dwa_planner',
                parameters=[
                    mission_cfg,
                    {
                        'takeoff_height': LaunchConfiguration('takeoff_height'),
                    },
                ],
                output='screen',
            )
        ],
    )

    # ── t=2: Safety monitor ───────────────────────────────────────────── #
    safety_node = TimerAction(
        period=2.0,
        actions=[
            Node(
                package='greenhouse_nav',
                executable='safety_monitor',
                name='safety_monitor',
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

    # ── t=5 or t=10: Mission executor ─────────────────────────────────── #
    # Delayed longer for ORB_SLAM3 to finish loading its vocabulary file and
    # complete stereo-inertial initialisation before the mission starts.
    mission_node = TimerAction(
        period=mission_delay,
        actions=[
            Node(
                package='greenhouse_nav',
                executable='mission_executor',
                name='mission_executor',
                parameters=[
                    mission_cfg,
                    {
                        'mission_distance':   LaunchConfiguration('mission_distance'),
                        'takeoff_height':     LaunchConfiguration('takeoff_height'),
                        'require_marker_init': LaunchConfiguration('require_marker_init'),
                    },
                ],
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
            occ_grid_node,
            cp_node,
            dwa_node,
            safety_node,
            marker_node,
            mission_node,
        ]
    )
