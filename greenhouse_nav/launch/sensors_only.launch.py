"""
sensors_only.launch.py
=======================
Launch ONLY sensors + VIO + bridge. No flight nodes.
Use this during bench testing and VIO calibration verification.

Steps:
  1. Place drone on desk (props OFF or removed)
  2. ros2 launch greenhouse_nav sensors_only.launch.py
  3. ros2 topic echo /ov_msckf/poseimu
  4. Move drone by hand — verify position tracks cleanly
  5. ros2 topic echo /fmu/out/vehicle_local_position
     → x/y/z should mirror OpenVINS output after VIO bridge
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg     = get_package_share_directory('greenhouse_nav')
    vio_cfg = os.path.join(pkg, 'config', 'd455_vio.yaml')

    d455_node = Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        name='d455',
        namespace='d455',
        parameters=[{
            'enable_color':       True,
            'enable_depth':       True,
            'enable_gyro':        True,
            'enable_accel':       True,
            'unite_imu_method':   'linear_interpolation',
            'depth_fps':          30,
            'color_fps':          30,
            'gyro_fps':           400,
            'accel_fps':          250,
        }],
        output='screen',
    )

    ov_cfg = '/home/scidrone/ws_openvins/src/open_vins/config/rs_d455/estimator_config.yaml'

    openvins_node = Node(
        package='ov_msckf',
        executable='run_subscribe_msckf',
        name='openvins',
        arguments=[ov_cfg],
        output='screen',
)
    vio_bridge_node = Node(
        package='greenhouse_nav',
        executable='vio_bridge',
        name='vio_bridge',
        output='screen',
    )

    return LaunchDescription([
        d455_node,
        openvins_node,
        vio_bridge_node,
    ])
