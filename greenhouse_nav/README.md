# greenhouse_nav

Vision-based indoor drone navigation for agricultural greenhouses.
**Hardware:** Holybro X500 V2 · Intel RealSense D455 · Pixhawk 6X · Jetson Orin NX · Optical Flow & Distance Sensor · DroneCAN RM3100 Compass

---

## What This Package Does

Implements a complete autonomous navigation stack for a drone to:

1. **Take off** to a configurable altitude (default 1.5 m) indoors without GPS
2. **Fly forward** 10–15 m through an open space (4–5 m wide) containing random obstacles (trees, poles, stands)
3. **Avoid obstacles** in real-time using depth-camera-based occupancy grids and DWA local planning
4. **U-turn** (yaw in place 180°) at the far end
5. **Return** to the starting point, avoiding the same obstacles from the other direction
6. **Land** automatically

The system works in **GPS-denied environments** using Visual-Inertial Odometry (VIO) from the D455 camera + IMU.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Jetson Orin NX                           │
│                                                                 │
│  D455 Color+IMU ──→ OpenVINS ──→ vio_bridge ──→ PX4 EKF2      │
│                                                                 │
│  D455 Depth ──→ occupancy_grid ──→ dwa_planner ──→ PX4 vel     │
│             └──→ obstacle_avoidance ──→ PX4 CP (backup)        │
│                                                                 │
│  mission_executor ──→ /mission/goal ──→ dwa_planner            │
│                                                                 │
│  safety_monitor (independent watchdog — triggers NAV_LAND)      │
└─────────────────────────────────────────────────────────────────┘
                              │ uXRCE-DDS UDP
┌─────────────────────────────────────────────────────────────────┐
│                    Pixhawk 6X (PX4 firmware)                    │
│  EKF2 ← VIO pose  │  CP ← ObstacleDistance  │  Motor outputs   │
└─────────────────────────────────────────────────────────────────┘
```

### Node Summary

| Node | Role |
|---|---|
| `vio_bridge` | Relays OpenVINS pose to PX4 EKF2 (ENU→NED conversion) |
| `occupancy_grid` | Projects D455 depth into 2D bird's-eye obstacle map |
| `dwa_planner` | Dynamic Window Approach local planner — computes safe velocity commands |
| `obstacle_avoidance` | Feeds PX4's built-in Collision Prevention as a hardware safety net |
| `mission_executor` | State machine: IDLE→TAKEOFF→FORWARD→UTURN→RETURN→LAND |
| `safety_monitor` | Independent watchdog — lands drone if VIO is lost or altitude exceeded |

---

## Directory Structure

```
greenhouse_nav_ws/
└── src/
    └── greenhouse_nav/
        ├── greenhouse_nav/
        │   ├── __init__.py
        │   ├── vio_bridge.py          # VIO → PX4 bridge
        │   ├── occupancy_grid.py      # Depth → 2D obstacle map
        │   ├── dwa_planner.py         # DWA local planner
        │   ├── mission_executor.py    # Flight state machine
        │   ├── safety_monitor.py      # Independent watchdog
        │   ├── obstacle_avoidance.py  # PX4 Collision Prevention feeder
        │   └── set_px4_params.py      # One-time PX4 parameter setup
        ├── config/
        │   ├── d455_vio.yaml          # OpenVINS configuration
        │   └── mission.yaml           # All tunable parameters
        ├── launch/
        │   ├── greenhouse_flight.launch.py   # Full mission launch
        │   └── sensors_only.launch.py        # Bench test / calibration
        ├── test/
        │   └── test_vio_bridge.py            # Unit tests
        ├── package.xml
        ├── setup.py
        └── setup.cfg
```

---

## Prerequisites

### System Requirements

- **Jetson Orin NX** running Ubuntu 22.04 (JetPack 6.x)
- **ROS 2 Humble** (desktop or base install)
- **PX4 Autopilot** v1.14+ on Pixhawk 6X
- Python 3.10+

---

## Installation

### Step 1 — Install ROS 2 Humble

Follow the [official ROS 2 Humble install guide](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html), then:

```bash
sudo apt install -y \
  ros-humble-desktop \
  python3-colcon-common-extensions \
  python3-rosdep

source /opt/ros/humble/setup.bash
echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
```

### Step 2 — Install RealSense SDK + ROS wrapper

```bash
# RealSense SDK
sudo apt install -y ros-humble-realsense2-camera ros-humble-realsense2-description

# Verify D455 is detected
rs-enumerate-devices | grep D455
```

### Step 3 — Install Python dependencies

```bash
pip3 install numpy scipy --break-system-packages
```

### Step 4 — Set up uXRCE-DDS Agent (Jetson ↔ PX4)

```bash
git clone https://github.com/eProsima/Micro-XRCE-DDS-Agent.git
cd Micro-XRCE-DDS-Agent
mkdir build && cd build
cmake .. -DUXRCE_TRANSPORT=udp
make -j$(nproc)
sudo make install
```

### Step 5 — Install px4_msgs (must match your PX4 firmware version)

```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src

# Check your PX4 firmware version first!
# For PX4 v1.14.x:
git clone -b release/1.14 https://github.com/PX4/px4_msgs.git

cd ~/ros2_ws
colcon build --packages-select px4_msgs
source install/setup.bash
```

### Step 6 — Install OpenVINS

```bash
cd ~/ros2_ws/src
git clone https://github.com/rpng/open_vins.git
cd ~/ros2_ws

# Install OpenVINS dependencies
sudo apt install -y \
  libeigen3-dev \
  libopencv-dev \
  ros-humble-cv-bridge

colcon build --packages-select ov_core ov_init ov_msckf \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
```

### Step 7 — Build greenhouse_nav

```bash
cd ~/ros2_ws/src
# Clone or copy the greenhouse_nav package here
git clone <your-repo-url> greenhouse_nav   # or copy from download

cd ~/ros2_ws
colcon build --packages-select greenhouse_nav
source install/setup.bash
echo "source ~/ros2_ws/install/setup.bash" >> ~/.bashrc
```

### Step 8 — Camera-IMU Calibration with Kalibr (IMPORTANT)

The `config/d455_vio.yaml` contains approximate intrinsics. For reliable VIO you **must** replace these with calibrated values.

```bash
# Install Kalibr (follow https://github.com/ethz-asl/kalibr/wiki/installation)

# Print an April Grid calibration target (provided in Kalibr repo)
# Record calibration rosbag with drone stationary then moved through
# all orientations (excite all 6 DOF):
ros2 bag record /d455/color/image_raw /d455/imu/data -o calib_bag

# Run calibration
kalibr_calibrate_cameras_imu \
  --target april_grid.yaml \
  --bag calib_bag/calib_bag_0.db3 \
  --cams /d455/color/image_raw \
  --imu /d455/imu/data \
  --models pinhole-equi \
  --imu-models calibrated

# Copy fx, fy, cx, cy, distortion coeffs, and T_cam_imu into:
# config/d455_vio.yaml  AND  config/mission.yaml (occupancy_grid_builder section)
```

### Step 9 — Set PX4 Parameters (One-time)

Connect Pixhawk via USB and run:

```bash
# Start MAVROS2 (if not using uXRCE-DDS directly)
ros2 launch mavros px4.launch fcu_url:=serial:///dev/ttyACM0:921600

# In a new terminal:
python3 ~/ros2_ws/src/greenhouse_nav/greenhouse_nav/set_px4_params.py
```

Or set manually in QGroundControl under Vehicle Setup → Parameters:

| Parameter | Value | Notes |
|---|---|---|
| `EKF2_EV_CTRL` | 15 | Enable all vision fusion |
| `EKF2_EV_DELAY` | 50 | Tune with innovations log |
| `EKF2_HGT_REF` | 3 | Use vision for height |
| `EKF2_GPS_CTRL` | 0 | Disable GPS indoors |
| `EKF2_OF_CTRL` | 1 | Enable optical flow |
| `EKF2_RNG_CTRL` | 1 | Enable rangefinder |
| `CP_DIST` | 0.8 | Collision prevention clearance (m) |
| `CP_DELAY` | 0.4 | CP sensor latency |
| `CP_GO_NO_DATA` | 0 | Stop if depth data lost |
| `MPC_POS_MODE` | 0 | Required for CP |
| `MPC_XY_VEL_MAX` | 0.8 | Max horizontal speed |
| `MPC_LAND_SPEED` | 0.3 | Landing speed |
| `COM_RCL_EXCEPT` | 4 | No RC-loss failsafe in offboard |

**Reboot Pixhawk after setting parameters.**

---

## Running the System

### Terminal Setup

Every new terminal needs:
```bash
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
```

### Start uXRCE-DDS Agent (required before any flight)

```bash
# Leave running in a dedicated terminal
MicroXRCEAgent udp4 -p 8888
```

Configure PX4 to connect:
QGC → Parameters → `UXRCE_DDS_CFG = 1` (Ethernet) or via serial.

---

## Testing Scenarios

Work through these in order. **Never skip a scenario.**

---

### Scenario 0 — Bench Test, Props Off

**Goal:** Verify VIO initializes and PX4 receives pose. No flying.

```bash
# Terminal 1: uXRCE-DDS agent
MicroXRCEAgent udp4 -p 8888

# Terminal 2: sensors only
ros2 launch greenhouse_nav sensors_only.launch.py
```

**Verification checks:**

```bash
# Check 1: OpenVINS is publishing
ros2 topic echo /ov_msckf/poseimu --once
# Expected: position.x/y/z values, not all zeros, covariance reasonable

# Check 2: VIO bridge is converting and publishing
ros2 topic echo /fmu/in/vehicle_visual_odometry --once
# Expected: NED coordinates, q=[w,x,y,z], position_variance populated

# Check 3: PX4 EKF2 is accepting VIO (most important)
ros2 topic echo /fmu/out/vehicle_local_position --once
# Expected: xy_valid=true, z_valid=true — if false, EKF2_EV_CTRL is not set

# Check 4: Move drone by hand 1m North
# vehicle_local_position.x should increase by ~1.0m
# Drift should be <5cm over 2m of movement
```

**Pass criteria:** Position tracks hand movement, drift < 5 cm over 2 m.

---

### Scenario 1 — Hover Test, 0.5 m, Tethered

**Goal:** First armed flight. Verify stable hover. Props ON. Use tether/spotter.

Edit `config/mission.yaml`:
```yaml
mission_executor:
  ros__parameters:
    mission_distance: 0.5   # fly only 0.5m — effectively a hover test
    takeoff_height: 0.8
```

```bash
ros2 launch greenhouse_nav greenhouse_flight.launch.py \
  mission_distance:=0.5 takeoff_height:=0.8
```

**Monitor in real-time:**
```bash
# Watch altitude
ros2 topic echo /fmu/out/vehicle_local_position --field z

# Watch VIO quality (innovations should be small)
ros2 topic echo /fmu/out/estimator_innovations

# Watch mission phase
ros2 topic echo /mission/status

# Watch safety monitor
ros2 topic echo /safety/status
```

**Pass criteria:** Drone hovers at 0.8 m ± 0.15 m, no unexpected drift, lands within 0.4 m of takeoff point.

---

### Scenario 2 — Short Straight Flight, No Obstacles

**Goal:** Verify forward flight and U-turn. No obstacles placed yet.

```yaml
# mission.yaml
mission_executor:
  ros__parameters:
    mission_distance: 5.0
    takeoff_height: 1.5
```

```bash
ros2 launch greenhouse_nav greenhouse_flight.launch.py \
  mission_distance:=5.0
```

**Pass criteria:** Drone flies 5 m forward, yaws 180°, returns within 0.5 m of origin.

---

### Scenario 3 — Full 10 m Flight, No Obstacles

**Goal:** Verify full mission distance before adding obstacles.

```bash
ros2 launch greenhouse_nav greenhouse_flight.launch.py \
  mission_distance:=10.0
```

**Pass criteria:** Complete return within 0.6 m of takeoff point after 10 m mission.

---

### Scenario 4 — Single Pole/Stand, Center of Path at 5 m

**Goal:** First obstacle avoidance test. Place a thin pole (broomstick, tripod leg) in the center of the flight path at approximately 5 m from takeoff.

```bash
ros2 launch greenhouse_nav greenhouse_flight.launch.py \
  mission_distance:=10.0
```

**Watch the occupancy grid:**
```bash
# In RViz2, add OccupancyGrid display on topic /local_occupancy_grid
# You should see the pole appear as an inflated obstacle ~5m ahead

# Watch DWA status
ros2 topic echo /dwa/status
# Expected output when near obstacle: "OK vx=0.23 vy=0.18 dist=4.5"
# The vy≠0 shows it's steering around the pole
```

**Pass criteria:** Drone navigates around the pole (either side), continues to far waypoint, returns.

---

### Scenario 5 — Tree on Left Side at 7 m

**Goal:** Test with a leafy object (a potted plant works well). Place on the left side, leaving at least 1.3 m gap on the right.

**For trees, increase inflation radius in mission.yaml:**
```yaml
occupancy_grid_builder:
  ros__parameters:
    inflation_radius_m: 1.00   # increase from 0.80 for leafy obstacles
```

```bash
ros2 launch greenhouse_nav greenhouse_flight.launch.py \
  mission_distance:=10.0
```

**Pass criteria:** Drone detects tree, shifts right, clears it, re-centers after passing.

---

### Scenario 6 — Two Obstacles, One Left + One Right

**Goal:** Force the DWA planner to find the gap between two obstacles.

**Setup:** Place obstacles at roughly the same forward distance (~6 m), one 1.0 m left of center, one 1.0 m right of center. Gap between them should be ≥ 1.6 m.

```bash
ros2 launch greenhouse_nav greenhouse_flight.launch.py \
  mission_distance:=10.0
```

**If drone stops (BLOCKED status):**
- Measure actual gap — it may be less than 1.3 m
- Reduce `inflation_radius_m` to 0.65 in mission.yaml and retry

**Pass criteria:** Drone passes through the gap without stopping.

---

### Scenario 7 — 15 m Mission with Mixed Obstacles

**Goal:** Full operational test.

Suggested layout:
```
Start ── 4m ── [POLE center] ── 4m ── [TREE left] ── 4m ── [STAND right] ── Far end
```

```yaml
mission_executor:
  ros__parameters:
    mission_distance: 15.0
    cruise_speed: 0.5   # increase from 0.4 after successful Scenario 6
```

```bash
ros2 launch greenhouse_nav greenhouse_flight.launch.py \
  mission_distance:=15.0
```

---

## Tuning Guide

### VIO is drifting too much

1. Re-run Kalibr calibration — intrinsics are the #1 source of VIO drift
2. Increase `num_pts` in `d455_vio.yaml` (try 300)
3. Reduce `cruise_speed` — VIO degrades at high speed
4. Check lighting — VIO needs at least 50 lux, no harsh shadows

### Drone oscillates laterally

- Reduce `w_smooth` weight in `dwa_planner` (try 1.2)
- Increase `max_accel` slightly (try 0.4)
- Check that `MPC_XY_VEL_MAX` ≤ 0.8

### DWA keeps reporting BLOCKED

- The obstacle is wider than `hard_stop_dist` clearance allows
- Reduce `inflation_radius_m` in steps of 0.05m
- Check that the gap between obstacles is actually ≥ 1.3 m

### Drone stops short of waypoints

- Increase `position_tolerance` in mission.yaml (try 0.40)
- Check VIO drift — if >30 cm, recalibrate
- Tune `EKF2_EV_DELAY` using `estimator_innovations` log

### U-turn overshoots

- Increase `uturn_settle_sec` (try 3.0)
- Reduce `MPC_YAW_RATE_MAX` in PX4 (try 60 deg/s)

---

## Safety Rules

1. **Always fly with a human spotter** who has RC controller ready to take manual control
2. **Set `COM_RCL_EXCEPT = 4`** but keep RC link active as emergency backup
3. **Do not fly in Scenario 4+ without Scenarios 1–3 passing first**
4. **Increase `mission_distance` in 2–3 m increments** — never jump straight to 15 m
5. **Safety monitor auto-lands if VIO is lost > 1 second** — do not disable this
6. **First outdoor→indoor VIO transition**: hover at entrance for 5 seconds before proceeding to allow EKF2 to stabilize

---

## Hardware Connection Reference

```
Jetson Orin NX
  ├── USB3      → RealSense D455
  ├── Ethernet  → Pixhawk 6X (uXRCE-DDS UDP, port 8888)
  └── (optional) USB → Pixhawk 6X serial for parameter setting

Pixhawk 6X
  ├── I2C / DroneCAN → RM3100 Compass
  ├── I2C            → Optical Flow + Distance Sensor
  └── UART/SPI       → RC receiver (keep as emergency backup)
```

---

## Quick Reference Commands

```bash
1) Launch PX4 + Gazebo（T1）

#We use gz_x500_depth here

cd ~/PX4-Autopilot
PX4_SIM_MODEL=gz_x500_depth make px4_sitl gz_x500_depth




2) Build up the Gazebo sim -> Ros2 message bridge

# There are 4 message that we want to be transfered

To OpenVins:
/world/default/model/x500_depth_0/link/camera_link/sensor/IMX214/image
/world/default/model/x500_depth_0/link/camera_link/sensor/camera_imu/imu
/world/default/model/x500_depth_0/link/camera_link/sensor/IMX214/camera_info

To Obstacle Avoidance:
/depth_camera




source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash

ros2 run ros_gz_bridge parameter_bridge \
/world/default/model/x500_depth_0/link/camera_link/sensor/IMX214/image@sensor_msgs/msg/Image@gz.msgs.Image \
/world/default/model/x500_depth_0/link/camera_link/sensor/IMX214/camera_info@sensor_msgs/msg/CameraInfo@gz.msgs.CameraInfo \
/camera_imu@sensor_msgs/msg/Imu@gz.msgs.IMU \
/depth_camera@sensor_msgs/msg/Image@gz.msgs.Image \
/depth_camera/points@sensor_msgs/msg/PointCloud2@gz.msgs.PointCloudPacked





3) Launch Micro XRCE DDS Agent（T2）

This step aims to let ROS2 can see /fmu/*：

MicroXRCEAgent udp4 -p 8888




4) Verify all functions are on（T4）
source /opt/ros/humble/setup.bash

# IMU
ros2 topic echo /imu --once

# CameraInfo
ros2 topic echo /camera/camera_info --once

# Image rate (等几秒)
ros2 topic hz /camera/image_raw

# PX4 DDS topics
ros2 topic list | grep "^/fmu/" | head
ros2 topic echo /fmu/out/vehicle_status_v2 --once




Package Launch Command:

source /opt/ros/humble/setup.bash
source ~/AgriNav/install/setup.bash

ros2 launch greenhouse_nav sensors_only.launch.py





Colcon Build after every workspace rebuid

cd ~/ros2_ws

colcon build --symlink-install

source install/setup.bash
```

---

## License

MIT License — see LICENSE file.
