# Marker Pose Bridge — Simulation & Test Guide

Run on any x86 / aarch64 PC with Ubuntu 22.04 (no drone hardware required).

---

## What is being tested

`marker_pose_bridge` is the VIO backup system.  When OpenVINS stops
publishing `/poseimu` for longer than 0.5 s, this node:

1. Computes the drone's absolute NED position from ArUco solvePnP + known
   marker world positions
2. Publishes corrective `VehicleOdometry` to PX4 EKF2
3. Goes silent again the instant VIO recovers

Two test suites are provided:

| File | Needs ROS 2? | Duration |
|------|-------------|----------|
| `test/test_marker_bridge_math.py` | **No** — pure Python | ~1 s |
| `test/sim_marker_bridge.py`        | **Yes** — ROS 2 + px4_msgs | ~40 s |

---

## 1. Install prerequisites (one-time)

### ROS 2 Humble

```bash
# Ubuntu 22.04 only — skip if already installed
sudo apt update && sudo apt install -y curl gnupg lsb-release
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) \
  signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
  http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list
sudo apt update
sudo apt install -y ros-humble-desktop python3-colcon-common-extensions
```

### Python dependencies

```bash
pip3 install numpy pytest opencv-python pyyaml
```

### px4_msgs (needed for the ROS 2 simulation only)

```bash
mkdir -p ~/px4_ws/src && cd ~/px4_ws/src
git clone https://github.com/PX4/px4_msgs.git --branch release/1.14
cd ~/px4_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
```

---

## 2. Clone and build greenhouse_nav

```bash
cd ~
git clone https://github.com/<your-repo>/AgriNav-Drone-localization-in-greenhouse.git
cd AgriNav-Drone-localization-in-greenhouse/greenhouse_nav

source /opt/ros/humble/setup.bash
source ~/px4_ws/install/setup.bash    # px4_msgs

colcon build
source install/setup.bash
```

---

## 3. Run the math unit tests (no ROS 2 needed)

```bash
cd ~/AgriNav-Drone-localization-in-greenhouse/greenhouse_nav

# Option A — run standalone
python3 test/test_marker_bridge_math.py

# Option B — run with pytest for coloured output
pytest test/test_marker_bridge_math.py -v
```

**Expected output:**

```
  PASS  TestZeroTilt.test_directly_above_marker_facing_north
  PASS  TestZeroTilt.test_drone_right_of_marker_facing_north
  PASS  TestZeroTilt.test_drone_south_of_marker_facing_north
  PASS  TestTenDegreeTilt.test_altitude_variation
  PASS  TestTenDegreeTilt.test_approaching_marker_id0
  PASS  TestTenDegreeTilt.test_approaching_marker_id10_at_row_end
  PASS  TestTenDegreeTilt.test_directly_above_marker
  PASS  TestTenDegreeTilt.test_lateral_offset
  PASS  TestHeadingVariations.test_heading_45deg
  PASS  TestHeadingVariations.test_heading_east_drone_west_of_marker
  PASS  TestHeadingVariations.test_heading_south_drone_north_of_marker
  PASS  TestHeadingVariations.test_heading_west_drone_east_of_marker
  PASS  TestDistanceValidation.test_nominal_detection_range
  PASS  TestDistanceValidation.test_too_close_rejected
  PASS  TestDistanceValidation.test_too_far_rejected
  PASS  TestTiltCompensation.test_pure_down_vector_tilt_invariant
  PASS  TestTiltCompensation.test_tilt_cross_coupling_eliminated
  PASS  TestRvecToQuat.test_180_deg_rotation_about_z
  PASS  TestRvecToQuat.test_identity_matrix
  PASS  TestRvecToQuat.test_unit_norm
  PASS  TestYawToQuatWXYZ.test_90_deg_yaw
  PASS  TestYawToQuatWXYZ.test_unit_norm
  PASS  TestYawToQuatWXYZ.test_zero_yaw
  =======================================================
    23 passed   0 failed
  =======================================================
```

---

## 4. Run the ROS 2 integration simulation

The `--launch` flag starts `marker_pose_bridge` automatically:

```bash
cd ~/AgriNav-Drone-localization-in-greenhouse/greenhouse_nav
source /opt/ros/humble/setup.bash
source ~/px4_ws/install/setup.bash
source install/setup.bash

python3 test/sim_marker_bridge.py --launch
```

Takes ~40 seconds. **Expected output:**

```
[INFO] Launching marker_pose_bridge ...
[INFO] Waiting for bridge status topic (DDS discovery) ...

[INFO] T0  VIO publishing at 30 Hz for 3 s ...
  [PASS]  T0  Bridge inactive while VIO is healthy
             status.active=False  (expect False)

[INFO] T3  Dropping VIO, waiting 1.5 s ...
  [PASS]  T3  VIO age > timeout after silence
             vio_age_sec=0.95  (expect > 0.5)

[INFO] T3.5 Publishing marker 0 at 1.5m altitude (directly above) ...
  [PASS]  T3.5 Marker 0 above: NED ≈ [0, 0, -1.5]
             got NED=(-0.000,0.000,-1.500)  err=0.0000m

[INFO] T5  Drone 1m south of marker 0, heading=0 ...
  [PASS]  T5   Marker 0 approach: NED ≈ [-1, 0, -1.5]
             got NED=(-1.000,0.000,-1.500)  err=0.0000m

[INFO] T7  Drone 1m south of marker 10 (NED=[10,0,0]), heading=0 ...
  [PASS]  T7   Marker 10 row-end: NED ≈ [9, 0, -1.5]
             got NED=(9.000,0.000,-1.500)  err=0.0000m

[INFO] T9  Publishing unknown marker ID=5 ...
  [PASS]  T9   Unknown marker ID=5: bridge stays silent
             received 0 odometry messages (expect 0)

[INFO] T11 Publishing marker 0 at 5m distance (too far) ...
  [PASS]  T11  Marker at 5m: rejected by distance gate
             dist=5.22m  received 0 messages (expect 0)

[INFO] T13 Resuming VIO for 2 s — bridge should go silent ...
  [PASS]  T13  Bridge inactive after VIO recovery
             status.active=False  (expect False)

=======================================================
  8/8 tests passed
=======================================================
```

### Manual mode (two terminals)

If you prefer to run the bridge separately for easier log inspection:

```bash
# Terminal 1 — launch marker_pose_bridge
source /opt/ros/humble/setup.bash && source ~/px4_ws/install/setup.bash
source install/setup.bash
MAP=$(ros2 pkg prefix greenhouse_nav)/share/greenhouse_nav/config/marker_map.yaml
ros2 run greenhouse_nav marker_pose_bridge \
  --ros-args \
  -p marker_map_file:=$MAP \
  -p camera_tilt_deg:=10.0 \
  -p vio_fallback_timeout_sec:=0.5 \
  -p max_marker_dist_m:=4.0

# Terminal 2 — run simulation
source /opt/ros/humble/setup.bash && source ~/px4_ws/install/setup.bash
source install/setup.bash
python3 test/sim_marker_bridge.py
```

---

## 5. What each test checks

| Test | Scenario | Pass condition |
|------|----------|---------------|
| T0  | VIO healthy at 30 Hz for 3 s | `/marker_bridge/status` active=false |
| T3  | VIO silent for 1.5 s | `vio_age_sec > 0.5` |
| T3.5 | Marker 0 directly below at 1.5 m | NED ≈ [0, 0, −1.5] ± 0.05 m |
| T5  | Drone 1 m south of marker 0 | NED ≈ [−1, 0, −1.5] ± 0.05 m |
| T7  | Drone 1 m south of marker 10 (at 10 m) | NED ≈ [9, 0, −1.5] ± 0.05 m |
| T9  | Unknown marker ID=5 | Bridge publishes nothing |
| T11 | Marker 0 at 5 m (> 4 m gate) | Bridge publishes nothing |
| T13 | VIO recovers | active=false within 0.5 s |

---

## 6. Customising the marker map

Edit `config/marker_map.yaml` to match your greenhouse layout, then
rebuild and re-source:

```bash
colcon build && source install/setup.bash
```

The NED origin must match where VIO initialises.  Place marker ID=0 at
the takeoff spot and set its `ned: [0.0, 0.0, 0.0]`.  All other markers
are measured in metres from there (North/East/Down).

---

## 7. Monitoring during a real flight

```bash
# Watch bridge activation in real time
ros2 topic echo /marker_bridge/status

# Verify position output
ros2 topic echo /fmu/in/vehicle_visual_odometry --field position

# Check VIO health
ros2 topic hz /poseimu      # expect ~30 Hz when healthy
```

If `status.active` flips to `true` during flight, the bridge is covering
for VIO.  Any detection at a known marker will be logged:

```
[FALLBACK] marker=0 NED=(0.01,0.02,-1.49) dist=1.50m  vio_age=0.8s
```
