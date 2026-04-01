# Visualizing Flight Data

Bags are saved automatically to `~/bags/flight_YYYYMMDD_HHMMSS/` on the Jetson.
Three tools cover different needs:

| Tool | Best for | Requires ROS? |
|---|---|---|
| `plot_flight.py` | Quick PNG report — trajectory, altitude, obstacles | No |
| RViz2 + bag playback | Spatial replay — map, pose, occupancy grid | Yes (Jetson or x86) |
| PlotJuggler | Interactive time-series — zoom, overlay, correlate | Yes |

---

## 1. Python Plot (no ROS needed, works on x86)

### Install dependencies

```bash
pip install mcap-ros2-support matplotlib numpy
```

### Run

```bash
python3 scripts/plot_flight.py ~/bags/flight_20260331_143022/
```

Produces `~/bags/flight_20260331_143022/flight_plot.png` with four panels:

| Panel | Shows |
|---|---|
| Top-down trajectory | VIO path (blue) + PX4 EKF2 path (orange) + marker detections (yellow stars) |
| Altitude vs time | VIO altitude, PX4 altitude, safety ceiling line at 2.2m |
| Obstacle clearance | Forward min distance with hard-stop (0.55m), slow-zone (1.50m), PX4 CP (0.20m) lines |
| Event timeline | Safety triggers, DWA state changes, mission phase changes |

### Output example interpretation

```
Duration: 87.3s  |  VIO msgs: 2619  |  PX4 msgs: 873  |  Obstacle msgs: 2619
Saved: ~/bags/flight_20260331_143022/flight_plot.png
```

- If `VIO msgs: 0` → bag was recorded but VIO never published (check launch)
- If altitude plot shows sudden jump → VIO reinitialization event
- If obstacle clearance drops below 0.55m line → DWA hard-stop was triggered

### Convert sqlite3 bag to MCAP (if needed)

ROS 2 Humble defaults to MCAP but older setups may use sqlite3:

```bash
ros2 bag convert \
  -i ~/bags/flight_20260331_143022/ \
  -o ~/bags/flight_20260331_143022_mcap/ \
  --storage mcap
```

---

## 2. RViz2 Replay

Use this for spatial visualization: drone position in 3D space overlaid on the occupancy grid.

### Step 1 — Open RViz with the flight replay config

```bash
cd ~/Documents/AgriNav-Drone-localization-in-greenhouse/greenhouse_nav
source install/setup.bash
rviz2 -d config/flight_replay.rviz
```

### Step 2 — Play the bag

In a second terminal:

```bash
source install/setup.bash
ros2 bag play ~/bags/flight_20260331_143022/ --clock
```

`--clock` makes RViz use bag time so playback is synchronized.

### Step 3 — Control playback

```bash
# Pause / resume
ros2 bag play ... --pause-on-start    # start paused, press Space to play

# Slow motion (half speed)
ros2 bag play ... -r 0.5

# Fast forward (2×)
ros2 bag play ... -r 2.0
```

### What you will see in RViz

| Display | Topic | What it shows |
|---|---|---|
| DroneTrajectory | `/replay/path` | Accumulated flight path (cyan line) |
| VIO_Pose | `/poseimu` | Current VIO pose + position covariance ellipse (orange arrow) |
| ORBSLAM3_Pose | `/orb_slam3/camera_pose` | ORB-SLAM3 pose (green arrow, if used) |
| MarkerPose | `/marker/pose` | ArUco marker positions (yellow axes) |
| Map | `/local_occupancy_grid` | Obstacle map around the drone |

> **Note on DroneTrajectory:** RViz's Path display needs a `nav_msgs/Path` topic.
> The bag records raw poses. To accumulate them into a path during replay, run the
> path accumulator node (see below).

### Path accumulator (run alongside bag playback)

```bash
# In a third terminal
ros2 run greenhouse_nav pose_to_path
```

This node (see Step 4 below) subscribes to `/poseimu` and republishes as
`/replay/path` (nav_msgs/Path) so RViz can display the accumulated trajectory.

> If you skip this, disable the DroneTrajectory display in RViz and use
> VIO_Pose alone — you will see the drone move but without a trail.

---

## 3. PlotJuggler (interactive time-series)

PlotJuggler is the best tool for correlating signals over time (e.g., "did the
obstacle clearance drop right before the safety trigger?").

### Install

```bash
sudo apt install ros-humble-plotjuggler-ros
```

### Open

```bash
source /opt/ros/humble/setup.bash
ros-humble-plotjuggler
```

Or with a live system:
```bash
ros2 run plotjuggler plotjuggler
```

### Load a bag

1. File → Open → select your `.mcap` file
2. In the left panel, expand topics and drag signals to the plot area

### Useful signal paths to plot

| Signal path | What it shows |
|---|---|
| `/poseimu/pose/pose/position/x` | VIO X position |
| `/poseimu/pose/pose/position/y` | VIO Y position |
| `/poseimu/pose/pose/position/z` | VIO Z position (negative = up in ROS) |
| `/fmu/out/vehicle_local_position_v1/x` | PX4 EKF2 X |
| `/fmu/out/vehicle_local_position_v1/z` | PX4 EKF2 altitude (NED, negate for up) |

> For JSON status strings (`/safety/status`, `/dwa/status`, etc.),
> use Plugins → ROS2 Topic Subscriber to stream them live, or read the bag
> log with `ros2 bag info`.

---

## 4. Quick bag inspection (no tools needed)

```bash
# List all topics and message counts
ros2 bag info ~/bags/flight_20260331_143022/

# Print last 20 safety events
ros2 bag play ~/bags/flight_20260331_143022/ \
  --topics /safety/status \
  --start-paused | ros2 topic echo /safety/status

# Echo DWA states during replay
ros2 bag play ~/bags/flight_20260331_143022/ -r 5.0 &
ros2 topic echo /dwa/status
```

---

## 5. Pose-to-Path node (needed for RViz trajectory trail)

This small node accumulates `/poseimu` poses into a `nav_msgs/Path` for RViz.
Add it to `greenhouse_nav/greenhouse_nav/pose_to_path.py`:

```python
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped

class PoseToPath(Node):
    def __init__(self):
        super().__init__('pose_to_path')
        self._path = Path()
        self._path.header.frame_id = 'odom'
        self.create_subscription(
            PoseWithCovarianceStamped, '/poseimu', self._cb, 10)
        self._pub = self.create_publisher(Path, '/replay/path', 10)

    def _cb(self, msg):
        ps = PoseStamped()
        ps.header = msg.header
        ps.pose   = msg.pose.pose
        self._path.poses.append(ps)
        self._path.header.stamp = msg.header.stamp
        self._pub.publish(self._path)

def main(args=None):
    rclpy.init(args=args)
    rclpy.spin(PoseToPath())
    rclpy.shutdown()

if __name__ == '__main__':
    main()
```

Register it in `setup.py` under `console_scripts`:
```python
'pose_to_path = greenhouse_nav.pose_to_path:main',
```

Then rebuild:
```bash
cd greenhouse_nav
colcon build --packages-select greenhouse_nav
source install/setup.bash
```

---

## Workflow summary

```
After flight
    ↓
ros2 bag info ~/bags/flight_*/          ← check what was recorded
    ↓
python3 scripts/plot_flight.py ~/bags/flight_*/    ← quick PNG report
    ↓
If you need more detail:
    ├── rviz2 + ros2 bag play            ← spatial replay
    └── plotjuggler                      ← time-series correlation
```
