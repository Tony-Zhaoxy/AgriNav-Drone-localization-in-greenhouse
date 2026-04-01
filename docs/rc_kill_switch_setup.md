# RC Kill Switch Setup

**Platform:** PX4 v1.14 · Pixhawk 6X · QGroundControl

The RC kill switch is the hardware-level last resort. It bypasses all software layers
(ROS nodes, DWA planner, safety_monitor) and immediately cuts motor PWM outputs.

---

## Overview of Safety Layers

| Layer | Trigger | Response |
|---|---|---|
| DWA Planner | Obstacle < 0.55 m forward | Zero velocity (hover) |
| PX4 Collision Prevention | Obstacle < 0.20 m | Firmware velocity clamp |
| Safety Monitor | VIO lost > 1.0 s / altitude > 2.2 m / clearance < 0.15 m | `NAV_LAND` |
| **RC Kill Switch** | **Operator flips switch** | **Immediate motor disarm** |

---

## Step 1 — Assign a Switch Channel on the Transmitter

On your RC transmitter (Taranis / ELRS / FrSky), assign a dedicated **2-position toggle switch**
to an unused channel. Recommended layout:

| Channel | Switch | Function |
|---|---|---|
| CH5 (SF) | 2-pos | Arm  |
| **CH6 (SB)** | **3-pos toggle** | **Kill switch** |
| CH7 (SC) | 3-pos toggle | Offboard Switch |
| CH8 (SG) | 3-pos toggle | Flight mode (Stablized / Attitude / Position) |

Use a physically distinct switch reachable with your left thumb without leaving the throttle.

---

## Step 2 — Map the Channel in PX4

### Option A — QGroundControl GUI

1. Connect Pixhawk 6X via USB.
2. Open QGroundControl → **Vehicle Setup → Safety**.
3. Find **Kill Switch Channel** and set it to your chosen channel (e.g., `6`).
4. Click **Apply and Restart**.

### Option B — MAVLink Console

Open QGC → **Analyze Tools → MAVLink Console**, then run:

```
param set RC_MAP_KILL_SW 6
param save
```

### Option C — `set_px4_params.py`

Add the parameter to the list in `greenhouse_nav/greenhouse_nav/set_px4_params.py`:

```python
{'RC_MAP_KILL_SW': 6},
```

Then run the node once on boot to apply it automatically.

---

## Step 3 — Verify Channel Direction

1. Open QGC → **Radio** tab.
2. Move the kill switch and watch the channel bar.

| Switch position | Expected PWM value |
|---|---|
| OFF (safe / flying) | ~1000 µs (low) |
| ON (kill) | ~2000 µs (high) |

If the values are reversed, use your transmitter's **channel reverse** option for that channel.

---

## Step 4 — Bench Test (props removed)

> **Always remove propellers before bench testing.**

1. Arm the drone in Stabilized or Position mode.
2. Flip the kill switch to ON.
3. Motors must **immediately stop**.
4. Flip the switch back to OFF.
5. Confirm the drone requires **manual re-arming** — it must NOT auto-rearm.

---

## Step 5 — Optional Tuning

### Kill-to-disarm delay

```
COM_KILL_DISARM = 0.0    # seconds held before disarm (0 = instant)
```

Keep at `0` for indoor greenhouse use. Instant disarm is safest in a confined space.

### Separate arm/disarm switch (optional)

If you prefer a dedicated arm switch instead of stick-hold arming:

```
RC_MAP_ARM_SW   = 7    # channel 7 for arm/disarm
COM_ARM_SWISBTN = 0    # 0 = toggle switch, 1 = momentary button
```

---

## What Happens When Kill Switch Is Activated

```
Operator flips kill switch
    → PX4 immediately cuts all motor PWM outputs
    → All motors stop (drone drops / lands)
    → Vehicle state: DISARMED
    → Requires manual re-arm before next flight
    → All ROS nodes continue running (unaffected)
```

> **Warning:** At altitude, activating the kill switch causes an uncontrolled drop.
> Use `NAV_LAND` (safety_monitor) for a controlled descent whenever possible.
> Reserve the kill switch for situations where the drone must be stopped instantly
> regardless of position — e.g., it is moving toward a person or critical structure.

---

## When to Use Each Stop Method

| Situation | Recommended action |
|---|---|
| Obstacle detected while navigating | Wait — DWA planner and PX4 CP handle it automatically |
| VIO lost, drone hovering safely | Wait — safety_monitor sends `NAV_LAND` within 1 s |
| Drone drifting unexpectedly | Flip to **Manual** mode, take control, land manually |
| Drone moving toward person/wall fast | **RC kill switch** |
| Software crash, no RC response | **RC kill switch** |

---

## Related Files

| File | Purpose |
|---|---|
| `greenhouse_nav/greenhouse_nav/safety_monitor.py` | ROS node — monitors VIO, altitude, clearance → `NAV_LAND` |
| `greenhouse_nav/greenhouse_nav/obstacle_avoidance.py` | PX4 Collision Prevention bridge |
| `greenhouse_nav/greenhouse_nav/dwa_planner.py` | Trajectory planner with hard-stop logic |
| `greenhouse_nav/greenhouse_nav/set_px4_params.py` | PX4 parameter configurator (add `RC_MAP_KILL_SW` here) |
| `greenhouse_nav/config/mission.yaml` | Safety thresholds (`vio_timeout_sec`, `max_altitude_m`, etc.) |
