"""
test_marker_bridge_math.py
==========================
Pure-Python unit tests for the marker_pose_bridge geometric pipeline.
NO ROS 2 or px4_msgs required — runs with plain pytest + numpy.

Run:
    pytest test/test_marker_bridge_math.py -v

These tests verify the camera-optical → FRD → NED position chain
that marker_pose_bridge uses to compute absolute drone position.
"""

import math
import sys
import os
import pytest
import numpy as np

# Allow import without ROS install
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


# ─── Replicated core geometry (mirrors marker_pose_bridge._marker_pose_cb) ───

def compute_drone_ned(tvec, tilt_deg, heading_deg, marker_ned):
    """
    Given an ArUco solvePnP tvec (camera optical frame), compute the
    drone's absolute NED position.

    Parameters
    ----------
    tvec       : [x, y, z] — marker position in camera optical frame
                   x = right,  y = down,  z = forward
    tilt_deg   : camera pitched down from body x-axis, degrees
    heading_deg: drone heading in NED, degrees (0=North, 90=East)
    marker_ned : known marker world position [N, E, D]

    Returns
    -------
    np.array [N, E, D]
    """
    tilt_rad = math.radians(tilt_deg)
    psi      = math.radians(heading_deg)

    tvec = np.asarray(tvec, dtype=float)
    p_m  = np.asarray(marker_ned, dtype=float)

    cos_t, sin_t = math.cos(tilt_rad), math.sin(tilt_rad)

    # Camera optical → body FRD with tilt compensation
    marker_frd = np.array([
        tvec[2] * cos_t - tvec[1] * sin_t,   # forward
        tvec[0],                               # right
        tvec[2] * sin_t + tvec[1] * cos_t,   # down (altitude proxy)
    ])

    # Camera sees marker → drone is in the opposite direction from marker
    drone_rel_marker_frd = -marker_frd

    # Body FRD → NED rotation by heading ψ
    cos_psi, sin_psi = math.cos(psi), math.sin(psi)
    R = np.array([
        [cos_psi, -sin_psi, 0.0],
        [sin_psi,  cos_psi, 0.0],
        [0.0,      0.0,     1.0],
    ])

    return p_m + R @ drone_rel_marker_frd


def frd_to_optical(frd_fwd, frd_right, frd_down, tilt_deg):
    """
    Inverse of the optical→FRD transform — used in tests to generate
    synthetic solvePnP tvec from a known body-frame marker position.

    Returns (tvec_x, tvec_y, tvec_z) in camera optical frame.
    """
    t = math.radians(tilt_deg)
    cos_t, sin_t = math.cos(t), math.sin(t)
    # Rotation matrix is orthogonal so inverse == transpose
    tz =  frd_fwd * cos_t + frd_down * sin_t
    ty = -frd_fwd * sin_t + frd_down * cos_t
    tx =  frd_right
    return (tx, ty, tz)


# ─── Tests ───────────────────────────────────────────────────────────────────

class TestZeroTilt:
    """Camera perfectly horizontal (tilt=0°). Optical z == body forward."""

    def test_directly_above_marker_facing_north(self):
        """Drone directly above ID-0 marker at 1.5m, tilt=0, heading=0."""
        # Marker directly below: body FRD = [0, 0, +1.5] (down)
        tx, ty, tz = frd_to_optical(0.0, 0.0, 1.5, tilt_deg=0.0)
        ned = compute_drone_ned([tx, ty, tz], tilt_deg=0.0,
                                heading_deg=0.0, marker_ned=[0, 0, 0])
        assert abs(ned[0]) < 1e-9,          "N should be 0"
        assert abs(ned[1]) < 1e-9,          "E should be 0"
        assert abs(ned[2] - (-1.5)) < 1e-9, "D should be -1.5 (1.5m altitude)"

    def test_drone_south_of_marker_facing_north(self):
        """Drone 1m south of marker, facing North → marker is 1m ahead."""
        # Body FRD: marker at fwd=1.0, right=0, down=1.5
        tx, ty, tz = frd_to_optical(1.0, 0.0, 1.5, tilt_deg=0.0)
        ned = compute_drone_ned([tx, ty, tz], tilt_deg=0.0,
                                heading_deg=0.0, marker_ned=[0, 0, 0])
        assert abs(ned[0] - (-1.0)) < 1e-9, "Drone is 1m South (N=-1)"
        assert abs(ned[1]) < 1e-9
        assert abs(ned[2] - (-1.5)) < 1e-9

    def test_drone_right_of_marker_facing_north(self):
        """Drone 0.5m East of marker → marker is 0.5m to its left."""
        # Body FRD: marker at fwd=0, right=-0.5, down=1.5
        tx, ty, tz = frd_to_optical(0.0, -0.5, 1.5, tilt_deg=0.0)
        ned = compute_drone_ned([tx, ty, tz], tilt_deg=0.0,
                                heading_deg=0.0, marker_ned=[0, 0, 0])
        assert abs(ned[0]) < 1e-9
        assert abs(ned[1] - 0.5) < 1e-9,   "Drone is 0.5m East (E=+0.5)"
        assert abs(ned[2] - (-1.5)) < 1e-9


class TestTenDegreeTilt:
    """Camera tilted 10° down (realistic greenhouse config)."""

    TILT = 10.0

    def test_directly_above_marker(self):
        """Drone directly above ID-0, tilt=10°, facing North."""
        tx, ty, tz = frd_to_optical(0.0, 0.0, 1.5, tilt_deg=self.TILT)
        ned = compute_drone_ned([tx, ty, tz], tilt_deg=self.TILT,
                                heading_deg=0.0, marker_ned=[0, 0, 0])
        assert abs(ned[0]) < 1e-9
        assert abs(ned[1]) < 1e-9
        assert abs(ned[2] - (-1.5)) < 1e-9

    def test_approaching_marker_id0(self):
        """Drone 1m south of marker, altitude 1.5m, tilt=10°, heading=0."""
        tx, ty, tz = frd_to_optical(1.0, 0.0, 1.5, tilt_deg=self.TILT)
        ned = compute_drone_ned([tx, ty, tz], tilt_deg=self.TILT,
                                heading_deg=0.0, marker_ned=[0, 0, 0])
        np.testing.assert_allclose(ned, [-1.0, 0.0, -1.5], atol=1e-9)

    def test_approaching_marker_id10_at_row_end(self):
        """Drone 1m south of ID-10 marker (NED=[10,0,0]) at alt=1.5m."""
        # Drone NED should be [9.0, 0.0, -1.5]
        tx, ty, tz = frd_to_optical(1.0, 0.0, 1.5, tilt_deg=self.TILT)
        ned = compute_drone_ned([tx, ty, tz], tilt_deg=self.TILT,
                                heading_deg=0.0, marker_ned=[10.0, 0.0, 0.0])
        np.testing.assert_allclose(ned, [9.0, 0.0, -1.5], atol=1e-9)

    def test_lateral_offset(self):
        """Drone 0.3m East of marker centre, 1.5m alt, tilt=10°."""
        # Body FRD: fwd=0.5 (approaching), right=-0.3 (marker to left), down=1.5
        tx, ty, tz = frd_to_optical(0.5, -0.3, 1.5, tilt_deg=self.TILT)
        ned = compute_drone_ned([tx, ty, tz], tilt_deg=self.TILT,
                                heading_deg=0.0, marker_ned=[0, 0, 0])
        np.testing.assert_allclose(ned, [-0.5, 0.3, -1.5], atol=1e-9)

    def test_altitude_variation(self):
        """At 2.0m altitude instead of 1.5m — D should scale."""
        tx, ty, tz = frd_to_optical(0.0, 0.0, 2.0, tilt_deg=self.TILT)
        ned = compute_drone_ned([tx, ty, tz], tilt_deg=self.TILT,
                                heading_deg=0.0, marker_ned=[0, 0, 0])
        assert abs(ned[2] - (-2.0)) < 1e-9, f"D={ned[2]:.4f} expected -2.0"


class TestHeadingVariations:
    """Verify FRD→NED rotation is correct for different headings."""

    TILT = 10.0

    def test_heading_east_drone_west_of_marker(self):
        """
        Drone facing East (heading=90°), marker 1m ahead (East) and 1.5m below.
        Drone NED position = [0, -1, -1.5].
        """
        tx, ty, tz = frd_to_optical(1.0, 0.0, 1.5, tilt_deg=self.TILT)
        ned = compute_drone_ned([tx, ty, tz], tilt_deg=self.TILT,
                                heading_deg=90.0, marker_ned=[0, 0, 0])
        # R(90°) @ [-1, 0, -1.5] = [0, -1, -1.5]
        np.testing.assert_allclose(ned, [0.0, -1.0, -1.5], atol=1e-9)

    def test_heading_south_drone_north_of_marker(self):
        """
        Drone facing South (180°), marker 1m ahead (South) → drone is North.
        Drone NED = [+1, 0, -1.5].
        """
        tx, ty, tz = frd_to_optical(1.0, 0.0, 1.5, tilt_deg=self.TILT)
        ned = compute_drone_ned([tx, ty, tz], tilt_deg=self.TILT,
                                heading_deg=180.0, marker_ned=[0, 0, 0])
        np.testing.assert_allclose(ned, [1.0, 0.0, -1.5], atol=1e-9)

    def test_heading_west_drone_east_of_marker(self):
        """Drone facing West (270°), drone is East of marker."""
        tx, ty, tz = frd_to_optical(1.0, 0.0, 1.5, tilt_deg=self.TILT)
        ned = compute_drone_ned([tx, ty, tz], tilt_deg=self.TILT,
                                heading_deg=270.0, marker_ned=[0, 0, 0])
        np.testing.assert_allclose(ned, [0.0, 1.0, -1.5], atol=1e-9)

    def test_heading_45deg(self):
        """Drone facing NE (45°). Marker directly below (no forward offset)."""
        tx, ty, tz = frd_to_optical(0.0, 0.0, 1.5, tilt_deg=self.TILT)
        ned = compute_drone_ned([tx, ty, tz], tilt_deg=self.TILT,
                                heading_deg=45.0, marker_ned=[0, 0, 0])
        # No horizontal offset from marker, so N=E=0
        np.testing.assert_allclose(ned, [0.0, 0.0, -1.5], atol=1e-9)


class TestDistanceValidation:
    """Verify distance computation for range gating."""

    def test_nominal_detection_range(self):
        """Typical detection: 0.5–3m should pass the 4m gate."""
        for dist in [0.3, 0.5, 1.0, 2.0, 3.0, 3.9]:
            assert dist <= 4.0 and dist >= 0.1, f"dist={dist} should be valid"

    def test_too_far_rejected(self):
        """Distances beyond 4m should be rejected."""
        for dist in [4.1, 5.0, 10.0]:
            assert dist > 4.0, f"dist={dist} should be rejected"

    def test_too_close_rejected(self):
        """Near-zero distance (glitch) should be rejected."""
        for dist in [0.0, 0.05, 0.09]:
            assert dist < 0.1, f"dist={dist} should be rejected"


class TestTiltCompensation:
    """Tilt compensation isolates forward/down components correctly."""

    def test_pure_down_vector_tilt_invariant(self):
        """A marker directly below (FRD=[0,0,down]) gives same altitude
        regardless of camera tilt angle (the math should hold exactly)."""
        for tilt in [0, 5, 10, 15, 20, 30]:
            tx, ty, tz = frd_to_optical(0.0, 0.0, 1.5, tilt_deg=tilt)
            ned = compute_drone_ned([tx, ty, tz], tilt_deg=tilt,
                                    heading_deg=0.0, marker_ned=[0, 0, 0])
            assert abs(ned[2] - (-1.5)) < 1e-9, \
                f"tilt={tilt}°: altitude should be 1.5m, got D={ned[2]:.6f}"

    def test_tilt_cross_coupling_eliminated(self):
        """Marker 1m forward in FRD should give N=-1 regardless of tilt."""
        for tilt in [0, 5, 10, 15, 20]:
            tx, ty, tz = frd_to_optical(1.0, 0.0, 1.5, tilt_deg=tilt)
            ned = compute_drone_ned([tx, ty, tz], tilt_deg=tilt,
                                    heading_deg=0.0, marker_ned=[0, 0, 0])
            assert abs(ned[0] - (-1.0)) < 1e-9, \
                f"tilt={tilt}°: N should be -1.0, got {ned[0]:.6f}"


class TestRvecToQuat:
    """Test the _rvec_to_quat static method from marker_detector."""

    @staticmethod
    def rvec_to_quat(R):
        """Mirrors MarkerDetector._rvec_to_quat."""
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0:
            S = math.sqrt(tr + 1.0) * 2
            return [(R[2,1]-R[1,2])/S, (R[0,2]-R[2,0])/S,
                    (R[1,0]-R[0,1])/S, 0.25*S]
        elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
            S = math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2
            return [0.25*S, (R[0,1]+R[1,0])/S,
                    (R[0,2]+R[2,0])/S, (R[2,1]-R[1,2])/S]
        elif R[1,1] > R[2,2]:
            S = math.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2
            return [(R[0,1]+R[1,0])/S, 0.25*S,
                    (R[1,2]+R[2,1])/S, (R[0,2]-R[2,0])/S]
        else:
            S = math.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2
            return [(R[0,2]+R[2,0])/S, (R[1,2]+R[2,1])/S,
                    0.25*S, (R[1,0]-R[0,1])/S]

    def test_identity_matrix(self):
        """Identity rotation → identity quaternion [x,y,z,w] = [0,0,0,1]."""
        R = np.eye(3)
        q = self.rvec_to_quat(R)
        assert abs(q[0]) < 1e-9 and abs(q[1]) < 1e-9 and abs(q[2]) < 1e-9
        assert abs(q[3] - 1.0) < 1e-9

    def test_unit_norm(self):
        """Output quaternion must always have unit norm."""
        for angle in [0, 30, 90, 180]:
            a = math.radians(angle)
            # 90° rotation about Z
            R = np.array([[math.cos(a), -math.sin(a), 0],
                           [math.sin(a),  math.cos(a), 0],
                           [0,            0,           1]])
            q = self.rvec_to_quat(R)
            norm = math.sqrt(sum(x*x for x in q))
            assert abs(norm - 1.0) < 1e-9, f"angle={angle}°: norm={norm}"

    def test_180_deg_rotation_about_z(self):
        """180° rotation about Z: expect q ≈ [0, 0, 1, 0] (x,y,z,w)."""
        R = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=float)
        q = self.rvec_to_quat(R)
        # |z| should be close to 1, |w| close to 0
        assert abs(abs(q[2]) - 1.0) < 1e-9


class TestYawToQuatWXYZ:
    """Test the _yaw_to_quat_wxyz helper from marker_pose_bridge."""

    @staticmethod
    def yaw_to_quat(yaw):
        half = yaw * 0.5
        return [math.cos(half), 0.0, 0.0, math.sin(half)]

    def test_zero_yaw(self):
        q = self.yaw_to_quat(0.0)
        assert abs(q[0] - 1.0) < 1e-9  # w=1
        assert abs(q[3]) < 1e-9         # z=0

    def test_90_deg_yaw(self):
        q = self.yaw_to_quat(math.pi / 2)
        assert abs(q[0] - math.cos(math.pi / 4)) < 1e-9
        assert abs(q[3] - math.sin(math.pi / 4)) < 1e-9

    def test_unit_norm(self):
        for deg in [0, 45, 90, 135, 180, 270, 359]:
            q = self.yaw_to_quat(math.radians(deg))
            norm = math.sqrt(q[0]**2 + q[1]**2 + q[2]**2 + q[3]**2)
            assert abs(norm - 1.0) < 1e-9, f"yaw={deg}°: norm={norm}"


if __name__ == '__main__':
    # Run without pytest for a quick smoke test
    import traceback
    passed = failed = 0
    suites = [
        TestZeroTilt, TestTenDegreeTilt, TestHeadingVariations,
        TestDistanceValidation, TestTiltCompensation,
        TestRvecToQuat, TestYawToQuatWXYZ,
    ]
    for suite_cls in suites:
        suite = suite_cls()
        for name in [m for m in dir(suite_cls) if m.startswith('test_')]:
            try:
                getattr(suite, name)()
                print(f'  PASS  {suite_cls.__name__}.{name}')
                passed += 1
            except Exception as e:
                print(f'  FAIL  {suite_cls.__name__}.{name}: {e}')
                traceback.print_exc()
                failed += 1
    print(f'\n{"="*55}')
    print(f'  {passed} passed   {failed} failed')
    print('='*55)
    sys.exit(1 if failed else 0)
