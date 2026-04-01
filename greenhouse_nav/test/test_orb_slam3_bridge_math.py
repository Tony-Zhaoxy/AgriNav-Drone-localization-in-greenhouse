"""
test_orb_slam3_bridge_math.py
=============================
Pure-Python unit tests for the orb_slam3_bridge geometric pipeline.
NO ROS 2 or px4_msgs required — runs with plain Python 3 + numpy.

Run:
    python3 test/test_orb_slam3_bridge_math.py

Or with pytest:
    pytest test/test_orb_slam3_bridge_math.py -v

These tests verify:
  - ENU → NED position conversion (_enu_to_ned_pos)
  - ENU rotation → NED rotation (_enu_rot_to_ned_rot)
  - Shepperd method rotation matrix → quaternion [w,x,y,z] (_rotmat_to_quat_wxyz)
  - Origin-lock relative position logic
  - Jump detection threshold logic
  - Finite-difference velocity estimation
  - The optical-frame rotation matrix (_R_OPT_TO_ENU) and the discrepancy
    between what the code comment describes and what the matrix actually is.
"""

import math
import sys
import os
import traceback

import numpy as np

# Allow import without a full ROS install
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


# ─── Replicated core functions (mirrors orb_slam3_bridge.OrbSlam3Bridge) ──────

def _enu_to_ned_pos(p_enu):
    """ENU position → NED position: [N,E,D] = [y, x, -z]"""
    p = np.asarray(p_enu, dtype=float)
    return np.array([p[1], p[0], -p[2]], dtype=float)


def _ned_to_enu_pos(p_ned):
    """NED position → ENU position (inverse of _enu_to_ned_pos): [E,N,U] = [y, x, -z]"""
    p = np.asarray(p_ned, dtype=float)
    return np.array([p[1], p[0], -p[2]], dtype=float)


# The frame-swap matrix T used in _enu_rot_to_ned_rot.
# Note: T is symmetric (T == T.T) and T @ T == I (its own inverse).
_T = np.array([
    [0.0, 1.0,  0.0],
    [1.0, 0.0,  0.0],
    [0.0, 0.0, -1.0],
], dtype=float)


def _enu_rot_to_ned_rot(R_enu):
    """ENU rotation matrix → NED rotation matrix: R_ned = T @ R_enu"""
    return _T @ np.asarray(R_enu, dtype=float)


def _ned_rot_to_enu_rot(R_ned):
    """NED rotation matrix → ENU rotation matrix (inverse): R_enu = T^{-1} @ R_ned = T @ R_ned
    (T is symmetric & orthogonal: T^{-1} = T^T = T, and T @ T = I)
    """
    return _T @ np.asarray(R_ned, dtype=float)


def _rotmat_to_quat_wxyz(R):
    """Shepperd method: rotation matrix → quaternion [w, x, y, z].
    Mirrors OrbSlam3Bridge._rotmat_to_quat_wxyz exactly.
    """
    R = np.asarray(R, dtype=float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = np.array([w, x, y, z], dtype=float)
    n = np.linalg.norm(q)
    if not np.isfinite(n) or n < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    return (q / n).tolist()


def _quat_wxyz_to_rotmat(q_wxyz):
    """Reconstruct rotation matrix from [w, x, y, z] quaternion (for round-trip tests)."""
    w, x, y, z = q_wxyz
    xx, yy, zz = x * x, y * y, z * z
    return np.array([
        [1 - 2 * (yy + zz),   2 * (x * y - w * z),   2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (xx + zz),      2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x),    1 - 2 * (xx + yy)],
    ], dtype=float)


# The actual matrix in orb_slam3_bridge.py for _R_OPT_TO_ENU:
_R_OPT_TO_ENU_CODE = np.array([
    [0.0, -1.0,  0.0],
    [0.0,  0.0, -1.0],
    [1.0,  0.0,  0.0],
], dtype=float)

# The matrix the comment SAYS it should be:
#   "x_enu = z_opt, y_enu = -x_opt, z_enu = -y_opt"
# Written as a matrix: row i of R applied to [x_opt, y_opt, z_opt] gives component i of ENU.
#   x_enu = 0*x + 0*y + 1*z
#   y_enu = -1*x + 0*y + 0*z
#   z_enu = 0*x + -1*y + 0*z
_R_OPT_TO_ENU_COMMENT = np.array([
    [0.0,  0.0,  1.0],
    [-1.0, 0.0,  0.0],
    [0.0, -1.0,  0.0],
], dtype=float)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def rotz(angle_rad):
    """Pure rotation about Z axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def rotx(angle_rad):
    """Pure rotation about X axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def roty(angle_rad):
    """Pure rotation about Y axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def assert_allclose(a, b, atol=1e-9, msg=''):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if not np.allclose(a, b, atol=atol):
        raise AssertionError(
            f'{msg}\n  got:      {a}\n  expected: {b}\n  max diff: {np.max(np.abs(a - b)):.2e}'
        )


def is_rotation_matrix(R, atol=1e-9):
    """Return True if R is a valid SO(3) rotation matrix."""
    R = np.asarray(R, dtype=float)
    err_ortho = np.max(np.abs(R.T @ R - np.eye(3)))
    det = np.linalg.det(R)
    return err_ortho < atol and abs(det - 1.0) < atol


# ─── Test classes ─────────────────────────────────────────────────────────────


class TestEnuToNedPosition:
    """Tests for _enu_to_ned_pos: ENU [E,N,U] → NED [N,E,D]."""

    def test_east_unit_vector(self):
        """ENU [1,0,0] (East) → NED [0,1,0] (East)."""
        ned = _enu_to_ned_pos([1.0, 0.0, 0.0])
        assert_allclose(ned, [0.0, 1.0, 0.0], msg='East unit vector')

    def test_north_unit_vector(self):
        """ENU [0,1,0] (North) → NED [1,0,0] (North)."""
        ned = _enu_to_ned_pos([0.0, 1.0, 0.0])
        assert_allclose(ned, [1.0, 0.0, 0.0], msg='North unit vector')

    def test_up_unit_vector(self):
        """ENU [0,0,1] (Up) → NED [0,0,-1] (D=-1, i.e. upward)."""
        ned = _enu_to_ned_pos([0.0, 0.0, 1.0])
        assert_allclose(ned, [0.0, 0.0, -1.0], msg='Up unit vector')

    def test_arbitrary_vector(self):
        """ENU [-1,2,-3] → NED [2,-1,3]."""
        ned = _enu_to_ned_pos([-1.0, 2.0, -3.0])
        assert_allclose(ned, [2.0, -1.0, 3.0], msg='Arbitrary vector')

    def test_round_trip(self):
        """NED_to_ENU(ENU_to_NED(p)) == p for several test vectors."""
        test_vectors = [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
            [-5.0, 0.3, 1.7],
            [0.1, -0.2, 10.0],
        ]
        for p_enu in test_vectors:
            ned = _enu_to_ned_pos(p_enu)
            recovered = _ned_to_enu_pos(ned)
            assert_allclose(recovered, p_enu, atol=1e-9,
                             msg=f'Round-trip failed for ENU={p_enu}')

    def test_zero_vector(self):
        """Origin stays at origin."""
        ned = _enu_to_ned_pos([0.0, 0.0, 0.0])
        assert_allclose(ned, [0.0, 0.0, 0.0], msg='Zero vector')

    def test_distance_preserved(self):
        """Euclidean norm is preserved under ENU→NED."""
        p_enu = np.array([3.0, 4.0, 5.0])
        ned = _enu_to_ned_pos(p_enu)
        assert abs(np.linalg.norm(ned) - np.linalg.norm(p_enu)) < 1e-9, \
            'Norm not preserved'


class TestEnuRotToNedRot:
    """Tests for _enu_rot_to_ned_rot: R_ned = T @ R_enu."""

    def test_body_facing_north_frd(self):
        """Body facing North (FRD convention).

        In ENU, a body facing North with FRD axes:
          - forward (FRD x) = North = ENU +Y → ENU col-0 = [0,1,0]
          - right   (FRD y) = East  = ENU +X → ENU col-1 = [1,0,0]
          - down    (FRD z) = Down  = ENU -Z → ENU col-2 = [0,0,-1]

        So R_enu (columns = body axes expressed in ENU) = [[0,1,0],[1,0,0],[0,0,-1]].
        In NED, a body facing North with no roll/pitch is the identity rotation.
        """
        R_enu = np.array([
            [0.0, 1.0,  0.0],
            [1.0, 0.0,  0.0],
            [0.0, 0.0, -1.0],
        ], dtype=float)
        R_ned = _enu_rot_to_ned_rot(R_enu)
        assert_allclose(R_ned, np.eye(3), atol=1e-9,
                         msg='Body facing North → R_ned should be identity')

    def test_body_facing_east_frd(self):
        """Body facing East (FRD convention, 90° yaw).

        In ENU, a body facing East with FRD axes:
          - forward (FRD x) = East  = ENU +X → ENU col-0 = [1,0,0]
          - right   (FRD y) = South = ENU -Y → ENU col-1 = [0,-1,0]
          - down    (FRD z) = Down  = ENU -Z → ENU col-2 = [0,0,-1]

        So R_enu = [[1,0,0],[0,-1,0],[0,0,-1]].
        Expected R_ned for 90° yaw (body facing East in NED):
          R_ned = [[0,-1,0],[1,0,0],[0,0,1]]
        """
        R_enu = np.array([
            [1.0,  0.0,  0.0],
            [0.0, -1.0,  0.0],
            [0.0,  0.0, -1.0],
        ], dtype=float)
        R_ned = _enu_rot_to_ned_rot(R_enu)
        expected = np.array([
            [0.0, -1.0, 0.0],
            [1.0,  0.0, 0.0],
            [0.0,  0.0, 1.0],
        ], dtype=float)
        assert_allclose(R_ned, expected, atol=1e-9,
                         msg='Body facing East → R_ned should be 90° yaw')

    def test_output_is_valid_rotation_matrix(self):
        """Output of _enu_rot_to_ned_rot is always a valid rotation matrix."""
        test_rotations = [
            np.eye(3),
            rotz(math.pi / 4),
            rotx(math.pi / 6),
            roty(math.pi / 3),
            rotz(math.pi / 2) @ rotx(0.1),
        ]
        for i, R_enu in enumerate(test_rotations):
            R_ned = _enu_rot_to_ned_rot(R_enu)
            assert is_rotation_matrix(R_ned, atol=1e-9), \
                f'Test rotation {i}: output is not a valid SO(3) matrix'

    def test_round_trip(self):
        """_ned_rot_to_enu_rot(_enu_rot_to_ned_rot(R)) == R.

        This holds because T is symmetric and orthogonal: T @ T = I,
        so T^{-1} = T^T = T, meaning applying T twice is the identity.
        """
        test_rotations = [
            np.eye(3),
            rotz(math.radians(30)),
            rotz(math.radians(90)),
            rotx(math.radians(45)),
            roty(math.radians(120)),
        ]
        for i, R_enu in enumerate(test_rotations):
            R_ned = _enu_rot_to_ned_rot(R_enu)
            R_recovered = _ned_rot_to_enu_rot(R_ned)
            assert_allclose(R_recovered, R_enu, atol=1e-9,
                             msg=f'Round-trip failed for rotation {i}')

    def test_T_matrix_self_inverse(self):
        """Verify T @ T = I (T is its own inverse)."""
        assert_allclose(_T @ _T, np.eye(3), atol=1e-9,
                         msg='T @ T should equal Identity')


class TestRotmatToQuatWXYZ:
    """Tests for _rotmat_to_quat_wxyz (Shepperd method)."""

    def test_identity(self):
        """Identity rotation matrix → quaternion [1, 0, 0, 0]."""
        q = _rotmat_to_quat_wxyz(np.eye(3))
        assert_allclose(q, [1.0, 0.0, 0.0, 0.0], atol=1e-9,
                         msg='Identity rotation')

    def test_90_deg_yaw_body_facing_east_ned(self):
        """90° yaw about Z in NED (body facing East): w=cos(45°), z=sin(45°)."""
        # R for 90° yaw in NED (about +Z axis which points Down):
        # z is down in NED, so 90° positive yaw = clockwise from above = CW East
        R = rotz(math.pi / 2)
        q = _rotmat_to_quat_wxyz(R)
        expected_w = math.cos(math.pi / 4)
        expected_z = math.sin(math.pi / 4)
        assert abs(q[0] - expected_w) < 1e-9, f'w: got {q[0]:.6f}, expected {expected_w:.6f}'
        assert abs(q[1]) < 1e-9, f'x should be 0, got {q[1]:.6f}'
        assert abs(q[2]) < 1e-9, f'y should be 0, got {q[2]:.6f}'
        assert abs(q[3] - expected_z) < 1e-9, f'z: got {q[3]:.6f}, expected {expected_z:.6f}'

    def test_180_deg_yaw(self):
        """180° yaw about Z: w ≈ 0, |z| ≈ 1."""
        R = rotz(math.pi)
        q = _rotmat_to_quat_wxyz(R)
        assert abs(q[0]) < 1e-9, f'w should be ~0, got {q[0]:.6f}'
        assert abs(abs(q[3]) - 1.0) < 1e-9, f'|z| should be ~1, got {q[3]:.6f}'

    def test_unit_norm_various_rotations(self):
        """Output quaternion must always have unit norm."""
        rotations = [
            np.eye(3),
            rotz(math.radians(30)),
            rotz(math.radians(90)),
            rotz(math.radians(180)),
            rotx(math.radians(45)),
            roty(math.radians(60)),
            rotx(math.radians(10)) @ rotz(math.radians(75)),
            rotz(math.radians(135)) @ roty(math.radians(20)),
        ]
        for i, R in enumerate(rotations):
            q = _rotmat_to_quat_wxyz(R)
            norm = math.sqrt(sum(v * v for v in q))
            assert abs(norm - 1.0) < 1e-9, \
                f'Rotation {i}: quaternion norm={norm:.10f} (expected 1.0)'

    def test_round_trip_quat_rotmat_quat(self):
        """Round-trip: rotmat → quat → rotmat → quat should match original quat."""
        rotations = [
            np.eye(3),
            rotz(math.radians(45)),
            rotx(math.radians(30)),
            roty(math.radians(120)),
            rotz(math.radians(90)) @ rotx(math.radians(15)),
        ]
        for i, R in enumerate(rotations):
            q1 = _rotmat_to_quat_wxyz(R)
            R2 = _quat_wxyz_to_rotmat(q1)
            q2 = _rotmat_to_quat_wxyz(R2)
            # Quaternions q and -q represent the same rotation; compare both
            q1_arr = np.array(q1)
            q2_arr = np.array(q2)
            same = np.allclose(q1_arr, q2_arr, atol=1e-9) or \
                   np.allclose(q1_arr, -q2_arr, atol=1e-9)
            assert same, \
                f'Round-trip {i}: q1={q1}, q2={q2}'

    def test_90_deg_roll(self):
        """90° roll about X: w=cos(45°), x=sin(45°)."""
        R = rotx(math.pi / 2)
        q = _rotmat_to_quat_wxyz(R)
        expected_w = math.cos(math.pi / 4)
        expected_x = math.sin(math.pi / 4)
        assert abs(q[0] - expected_w) < 1e-9, f'w: {q[0]:.6f} vs {expected_w:.6f}'
        assert abs(q[1] - expected_x) < 1e-9, f'x: {q[1]:.6f} vs {expected_x:.6f}'
        assert abs(q[2]) < 1e-9, f'y should be 0'
        assert abs(q[3]) < 1e-9, f'z should be 0'


class TestOriginLock:
    """Tests for origin-lock relative position logic."""

    def _compute_rel_ned(self, origin_enu, pos_enu):
        """Mirror the bridge's origin-lock and ENU→NED logic."""
        origin = np.asarray(origin_enu, dtype=float)
        pos = np.asarray(pos_enu, dtype=float)
        rel_enu = pos - origin
        return _enu_to_ned_pos(rel_enu)

    def test_first_pose_gives_zero_ned(self):
        """First pose locks origin; relative NED position is [0,0,0]."""
        origin = [1.0, 2.0, 3.0]
        ned = self._compute_rel_ned(origin, origin)
        assert_allclose(ned, [0.0, 0.0, 0.0], msg='First pose at origin')

    def test_move_east_in_enu(self):
        """Second pose 1m East of origin: ENU [1,0,0] relative → NED [0,1,0]."""
        origin = [1.0, 2.0, 3.0]
        pos = [2.0, 2.0, 3.0]     # +1 East
        ned = self._compute_rel_ned(origin, pos)
        assert_allclose(ned, [0.0, 1.0, 0.0], msg='1m East → NED [0,1,0]')

    def test_move_north_in_enu(self):
        """Second pose 1m North of origin: ENU [0,1,0] relative → NED [1,0,0]."""
        origin = [1.0, 2.0, 3.0]
        pos = [1.0, 3.0, 3.0]     # +1 North
        ned = self._compute_rel_ned(origin, pos)
        assert_allclose(ned, [1.0, 0.0, 0.0], msg='1m North → NED [1,0,0]')

    def test_move_up_in_enu(self):
        """Second pose 1m Up of origin: ENU [0,0,1] relative → NED [0,0,-1]."""
        origin = [1.0, 2.0, 3.0]
        pos = [1.0, 2.0, 4.0]     # +1 Up
        ned = self._compute_rel_ned(origin, pos)
        assert_allclose(ned, [0.0, 0.0, -1.0], msg='1m Up → NED [0,0,-1]')

    def test_arbitrary_non_zero_origin(self):
        """Origin at non-zero ENU; verify relative displacement in NED."""
        origin = [10.0, -5.0, 2.0]
        pos = [11.0, -5.0, 2.0]   # +1 East
        ned = self._compute_rel_ned(origin, pos)
        assert_allclose(ned, [0.0, 1.0, 0.0], atol=1e-9,
                         msg='Non-zero origin: 1m East')

    def test_combined_displacement(self):
        """2m East + 3m North + 1m Up from any origin."""
        origin = [0.0, 0.0, 0.0]
        pos = [2.0, 3.0, 1.0]
        ned = self._compute_rel_ned(origin, pos)
        assert_allclose(ned, [3.0, 2.0, -1.0], msg='Combined displacement')


class TestJumpDetection:
    """Tests for jump-detection threshold logic (> max_jump_m triggers reset)."""

    MAX_JUMP_M = 0.5    # default in orb_slam3_bridge

    def _is_jump(self, ned_prev, ned_next, threshold=None):
        """Return True iff the displacement is strictly greater than the threshold."""
        if threshold is None:
            threshold = self.MAX_JUMP_M
        delta = np.linalg.norm(np.asarray(ned_next) - np.asarray(ned_prev))
        return delta > threshold

    def test_small_jump_not_triggered(self):
        """0.4m displacement (< 0.5m threshold) → NOT a jump."""
        assert not self._is_jump([0.0, 0.0, 0.0], [0.4, 0.0, 0.0]), \
            '0.4m should not trigger jump'

    def test_large_jump_triggered(self):
        """0.6m displacement (> 0.5m threshold) → IS a jump."""
        assert self._is_jump([0.0, 0.0, 0.0], [0.6, 0.0, 0.0]), \
            '0.6m should trigger jump'

    def test_exact_threshold_not_triggered(self):
        """Exactly 0.5m displacement → NOT a jump (strictly greater, not >=)."""
        assert not self._is_jump([0.0, 0.0, 0.0], [0.5, 0.0, 0.0]), \
            'Exactly 0.5m should NOT trigger jump (strictly >)'

    def test_diagonal_jump(self):
        """Diagonal 3-4-5 triangle: 0.3m N + 0.4m E = 0.5m exactly → NOT jump."""
        assert not self._is_jump([0.0, 0.0, 0.0], [0.3, 0.4, 0.0]), \
            'Diagonal 0.5m should NOT trigger jump (norm=0.5, strictly > 0.5 is False)'

    def test_diagonal_jump_above_threshold(self):
        """Diagonal slightly above 0.5m → IS a jump."""
        assert self._is_jump([0.0, 0.0, 0.0], [0.3, 0.4001, 0.0]), \
            'Diagonal >0.5m should trigger jump'

    def test_3d_jump(self):
        """3D jump of 1.0m in NED → IS a jump."""
        assert self._is_jump([1.0, 2.0, -1.0], [1.0, 2.0, -2.0]), \
            '1.0m jump should trigger'

    def test_zero_displacement_not_jump(self):
        """Zero displacement → NOT a jump."""
        assert not self._is_jump([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), \
            'Zero displacement should never trigger'


class TestVelocityFiniteDiff:
    """Tests for finite-difference velocity estimation logic.

    The bridge keeps a deque(maxlen=5) of (timestamp_us, ned_pos).
    Velocity = (p[-1] - p[0]) / dt where dt = (t[-1] - t[0]) in seconds.
    Velocity is [nan, nan, nan] if dt < 0.05s.
    """

    def _compute_vel(self, history):
        """Replicate bridge velocity logic.

        history: list of (timestamp_us, np.array([N,E,D]))
        Returns velocity [vN, vE, vD] or [nan, nan, nan].
        """
        if len(history) < 2:
            return [float('nan')] * 3
        t0, p0 = history[0]
        t1, p1 = history[-1]
        dt_sec = (t1 - t0) * 1e-6   # µs → s
        if dt_sec >= 0.05:
            vel = (np.asarray(p1) - np.asarray(p0)) / dt_sec
            return vel.tolist()
        else:
            return [float('nan')] * 3

    def test_two_point_north_velocity(self):
        """2-point window, 0.1s apart, 1m North displacement → vel_N = 10 m/s."""
        history = [
            (0,        np.array([0.0, 0.0, 0.0])),
            (100_000,  np.array([1.0, 0.0, 0.0])),   # 100 ms = 0.1s
        ]
        vel = self._compute_vel(history)
        assert abs(vel[0] - 10.0) < 1e-9, f'vel_N: {vel[0]:.4f} expected 10.0'
        assert abs(vel[1]) < 1e-9, f'vel_E: {vel[1]:.4f} expected 0.0'
        assert abs(vel[2]) < 1e-9, f'vel_D: {vel[2]:.4f} expected 0.0'

    def test_window_too_small_returns_nan(self):
        """Window < 0.05s → returns [nan, nan, nan]."""
        history = [
            (0,       np.array([0.0, 0.0, 0.0])),
            (40_000,  np.array([1.0, 0.0, 0.0])),   # 40 ms < 50 ms
        ]
        vel = self._compute_vel(history)
        assert all(math.isnan(v) for v in vel), \
            f'Expected all NaN for dt<0.05s, got {vel}'

    def test_exact_50ms_threshold_computes_velocity(self):
        """Window just above 0.05s → velocity IS computed.

        NOTE: 50_000 µs * 1e-6 = 0.049999... (< 0.05) due to IEEE-754 float
        representation, so the bridge's `dt_sec >= 0.05` check evaluates False
        for exactly 50_000 µs.  We use 50_001 µs to unambiguously cross the
        threshold.  This is a known floating-point boundary quirk in the bridge.
        """
        history = [
            (0,        np.array([0.0, 0.0, 0.0])),
            (50_001,   np.array([0.5, 0.0, 0.0])),   # 50.001 ms — just above 50 ms
        ]
        vel = self._compute_vel(history)
        assert not any(math.isnan(v) for v in vel), \
            'Expected computed velocity for dt just above 0.05s'
        # velocity ≈ 0.5m / 0.050001s ≈ 9.9998 m/s
        assert abs(vel[0] - (0.5 / (50_001 * 1e-6))) < 1e-6, \
            f'vel_N: {vel[0]:.6f}'

    def test_five_point_window_uniform_motion(self):
        """5-point window, uniform motion at 2 m/s North over 0.2s total."""
        # 5 points at 50 ms intervals, 0.1m step per interval → 2 m/s
        history = []
        for i in range(5):
            t_us = i * 50_000             # 0, 50k, 100k, 150k, 200k µs
            pos = np.array([i * 0.1, 0.0, 0.0])
            history.append((t_us, pos))
        vel = self._compute_vel(history)
        # total displacement: 4 * 0.1 = 0.4m over 0.2s → 2.0 m/s
        assert abs(vel[0] - 2.0) < 1e-9, f'vel_N: {vel[0]:.6f} expected 2.0'
        assert abs(vel[1]) < 1e-9
        assert abs(vel[2]) < 1e-9

    def test_single_point_returns_nan(self):
        """Single-point history → [nan, nan, nan]."""
        history = [(0, np.array([1.0, 2.0, 3.0]))]
        vel = self._compute_vel(history)
        assert all(math.isnan(v) for v in vel), f'Expected all NaN, got {vel}'

    def test_3d_velocity(self):
        """3D motion: 0.1m N + 0.2m E + (-0.3m) D over 0.1s."""
        history = [
            (0,        np.array([0.0, 0.0, 0.0])),
            (100_000,  np.array([0.1, 0.2, -0.3])),
        ]
        vel = self._compute_vel(history)
        assert_allclose(vel, [1.0, 2.0, -3.0], atol=1e-9,
                         msg='3D velocity')


class TestOpticalToEnuMatrix:
    """Document and test the _R_OPT_TO_ENU matrix in orb_slam3_bridge.

    WARNING — DISCREPANCY DETECTED:
    ================================
    The code comment in orb_slam3_bridge.py states:
        "x_enu = z_opt, y_enu = -x_opt, z_enu = -y_opt"

    This would give the matrix (row i = output axis, column j = input axis):
        _R_OPT_TO_ENU_COMMENT = [[0,0,1], [-1,0,0], [0,-1,0]]

    However, the ACTUAL matrix in the code is:
        _R_OPT_TO_ENU_CODE = [[0,-1,0], [0,0,-1], [1,0,0]]

    The actual code matrix is the TRANSPOSE of the comment matrix.
    These two matrices perform DIFFERENT rotations — they are not equivalent.

    The actual code matrix maps optical basis vectors as follows:
        x_opt = right        → mapped to: [ 0,  0, 1] (ENU +Z = Up)
        y_opt = down         → mapped to: [-1,  0, 0] (ENU -X = West)
        z_opt = forward      → mapped to: [ 0, -1, 0] (ENU -Y = South)

    Whereas the comment description would map:
        x_opt = right        → ENU -Y (South) direction
        y_opt = down         → ENU -Z (Down)
        z_opt = forward      → ENU +X (East)

    FLIGHT SAFETY WARNING: Verify _R_OPT_TO_ENU against your specific
    ORB-SLAM3 ROS2 wrapper before flight. The correct matrix depends on
    the output convention of your particular wrapper
    (suchetanrs/ORB-SLAM3-ROS2-Docker, Mechazo11/ros2_orb_slam3, etc.).
    """

    def test_code_matrix_maps_x_opt_to_up(self):
        """Code matrix: optical +X (right) → ENU [0,0,1] (+Z = Up)."""
        x_opt = np.array([1.0, 0.0, 0.0])
        result = _R_OPT_TO_ENU_CODE @ x_opt
        assert_allclose(result, [0.0, 0.0, 1.0], msg='x_opt → ENU Z (Up)')

    def test_code_matrix_maps_y_opt_to_minus_x(self):
        """Code matrix: optical +Y (down) → ENU [-1,0,0] (-X = West)."""
        y_opt = np.array([0.0, 1.0, 0.0])
        result = _R_OPT_TO_ENU_CODE @ y_opt
        assert_allclose(result, [-1.0, 0.0, 0.0], msg='y_opt → ENU -X (West)')

    def test_code_matrix_maps_z_opt_to_minus_y(self):
        """Code matrix: optical +Z (forward) → ENU [0,-1,0] (-Y = South)."""
        z_opt = np.array([0.0, 0.0, 1.0])
        result = _R_OPT_TO_ENU_CODE @ z_opt
        assert_allclose(result, [0.0, -1.0, 0.0], msg='z_opt → ENU -Y (South)')

    def test_comment_matrix_maps_z_opt_to_east(self):
        """Comment description: optical +Z (forward) → ENU [1,0,0] (+X = East).
        i.e. x_enu = z_opt as the comment states.
        """
        z_opt = np.array([0.0, 0.0, 1.0])
        result = _R_OPT_TO_ENU_COMMENT @ z_opt
        assert_allclose(result, [1.0, 0.0, 0.0], atol=1e-9,
                         msg='Comment: z_opt → ENU +X (East)')

    def test_comment_matrix_maps_x_opt_to_south(self):
        """Comment description: optical +X (right) → ENU [0,-1,0] (-Y = South).
        i.e. y_enu = -x_opt as the comment states.
        """
        x_opt = np.array([1.0, 0.0, 0.0])
        result = _R_OPT_TO_ENU_COMMENT @ x_opt
        assert_allclose(result, [0.0, -1.0, 0.0], atol=1e-9,
                         msg='Comment: x_opt → ENU -Y (South)')

    def test_comment_matrix_maps_y_opt_to_down(self):
        """Comment description: optical +Y (down) → ENU [0,0,-1] (-Z = Down).
        i.e. z_enu = -y_opt as the comment states.
        """
        y_opt = np.array([0.0, 1.0, 0.0])
        result = _R_OPT_TO_ENU_COMMENT @ y_opt
        assert_allclose(result, [0.0, 0.0, -1.0], atol=1e-9,
                         msg='Comment: y_opt → ENU -Z (Down)')

    def test_code_matrix_is_transpose_of_comment_matrix(self):
        """The code matrix equals the TRANSPOSE of the comment-described matrix.

        This is the key discrepancy: transposing a rotation matrix inverts it,
        producing a completely different transformation. Verify with your specific
        ORB-SLAM3 ROS2 wrapper before flight.
        """
        assert_allclose(_R_OPT_TO_ENU_CODE, _R_OPT_TO_ENU_COMMENT.T, atol=1e-9,
                         msg='Code matrix should be the transpose of comment matrix')

    def test_code_matrix_is_valid_rotation(self):
        """_R_OPT_TO_ENU_CODE is a valid SO(3) rotation matrix."""
        assert is_rotation_matrix(_R_OPT_TO_ENU_CODE, atol=1e-9), \
            'Code matrix is not a valid rotation matrix'

    def test_comment_matrix_is_valid_rotation(self):
        """_R_OPT_TO_ENU_COMMENT is a valid SO(3) rotation matrix."""
        assert is_rotation_matrix(_R_OPT_TO_ENU_COMMENT, atol=1e-9), \
            'Comment matrix is not a valid rotation matrix'

    def test_code_and_comment_are_different(self):
        """Code matrix and comment matrix are NOT the same (the discrepancy is real)."""
        are_same = np.allclose(_R_OPT_TO_ENU_CODE, _R_OPT_TO_ENU_COMMENT, atol=1e-9)
        assert not are_same, \
            'Unexpected: code and comment matrices should differ — discrepancy resolved?'


# ─── Standalone runner (no pytest required) ───────────────────────────────────

if __name__ == '__main__':
    passed = 0
    failed = 0
    suites = [
        TestEnuToNedPosition,
        TestEnuRotToNedRot,
        TestRotmatToQuatWXYZ,
        TestOriginLock,
        TestJumpDetection,
        TestVelocityFiniteDiff,
        TestOpticalToEnuMatrix,
    ]
    for suite_cls in suites:
        suite = suite_cls()
        for name in sorted(m for m in dir(suite_cls) if m.startswith('test_')):
            try:
                getattr(suite, name)()
                print(f'  PASS  {suite_cls.__name__}.{name}')
                passed += 1
            except Exception as exc:
                print(f'  FAIL  {suite_cls.__name__}.{name}: {exc}')
                traceback.print_exc()
                failed += 1
    print(f'\n{"=" * 60}')
    print(f'  {passed} passed   {failed} failed')
    print('=' * 60)
    sys.exit(1 if failed else 0)
