import math
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class LandmarkObservation:
    id: int
    range: float        # distance from landmark, m
    bearing: float      # angle from landmark, rad, positive to the left

@dataclass
class VOObservation:
    x: float                      # camera pose in the VO frame (metres)
    y: float
    yaw: float                    # radians
    cov: Optional[np.ndarray] = None   # optional 3x3 [x, y, yaw] covariance

@dataclass
class UpdateResult:
    id: int
    err: np.ndarray     # [range error, bearing error]
    err_sq: float       # normalised error squared (should average ~2)
    accepted: bool
    reason: str = ''

def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))

def se2_mul(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1],
            a[1] + s * b[0] + c * b[1],
            wrap(a[2] + b[2]))


def se2_inv(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-(c * a[0] + s * a[1]), s * a[0] - c * a[1], wrap(-a[2]))

class LandmarkSensorModel:
    def __init__(self, landmarks: dict, range_sigma_a=0.05, range_sigma_b=0.01,
                 bearing_sigma=0.03, gate_chi2=9.21, min_range=0.3, max_range=9.0):
        """
        landmarks     : {id: (mx, my)} in the map frame
        range sigma   : sigma_r = a + b * r^2   (stereo depth error grows ~ Z^2)
        gate_chi2     : 5.99 (95%) or 9.21 (99%) for 2 DoF
        min/max_range : stereo depth is unreliable outside this band, so ignore those hits
        """
        self.landmarks = landmarks
        self.a, self.b = range_sigma_a, range_sigma_b
        self.sigma_bearing = bearing_sigma
        self.gate = gate_chi2 # Threshold for error
        self.min_range, self.max_range = min_range, max_range

    def landmark_exists(self, lid: int) -> bool:
        return lid in self.landmarks

    def predict_measurement(self, x, lid):
        mx, my = self.landmarks[lid]
        dx, dy = mx - x[0], my - x[1]
        return np.array([math.sqrt(dx**2 + dy**2), wrap(math.atan2(dy, dx) - x[2])])

    def jacobian(self, x, lid):
        mx, my = self.landmarks[lid]
        dx, dy = mx - x[0], my - x[1]
        q = dx * dx + dy * dy
        r = math.sqrt(q)
        return np.array([[-dx / r, -dy / r, 0.0],
                         [dy / q, -dx / q, -1.0]])

    def noise(self, rng: float) -> np.ndarray:
        sigma_r = self.a + self.b * rng**2
        return np.diag([sigma_r ** 2, self.sigma_bearing ** 2])

    # ---------------- Kalman update ----------------
    def update(self, x, P, obs: LandmarkObservation):
        """Returns (x_new, P_new, UpdateResult). State is unchanged if the obs is rejected."""
        
        if not self.landmark_exists(obs.id):
            return x, P, UpdateResult(obs.id, np.zeros(2), 0.0, False, 'unknown id')
        if not (self.min_range <= obs.range <= self.max_range):
            return x, P, UpdateResult(obs.id, np.zeros(2), 0.0, False, 'range out of band')

        mx, my = self.landmarks[obs.id]
        dx, dy = mx - x[0], my - x[1]
        if math.sqrt(dx**2 + dy**2) < 0.05:
            return x, P, UpdateResult(obs.id, np.zeros(2), 0.0, False, 'hit')

        z = np.array([obs.range, obs.bearing])
        z_hat = self.predict_measurement(x, obs.id)
        # nu = np.array([z[0] - z_hat[0], z[1] - z_hat[1]])
        nu = z - z_hat
        nu[1] = wrap(nu[1])

        H = self.jacobian(x, obs.id)
        R = self.noise(obs.range)
        S = H @ P @ H.T + R
        err_sq = float(nu @ np.linalg.solve(S, nu))

        if err_sq > self.gate:
            return x, P, UpdateResult(obs.id, nu, err_sq, False, 'gated')

        K = P @ H.T @ np.linalg.inv(S)
        x_new = x + K @ nu
        x_new[2] = wrap(x_new[2])
        I_KH = np.eye(3) - K @ H
        P_new = I_KH @ P @ I_KH.T + K @ R @ K.T 
        P_new = 0.5 * (P_new + P_new.T)
        
        return x_new, P_new, UpdateResult(obs.id, nu, err_sq, True)
    
    
class VOSensorModel:
    """Visual odometry as an absolute [x, y, yaw] measurement in the map frame."""

    def __init__(self, sigma_xy=0.05, sigma_yaw=0.03, gate_chi2=11.34,
                 cam_in_base=(0.0, 0.0, 0.0), max_jump=1.0, cov_inflation=10.0, relative_mode = False):
        self.R_default = np.diag([sigma_xy**2, sigma_xy**2, sigma_yaw**2])
        self.gate_chi2 = gate_chi2            # 11.34 = 99% for 3 dof
        self.max_jump = max_jump              # reject VO that disagrees by more (m)
        self.cov_inflation = cov_inflation    # VO errors are correlated, so inflate
        self.T_cam_base = se2_inv(cam_in_base)  # pose of base in the camera frame
        self.T_map_vo = None                  # set by set_anchor()
        self.relative_mode = relative_mode

    # ---------------- frames ----------------
    def reset(self):
        """Call when the filter is re-initialised, so VO is re-anchored."""
        self.T_map_vo = None

    def _base_in_vo(self, obs):
        return se2_mul((obs.x, obs.y, obs.yaw), self.T_cam_base)

    def set_anchor(self, state, obs):
        self.T_map_vo = se2_mul(tuple(state[:3]), se2_inv(self._base_in_vo(obs)))

    def to_map(self, obs):
        return np.array(se2_mul(self.T_map_vo, self._base_in_vo(obs)))

    # ---------------- EKF pieces ----------------
    def predict_measurement(self, state):
        """h(x): VO observes the pose directly."""
        return np.array(state[:3], dtype=float)

    def jacobian(self, state):
        return np.eye(3)

    def noise(self, obs):
        """R: the VO covariance if provided, else the default, both inflated."""
        R = obs.cov if obs.cov is not None else self.R_default
        return np.array(R, dtype=float) * self.cov_inflation
    
    def apply_correction(self, before, after):
        """Move the anchor by a correction another update applied to the state.

        before / after: the filter state [x, y, yaw] just before and just after
        the update (in the map frame).
        """
        if self.T_map_vo is None:
            return
        corr = se2_mul(tuple(after[:3]), se2_inv(tuple(before[:3])))
        self.T_map_vo = se2_mul(corr, self.T_map_vo)

    def update(self, state, P, obs):
        if not np.all(np.isfinite([obs.x, obs.y, obs.yaw])):
            return state, P, UpdateResult(-1, np.zeros(3), 0.0, False, 'non-finite VO')
        if self.T_map_vo is None:
            self.set_anchor(state, obs)
            return state, P, UpdateResult(-1, np.zeros(3), 0.0, False, 'anchor set')

        z = self.to_map(obs)
        h = self.predict_measurement(state)
        y = z - h
        y[2] = wrap(y[2])

        if math.hypot(y[0], y[1]) > self.max_jump:
            return state, P, UpdateResult(-1, y, 0.0, False, 'jump too large')

        H = self.jacobian(state)
        R = self.noise(obs)
        S = H @ P @ H.T + R
        err_sq = float(y @ np.linalg.solve(S, y))
        if err_sq > self.gate_chi2:
            return state, P, UpdateResult(-1, y, err_sq, False, 'gated')

        K = P @ H.T @ np.linalg.inv(S)
        before = np.array(state, dtype=float)
        state = before + K @ y
        state[2] = wrap(state[2])
        I_KH = np.eye(3) - K @ H
        P = I_KH @ P @ I_KH.T + K @ R @ K.T          # Joseph form
        P = 0.5 * (P + P.T)
        if self.relative_mode:
            self.apply_correction(before, state)
        return state, P, UpdateResult(-1, y, err_sq, True)
    
class WallSensorModel:
    """Point-to-line update against the solid court walls (judges' frame).

    Walls (n . p = d): x = 0, x = width, y = length.  y = 0 is glass: ignored.
    """

    def __init__(self, width=6.38, length=9.72, sigma=0.05, inflation=10.0,
                 gate=0.25, min_points=15, max_points=60,
                 max_corr_xy=0.30, max_corr_yaw=0.17, margin=0.25):
        self.W, self.H = width, length
        self.walls = np.array([[1.0, 0.0, 0.0],
                               [1.0, 0.0, width],
                               [0.0, 1.0, length]])
        self.sigma, self.inflation = sigma, inflation   # inflation: points are correlated
        self.gate = gate                                # max distance to a wall to associate (m)
        self.min_points, self.max_points = min_points, max_points
        self.max_corr_xy, self.max_corr_yaw = max_corr_xy, max_corr_yaw
        self.margin = margin

    def _reject(self, x, P, reason, n=0):
        return x, P, UpdateResult(-2, np.array([0.0, float(n)]), 0.0, False, reason)

    def update(self, x, P, pts):
        """pts: Nx2 array of points in base_link (already height/range filtered)."""
        if pts is None or len(pts) < self.min_points:
            return self._reject(x, P, 'too few points', 0 if pts is None else len(pts))

        c, s = math.cos(x[2]), math.sin(x[2])
        px, py = pts[:, 0], pts[:, 1]
        mx = x[0] + c * px - s * py
        my = x[1] + s * px + c * py

        # only points inside the court (rejects clutter behind the glass)
        inside = ((mx > -self.margin) & (mx < self.W + self.margin) &
                  (my > -0.05) & (my < self.H + self.margin))

        res = np.stack([self.walls[k, 0] * mx + self.walls[k, 1] * my - self.walls[k, 2]
                        for k in range(3)], axis=1)               # N x 3
        k = np.argmin(np.abs(res), axis=1)
        r = res[np.arange(len(k)), k]
        idx = np.where(inside & (np.abs(r) < self.gate))[0]
        if len(idx) < self.min_points:
            return self._reject(x, P, 'too few inliers', len(idx))
        if len(idx) > self.max_points:
            idx = idx[np.linspace(0, len(idx) - 1, self.max_points).astype(int)]

        n = self.walls[k[idx], :2]
        dmx = -s * px[idx] - c * py[idx]
        dmy = c * px[idx] - s * py[idx]
        H = np.column_stack([n[:, 0], n[:, 1], n[:, 0] * dmx + n[:, 1] * dmy])
        nu = -r[idx]                                              # want n.m = d
        R = np.eye(len(idx)) * (self.sigma ** 2 * self.inflation)

        S = H @ P @ H.T + R
        K = np.linalg.solve(S, H @ P).T                           # P H^T S^-1
        dx = K @ nu
        if math.hypot(dx[0], dx[1]) > self.max_corr_xy or abs(dx[2]) > self.max_corr_yaw:
            return self._reject(x, P, 'correction too large', len(idx))

        x_new = np.array(x, dtype=float) + dx
        x_new[2] = wrap(x_new[2])
        I_KH = np.eye(3) - K @ H
        P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
        P_new = 0.5 * (P_new + P_new.T)
        err = np.array([float(np.mean(np.abs(nu))), float(len(idx))])
        return x_new, P_new, UpdateResult(-2, err, float(nu @ nu), True)