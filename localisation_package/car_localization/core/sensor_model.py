import math
from dataclasses import dataclass

import numpy as np

@dataclass
class LandmarkObservation:
    id: int
    range: float        # distance from landmark, m
    bearing: float      # angle from landmark, rad, positive to the left


@dataclass
class UpdateResult:
    id: int
    err: np.ndarray     # [range error, bearing error]
    err_sq: float       # normalised error squared (should average ~2)
    accepted: bool
    reason: str = ''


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
        return np.array([math.sqrt(dx**2 + dy**2), math.atan2(dy, dx) - x[2]])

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
        if math.sqrt(dx**2 + dy**2) < 1e-6:
            return x, P, UpdateResult(obs.id, np.zeros(2), 0.0, False, 'hit')

        z = np.array([obs.range, obs.bearing])
        z_hat = self.predict_measurement(x, obs.id)
        nu = np.array([z[0] - z_hat[0], z[1] - z_hat[1]])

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