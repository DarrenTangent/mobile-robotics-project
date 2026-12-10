import numpy as np
# from math import pi, log, exp, sqrt, cos, sin, pi, atan2
import math
from dataclasses import dataclass
from scipy.optimize import least_squares
import sys

from car_localization.core.sensor_model import LandmarkObservation ,VOSensorModel, VOObservation, wrap, WallSensorModel


@dataclass
class MotionIncrement:
    dx: float            # forward displacement in the robot frame (m)
    dy: float            # leftward displacement in the robot frame (m)
    dth: float           # heading change (rad)
    sigmas: tuple        # (sigma_dx, sigma_dy, sigma_dth)
    source: str = ''     # 'vo', 'bicycle', ... (handy for logging)        
        
def propagate(x: np.ndarray, P: np.ndarray, inc: MotionIncrement):
    """Apply a robot-frame increment to a map-frame state. Returns (x_new, P_new)."""
    th = x[2]
    c, s = math.cos(th), math.sin(th)

    x_new = np.array([x[0] + inc.dx * c - inc.dy * s,
                      x[1] + inc.dx * s + inc.dy * c,
                      wrap(th + inc.dth)])

    # Jacobian of f w.r.t. the state
    F = np.array([[1.0, 0.0, -inc.dx * s - inc.dy * c],
                  [0.0, 1.0, inc.dx * c - inc.dy * s],
                  [0.0, 0.0, 1.0]])
    # Jacobian of f w.r.t. the increment (rotates the noise into the map frame)
    G = np.array([[c, -s, 0.0],
                  [s, c, 0.0],
                  [0.0, 0.0, 1.0]])
    Qd = np.diag(np.square(inc.sigmas))

    P_new = F @ P @ F.T + G @ Qd @ G.T
    return x_new, 0.5 * (P_new + P_new.T)

class VOMotionModel:
    """Wraps the increment published by stereo_vo_node (~/delta)."""

    def __init__(self, noise_scale=2.0, min_sigma=(0.005, 0.005, 0.005)):
        self.noise_scale = noise_scale      # VO covariances are optimistic, so inflate
        self.min_sigma = min_sigma          # never trust VO more than this

    def increment(self, dx, dy, dth, cov36, dt=1.0) -> MotionIncrement:
        s = self.noise_scale
        k = math.sqrt(dt)                       # min_sigma is now "per sqrt(second)"
        sig = (max(math.sqrt(max(cov36[0], 0.0)) * s, self.min_sigma[0] * k),
            max(math.sqrt(max(cov36[7], 0.0)) * s, self.min_sigma[1] * k),
            max(math.sqrt(max(cov36[35], 0.0)) * s, self.min_sigma[2] * k))
        return MotionIncrement(dx, dy, dth, sig, 'vo')

class BaseMotionModel:
    def __init__(self, wheelbase, noise_xy=0.05, noise_yaw=0.15):
        self.L = wheelbase
        self.noise_xy = noise_xy        # fraction of distance travelled
        self.noise_yaw = noise_yaw      # rad per metre travelled

    def increment(self, vx, vyaw, dt) -> MotionIncrement:
        dist = vx * dt
        dth = (vx / self.L) * math.tan(vyaw) * dt
        d = abs(dist)
        sig = (self.noise_xy * d + 5e-4,
               self.noise_xy * d + 5e-4,
               self.noise_yaw * d + 5e-4)
        return MotionIncrement(dist, 0.0, dth, sig, 'base')
    
class IMUMotionModel:
    """Heading increment from the gyro, distance from wheel speed."""

    def __init__(self, gyro_sigma=0.01, gyro_bias=0.0, bias_sigma=0.002,
                 noise_xy=0.05, max_gap=0.1):
        self.gyro_sigma = gyro_sigma      # rad/s, white noise per sample
        self.bias = gyro_bias             # rad/s, subtracted from every sample
        self.bias_sigma = bias_sigma      # rad/s, residual bias uncertainty
        self.noise_xy = noise_xy          # fraction of distance travelled
        self.max_gap = max_gap            # ignore gaps longer than this (s)
        self._dth = 0.0                   # heading accumulated since last take()
        self._dt = 0.0                    # time covered by those samples
        self._last_t = None
        self._last_w = 0.0

    # ---------------- gyro buffer ----------------
    def add_sample(self, wz: float, stamp_s: float):
        """wz: yaw rate about +z (rad/s, left turn positive). Trapezoidal integration."""
        if self._last_t is not None:
            gap = stamp_s - self._last_t
            if 0.0 < gap < self.max_gap:
                self._dth += (0.5 * (wz + self._last_w) - self.bias) * gap
                self._dt += gap
        self._last_t, self._last_w = stamp_s, wz

    def take(self):
        """Returns (heading increment, time covered) and clears the buffer."""
        out = (self._dth, self._dt)
        self._dth, self._dt = 0.0, 0.0
        return out

    def update_bias(self, wz: float, stationary: bool, alpha=0.01):
        """Slowly learn the bias while the car is stopped."""
        if stationary:
            self.bias += alpha * (wz - self.bias)

    # ---------------- increment ----------------
    def increment(self, vx, dt, dth_gyro, gyro_dt):
        """Returns a MotionIncrement, or None if the gyro stream was too patchy."""
        if gyro_dt < 0.5 * dt:
            return None                   # caller falls back to BaseMotionModel
        dth = dth_gyro * (dt / gyro_dt)   # scale to the filter's step length
        dist = vx * dt
        d = abs(dist)
        sig = (self.noise_xy * d + 5e-4,
               self.noise_xy * d + 5e-4,
               math.hypot(self.gyro_sigma, self.bias_sigma) * dt + 5e-4)
        return MotionIncrement(dist, 0.0, dth, sig, 'imu')