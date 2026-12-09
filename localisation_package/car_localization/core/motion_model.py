import numpy as np
# from math import pi, log, exp, sqrt, cos, sin, pi, atan2
import math
from dataclasses import dataclass
from scipy.optimize import least_squares
import sys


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
                      (th + inc.dth)])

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

    def increment(self, dx, dy, dth, cov36) -> MotionIncrement:
        """cov36: the 6x6 row-major covariance from PoseWithCovariance (length 36)."""
        s = self.noise_scale
        sig = (max(math.sqrt(max(cov36[0], 0.0)) * s, self.min_sigma[0]),
               max(math.sqrt(max(cov36[7], 0.0)) * s, self.min_sigma[1]),
               max(math.sqrt(max(cov36[35], 0.0)) * s, self.min_sigma[2]))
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