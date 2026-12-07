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

    def increment(self, vx, vyaw, dt, dth_override=None) -> MotionIncrement:
        """dth_override: pass a gyro-derived heading change to replace the steering estimate."""
        dist = vx * dt
        if dth_override is None:
            dth = (vx / self.L) * math.tan(vyaw) * dt
        else:
            dth = dth_override
        d = abs(dist)
        sig = (self.noise_xy * d + 5e-4,
               self.noise_xy * d + 5e-4,
               self.noise_yaw * d + 5e-4)
        return MotionIncrement(dist, 0.0, dth, sig, 'bicycle')
    

# class GyroHeadingModel:
#     """Integrates gyro-z between predict steps and fuses it with another heading increment."""

#     def __init__(self, gyro_sigma=0.01, bias=0.0):
#         self.gyro_sigma = gyro_sigma    # rad/s noise
#         self.bias = bias                # rad/s, measure while stationary
#         self._dtheta = 0.0
#         self._dt = 0.0
#         self._last_stamp = None

#     def add_sample(self, wz: float, stamp_s: float):
#         if self._last_stamp is not None:
#             dt = stamp_s - self._last_stamp
#             if 0.0 < dt < 0.5:
#                 self._dtheta += (wz - self.bias) * dt
#                 self._dt += dt
#         self._last_stamp = stamp_s

#     def take(self):
#         """Return (dtheta, dt) accumulated since the last call, and reset."""
#         out = (self._dtheta, self._dt)
#         self._dtheta, self._dt = 0.0, 0.0
#         return out

#     def fuse(self, inc: MotionIncrement, dtheta_gyro: float, dt: float) -> MotionIncrement:
#         """Inverse-variance blend of the increment's heading with the gyro heading."""
#         if dt <= 0.0:
#             return inc
#         var_g = (self.gyro_sigma * dt) ** 2
#         var_i = inc.sigmas[2] ** 2
#         w_i, w_g = 1.0 / var_i, 1.0 / var_g
#         dth = (w_i * inc.dth + w_g * dtheta_gyro) / (w_i + w_g)
#         sig_th = math.sqrt(1.0 / (w_i + w_g))
#         return MotionIncrement(inc.dx, inc.dy, dth,
#                                (inc.sigmas[0], inc.sigmas[1], sig_th),
#                                inc.source + '+gyro')