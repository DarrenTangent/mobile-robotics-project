import numpy as np
import math
from dataclasses import dataclass
import sys

from car_localization.core.sensor_model import LandmarkObservation ,VOSensorModel, VOObservation, wrap, WallSensorModel


@dataclass
class MotionIncrement:
    dx: float            # forward displacement in the robot frame (m)
    dy: float            # leftward displacement in the robot frame (m)
    dth: float           # heading change (rad)
    sigmas: tuple        # (sigma_dx, sigma_dy, sigma_dth)
    source: str = ''     # 'vo', 'base', ...       
        
def propagate(x: np.ndarray, P: np.ndarray, inc: MotionIncrement):
    th = x[2]
    c, s = math.cos(th), math.sin(th)

    x_new = np.array([x[0] + inc.dx * c - inc.dy * s,
                      x[1] + inc.dx * s + inc.dy * c,
                      wrap(th + inc.dth)])

    F = np.array([[1.0, 0.0, -inc.dx * s - inc.dy * c],
                  [0.0, 1.0, inc.dx * c - inc.dy * s],
                  [0.0, 0.0, 1.0]])
    G = np.array([[c, -s, 0.0],
                  [s, c, 0.0],
                  [0.0, 0.0, 1.0]])
    Qd = np.diag(np.square(inc.sigmas))

    P_new = F @ P @ F.T + G @ Qd @ G.T
    return x_new, 0.5 * (P_new + P_new.T)

class VOMotionModel:
    def __init__(self, noise_scale=2.0, min_sigma=(0.005, 0.005, 0.005)):
        self.noise_scale = noise_scale      
        self.min_sigma = min_sigma          

    def increment(self, dx, dy, dth, cov36, dt=1.0) -> MotionIncrement:
        s = self.noise_scale
        k = math.sqrt(dt)                      
        sig = (max(math.sqrt(max(cov36[0], 0.0)) * s, self.min_sigma[0] * k),
            max(math.sqrt(max(cov36[7], 0.0)) * s, self.min_sigma[1] * k),
            max(math.sqrt(max(cov36[35], 0.0)) * s, self.min_sigma[2] * k))
        return MotionIncrement(dx, dy, dth, sig, 'vo')

class BaseMotionModel:
    def __init__(self, wheelbase, noise_xy=0.05, noise_yaw=0.15):
        self.L = wheelbase
        self.noise_xy = noise_xy        
        self.noise_yaw = noise_yaw      

    def increment(self, vx, vyaw, dt) -> MotionIncrement:
        dist = vx * dt
        dth = (vx / self.L) * math.tan(vyaw) * dt
        d = abs(dist)
        sig = (self.noise_xy * d + 5e-4,
               self.noise_xy * d + 5e-4,
               self.noise_yaw * d + 5e-4)
        return MotionIncrement(dist, 0.0, dth, sig, 'base')
    
class IMUMotionModel:
    def __init__(self, gyro_sigma=0.01, gyro_bias=0.0, bias_sigma=0.002,
                 noise_xy=0.05, max_gap=0.1):
        self.gyro_sigma = gyro_sigma      
        self.bias = gyro_bias           
        self.bias_sigma = bias_sigma     
        self.noise_xy = noise_xy         
        self.max_gap = max_gap            
        self._dth = 0.0                  
        self._dt = 0.0                    
        self._last_t = None
        self._last_w = 0.0

    def add_sample(self, wz: float, stamp_s: float):
        if self._last_t is not None:
            gap = stamp_s - self._last_t
            if 0.0 < gap < self.max_gap:
                self._dth += (0.5 * (wz + self._last_w) - self.bias) * gap
                self._dt += gap
        self._last_t, self._last_w = stamp_s, wz

    def take(self):
        out = (self._dth, self._dt)
        self._dth, self._dt = 0.0, 0.0
        return out

    def update_bias(self, wz: float, stationary: bool, alpha=0.01):
   
        if stationary:
            self.bias += alpha * (wz - self.bias)


    def increment(self, vx, dt, dth_gyro, gyro_dt):
        if gyro_dt < 0.5 * dt:
            return None                   
        dth = dth_gyro * (dt / gyro_dt)   
        dist = vx * dt
        d = abs(dist)
        sig = (self.noise_xy * d + 5e-4,
               self.noise_xy * d + 5e-4,
               math.hypot(self.gyro_sigma, self.bias_sigma) * dt + 5e-4)
        return MotionIncrement(dist, 0.0, dth, sig, 'imu')