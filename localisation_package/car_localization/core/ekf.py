"""Landmark EKF over the planar pose [x, y, yaw] in the map frame.

Pure Python and numpy, no ROS, so it can be unit tested without rclpy.
"""
import numpy as np

from car_localization.core.motion_model import BaseMotionModel, IMUMotionModel, propagate
from car_localization.core.sensor_model import LandmarkSensorModel, VOSensorModel


class EKFilterCore:

    def __init__(self, params: dict):
        self.params = params

        self.vo_sensor = VOSensorModel(
            sigma_xy=params.get('vo_sigma_xy', 0.05),
            sigma_yaw=params.get('vo_sigma_yaw', 0.03),
            gate_chi2=params.get('vo_gate_chi2', 11.34),
            cam_in_base=params.get('vo_cam_in_base', (0.0, 0.0, 0.0)))
        self.sensor = LandmarkSensorModel(
            params['landmarks'],
            range_sigma_a=params['range_sigma_a'],
            range_sigma_b=params['range_sigma_b'],
            bearing_sigma=params['bearing_sigma'],
            gate_chi2=params['gate_chi2'],
            min_range=params['min_range'],
            max_range=params['max_range'])
        self.use_imu = params['use_imu']
        if self.use_imu:
            self.imu = IMUMotionModel(params.get('gyro_sigma', 0.01),
                          params.get('gyro_bias', 0.0))
        self.base = BaseMotionModel(params['wheelbase'],
                                            params['process_noise_std'],
                                            params['process_noise_yaw'])

        self.state = None
        self.P = None
        self.reset()

    def reset(self, initial_state=None, initial_cov=None):
        """(Re)initialise the filter. Defaults come from init_pose / init_std."""
        if initial_state is None:
            initial_state = self.params['init_pose']
        if initial_cov is None:
            initial_cov = np.diag(np.square(self.params['init_std']))
        self.state = np.array(initial_state, dtype=float)
        self.P = np.array(initial_cov, dtype=float)
        if hasattr(self, 'vo_sensor'):
            self.vo_sensor.reset()

    def update_vo(self, obs):
        self.state, self.P, res = self.vo_sensor.update(self.state, self.P, obs)
        return res

    def set_landmarks(self, landmarks: dict):
        """Replace the landmark map {id: (x, y)}. Call this from whatever source you choose."""
        self.sensor.landmarks = landmarks

    def add_imu_sample(self, wz: float, stamp_s: float):
        if self.use_imu:
            self.imu.add_sample(wz, stamp_s)

    def predict(self, dt: float, control: dict = None):
        """control = {'speed': m/s, 'steer': rad}. Heading comes from the gyro if usable."""
        inc=None
        if self.use_imu:
            g, g_dt = self.imu.take()
            inc = self.imu.increment(control['speed'], dt, g, g_dt)
            self.imu.update_bias(self.imu._last_w, abs(control['speed']) < 0.01)
        if inc is None:
            inc = self.base.increment(control['speed'], control['steer'], dt)
        # if odom is not None:
        #     inc = self.vo_sensor.increment(odom['dx'], odom['dy'], odom['dth'], odom['cov'])
        
        qxy, qth = 1e-5, 1e-5
        self.P = self.P + np.diag([qxy * dt, qxy * dt, qth * dt])
        self.state, self.P = propagate(self.state, self.P, inc)
        return self.state, self.P

    def update(self, measurement):
        """measurement: one LandmarkObservation or a list of them. Returns UpdateResults."""
        obs_list = measurement if isinstance(measurement, (list, tuple)) else [measurement]
        before = self.state.copy()
        results = []
        for obs in obs_list:
            self.state, self.P, res = self.sensor.update(self.state, self.P, obs)
            results.append(res)
        if any(r.accepted for r in results):
            self.vo_sensor.apply_correction(before, self.state)
        return results

    def estimate(self):
        return self.state.copy(), self.P.copy()
