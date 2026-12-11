#!/usr/bin/env python3
import math

import numpy as np
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros import TransformBroadcaster, Buffer, TransformListener

from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, Twist, PoseArray
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import Float32MultiArray

from car_localization.core.motion_model import BaseMotionModel, IMUMotionModel, VOMotionModel, propagate
from car_localization.core.sensor_model import LandmarkObservation, LandmarkSensorModel, VOSensorModel, VOObservation, WallSensorModel, se2_mul, se2_inv


def quat_to_yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def initial_cov_from_msg(cov36, fallback):
    """The [x, y, yaw] block of a PoseWithCovarianceStamped's 6x6 covariance, or `fallback`
    when the message carries none (all zeros) or an unusable one."""
    try:
        c = np.array(cov36, dtype=float).reshape(6, 6)
    except ValueError:
        return np.array(fallback, dtype=float)
    P = c[np.ix_([0, 1, 5], [0, 1, 5])]
    P = 0.5 * (P + P.T)
    if not np.all(np.isfinite(P)) or np.any(np.linalg.eigvalsh(P) <= 0.0):
        return np.array(fallback, dtype=float)
    return P

# ======================================================================
# Core filter
# ======================================================================
class EKFilterCore:

    def __init__(self, params: dict):
        self.params = params

        self.vo_sensor = VOSensorModel(
            sigma_xy=params.get('vo_sigma_xy', 0.05),
            sigma_yaw=params.get('vo_sigma_yaw', 0.03),
            gate_chi2=params.get('vo_gate_chi2', 11.34),
            cam_in_base=params.get('vo_cam_in_base', (0.0, 0.0, 0.0)),
            relative_mode=params.get('vo_relative', True))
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
        self.vo_as_motion = params.get('vo_as_motion', True)
        self.vo_motion = VOMotionModel(params.get('noise_scale', 2.0),
                                    tuple(params.get('min_sigma', (0.005, 0.005, 0.005))))
        self._vo_delta = None
        self._vo_cov = None
        self._vo_age = 1e9

        self.walls = WallSensorModel(
            width=params.get('court_width', 6.38), length=params.get('court_length', 9.72),
            sigma=params.get('wall_sigma', 0.05), inflation=params.get('wall_inflation', 10.0),
            gate=params.get('wall_gate', 0.25), min_points=params.get('wall_min_points', 15))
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
        if hasattr(self, '_vo_delta'):
            self._vo_delta = None

    def update_vo(self, obs):
        self.state, self.P, res = self.vo_sensor.update(self.state, self.P, obs)
        return res
    
    def add_vo_delta(self, dx, dy, dth, cov36):
        """Accumulate ZED motion (in the previous body frame) until the next predict()."""
        self._vo_delta = (dx, dy, dth) if self._vo_delta is None \
            else se2_mul(self._vo_delta, (dx, dy, dth))
        self._vo_cov = list(cov36)

    def update_walls(self, pts):
        before = self.state.copy()
        self.state, self.P, res = self.walls.update(self.state, self.P, pts)
        if res.accepted:
            self.vo_sensor.apply_correction(before, self.state)
        return res

    def set_landmarks(self, landmarks: dict):
        """Replace the landmark map {id: (x, y)}. Call this from whatever source you choose."""
        self.sensor.landmarks = landmarks

    def add_imu_sample(self, wz: float, stamp_s: float):
        if self.use_imu:
            self.imu.add_sample(wz, stamp_s)

    def predict(self, dt: float, control: dict = None):
        inc = None
        g, g_dt = (0.0, 0.0)
        if self.use_imu:
            g, g_dt = self.imu.take()
            # learn gyro bias whenever the car is stopped, on every path
            self.imu.update_bias(self.imu._last_w, abs(control['speed']) < 0.01)

        if self.vo_as_motion and self._vo_cov is not None:
            if self._vo_delta is not None:
                d, self._vo_delta, self._vo_age = self._vo_delta, None, 0.0
            else:
                self._vo_age += dt
                d = (0.0, 0.0, 0.0) if self._vo_age < 0.3 else None   # ZED fresh: no double motion
            if d is not None:
                dth = d[2]
                if self.use_imu and g_dt > 0.5 * dt:
                    dth = g * (dt / g_dt)                              # gyro for yaw
                inc = self.vo_motion.increment(d[0], d[1], dth, self._vo_cov, dt)

        if inc is None and self.use_imu:
            inc = self.imu.increment(control['speed'], dt, g, g_dt)
        if inc is None:
            inc = self.base.increment(control['speed'], control['steer'], dt)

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


# ======================================================================
# ROS 2 node
# ======================================================================
class EKFilterNode(Node):
    def __init__(self):
        super().__init__('localization_node')

        # ---- Parameters (declared with defaults) ----
        self.declare_parameter('update_rate_hz', 30.0)
        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_link')
        # 'map_to_odom' (use robot_odom pose), 'map_to_base', or 'none'
        self.declare_parameter('tf_mode', 'map_to_odom')

        # topics
        self.declare_parameter('landmark_topic', 'sensor/landmark_observations')   # TODO decide -> might not have a node specifically for landmark recognition
        self.declare_parameter('cmd_vel_topic', 'cmd_vel')
        self.declare_parameter('odom_topic', '/zed/zed_node/odom')
        self.declare_parameter('imu_topic', '/zed/zed_node/imu/data')
        self.declare_parameter('map_topic', '/map')                          # TODO decide

        # filter parameters
        self.declare_parameter('init_pose', [0.5, 0.5, 0.0])
        self.declare_parameter('init_std', [0.2, 0.2, 0.2])
        self.declare_parameter('wheelbase', 0.27)                           # TODO measure (m)
        self.declare_parameter('max_steer', 0.6)                            # rad
        self.declare_parameter('process_noise_std', 0.05)    # position noise, fraction of distance
        self.declare_parameter('process_noise_yaw', 0.15)    # heading noise, rad per metre
        self.declare_parameter('use_imu', False)
        self.declare_parameter('gyro_sigma', 0.01)                          # rad/s
        self.declare_parameter('gyro_bias', 0.0)                            # rad/s

        # landmark map (parallel arrays), same frame as the occupancy grid
        self.declare_parameter('landmark_ids', [1, 2, 3, 4])
        self.declare_parameter('landmark_x', [0.38, 6.00, 0.38, 6.00])
        self.declare_parameter('landmark_y', [0.535, 9.185, 9.185, 0.535])

        # sensor model
        self.declare_parameter('range_sigma_a', 0.05)
        self.declare_parameter('range_sigma_b', 0.01)
        self.declare_parameter('bearing_sigma', 0.03)
        self.declare_parameter('gate_chi2', 9.21)
        self.declare_parameter('min_range', 0.3)
        self.declare_parameter('max_range', 9.0)
        self.declare_parameter('use_vo', False)
        self.declare_parameter('vo_topic', '/zed/zed_node/odom')       # check with ros2 topic list
        self.declare_parameter('vo_sigma_xy', 0.05)
        self.declare_parameter('vo_sigma_yaw', 0.03)
        self.declare_parameter('vo_gate_chi2', 11.34)
        self.declare_parameter('vo_cam_in_base', [0.0, 0.0, 0.0])      # camera pose in base_link
        self.declare_parameter('noise_scale', 2.0)
        self.declare_parameter('min_sigma', [0.005, 0.005, 0.005])      # camera pose in base_link
        self.add_on_set_parameters_callback(self._on_params)

        self.declare_parameter('vo_relative', True)
        self.declare_parameter('vo_as_motion', True)
        self.declare_parameter('use_walls', True)
        self.declare_parameter('cloud_topic', '/zed/zed_node/point_cloud/cloud_registered')
        self.declare_parameter('court_width', 6.38)
        self.declare_parameter('court_length', 9.72)
        self.declare_parameter('wall_sigma', 0.05)
        self.declare_parameter('wall_inflation', 10.0)
        self.declare_parameter('wall_gate', 0.25)
        self.declare_parameter('wall_min_points', 15)
        self.declare_parameter('wall_rate_hz', 5.0)
        self.declare_parameter('wall_max_range', 4.0) 
        
        gp = self.get_parameter
        self.update_rate = gp('update_rate_hz').value
        self.global_frame = gp('global_frame').value
        self.odom_frame = gp('odom_frame').value
        self.base_frame = gp('base_frame').value
        self.tf_mode = gp('tf_mode').value
        self.wheelbase = gp('wheelbase').value
        self.max_steer = gp('max_steer').value

        # ---- Core filter ----
        landmarks = {int(i): (float(x), float(y)) for i, x, y in
                     zip(gp('landmark_ids').value, gp('landmark_x').value,
                         gp('landmark_y').value)}
        self.get_logger().info(f'landmarks: {landmarks}, init_pose: {gp("init_pose").value}')
        self.filter = EKFilterCore({
            'init_pose': list(gp('init_pose').value),
            'init_std': list(gp('init_std').value),
            'wheelbase': self.wheelbase,
            'process_noise_std': gp('process_noise_std').value,
            'process_noise_yaw': gp('process_noise_yaw').value,
            'use_imu': gp('use_imu').value,
            'gyro_sigma': gp('gyro_sigma').value,
            'gyro_bias': gp('gyro_bias').value,
            'landmarks': landmarks,
            'range_sigma_a': gp('range_sigma_a').value,
            'range_sigma_b': gp('range_sigma_b').value,
            'bearing_sigma': gp('bearing_sigma').value,
            'gate_chi2': gp('gate_chi2').value,
            'min_range': gp('min_range').value,
            'max_range': gp('max_range').value,
            'noise_scale' : gp('noise_scale').value,
            'min_sigma': gp('min_sigma').value,
            'vo_sigma_xy' : gp('vo_sigma_xy').value,
            'vo_sigma_yaw': gp('vo_sigma_yaw').value,
            'vo_gate_chi2' : gp('vo_gate_chi2').value,
            'vo_cam_in_base' :gp('vo_cam_in_base').value,
            'vo_relative': gp('vo_relative').value,
            'vo_as_motion': gp('vo_as_motion').value,
            'court_width': gp('court_width').value,
            'court_length': gp('court_length').value,
            'wall_sigma': gp('wall_sigma').value,
            'wall_inflation': gp('wall_inflation').value,
            'wall_gate': gp('wall_gate').value,
            'wall_min_points': gp('wall_min_points').value,
        })

        # ---- Latest inputs ----
        self.latest_cmd = (0.0, 0.0)        # (v, w) from cmd_vel
        self.latest_speed = None            # measured speed from robot_odom
        self.odom_pose = None               # (x, y, yaw) of robot_odom, in odom_frame
        self.grid = None                    # latest OccupancyGrid

        self.vo_as_motion = gp('vo_as_motion').value
        self._prev_odom = None
        self._cam_in_base = tuple(float(v) for v in gp('vo_cam_in_base').value)   # (x, y, yaw) in base_link
        self._cam_in_base_inv = se2_inv(self._cam_in_base)  
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.wall_period = 1.0 / gp('wall_rate_hz').value
        self.wall_max_range = gp('wall_max_range').value

        # ---- QoS profiles ----
        self.default_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        self.sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )

        # ---- Subscribers ----
        # Landmark observations: flat [id, range_m, bearing_rad, ...]. TODO: swap for your real msg.
        self.create_subscription(Float32MultiArray, gp('landmark_topic').value,
                                 self._on_measurement, self.sensor_qos)
        self.create_subscription(Twist, gp('cmd_vel_topic').value,
                                 self._on_control, self.default_qos)
        self.create_subscription(Odometry, gp('odom_topic').value,
                                 self._on_odom, self.sensor_qos)
        if gp('use_vo').value:
            self.create_subscription(Odometry, gp('vo_topic').value,
                             self._on_vo, self.sensor_qos)
        if gp('use_walls').value:
            cloud_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(PointCloud2, gp('cloud_topic').value, self._on_cloud, cloud_qos)
    
        self.create_subscription(Imu, gp('imu_topic').value,
                                 self._on_imu, self.sensor_qos)
        self.create_subscription(OccupancyGrid, gp('map_topic').value,
                                 self._on_map, self.latched_qos)
        # RViz "2D Pose Estimate" re-initialises the filter
        self.create_subscription(PoseWithCovarianceStamped, 'initialpose',
                                 self._on_initial_pose, self.default_qos)

        # ---- Publishers ----
        self.estimate_pub = self.create_publisher(PoseWithCovarianceStamped,
                                                  'localization/pose', self.default_qos)
        self.innov_pub = self.create_publisher(Float32MultiArray,
                                               'localization/err', self.default_qos)
        self.tf_broadcaster = TransformBroadcaster(self)

        # ---- Timer ----
        self.last_time = self.get_clock().now()
        self._last_vo = self.last_time
        self._last_wall = self.last_time
        self.create_timer(1.0 / self.update_rate, self._on_timer)

        self.get_logger().info(
            f'Filter node started: {len(landmarks)} landmarks, '
            f'use_imu={gp("use_imu").value}, tf_mode={self.tf_mode}')

    # ------------------------------------------------------------ callbacks
    def _on_measurement(self, msg: Float32MultiArray):
        """Convert [id, range, bearing, ...] into LandmarkObservations and update."""
        d = list(msg.data)
        obs = [LandmarkObservation(int(d[i]), float(d[i + 1]), float(d[i + 2]))
               for i in range(0, len(d) - 2, 3)]
        if not obs:
            return
        for res in self.filter.update(obs):
            out = Float32MultiArray()
            out.data = [float(res.id), float(res.err[0]), float(res.err[1]),
                        float(res.err_sq), 1.0 if res.accepted else 0.0]
            self.innov_pub.publish(out)
            if not res.accepted:
                self.get_logger().debug(f'landmark {res.id} rejected: {res.reason}')

    def _on_control(self, msg: Twist):
        """Store the latest commanded (v, w). Steering is derived from these in the timer."""
        self.latest_cmd = (msg.linear.x, msg.angular.z)

    def _on_odom(self, msg: Odometry):
        self.latest_speed = msg.twist.twist.linear.x
        p = msg.pose.pose
        cur = (p.position.x, p.position.y, quat_to_yaw(p.orientation))

        if self.vo_as_motion and self._prev_odom is not None:
            # camera motion between the two samples, in the previous camera frame
            dc = se2_mul(se2_inv(self._prev_odom), cur)
            # convert to base_link motion: base_delta = C * camera_delta * C^-1
            dx, dy, dth = se2_mul(se2_mul(self._cam_in_base, dc), self._cam_in_base_inv)
            if math.hypot(dx, dy) < 0.5 and abs(dth) < 0.5:        # skip tracking-loss jumps
                self.filter.add_vo_delta(dx, dy, dth, msg.pose.covariance)

        self._prev_odom = cur
        self.odom_pose = se2_mul(cur, self._cam_in_base_inv)

    def _on_vo(self, msg: Odometry):                               # only if use_vo is true
        now = self.get_clock().now()
        if (now - self._last_vo).nanoseconds < 0.2e9:
            return
        self._last_vo = now
        p = msg.pose.pose
        res = self.filter.update_vo(
            VOObservation(p.position.x, p.position.y, quat_to_yaw(p.orientation)))
        if not res.accepted:
            self.get_logger().debug(f'VO rejected: {res.reason}', throttle_duration_sec=2.0)
    
    def _on_cloud(self, msg: PointCloud2):
        now = self.get_clock().now()
        if (now - self._last_wall).nanoseconds * 1e-9 < self.wall_period:
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, msg.header.frame_id,
                                                rclpy.time.Time())
        except Exception as e:
            self.get_logger().warn(f'No TF {self.base_frame}<-{msg.header.frame_id}: {e}',
                                throttle_duration_sec=5.0)
            return
        self._last_wall = now

        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(-1, msg.point_step)
        buf = buf[::max(1, buf.shape[0] // 20000)]                 # ~20k points is plenty
        off = {f.name: f.offset for f in msg.fields}
        xyz = np.stack([np.ascontiguousarray(buf[:, off[k]:off[k] + 4]).view(np.float32).ravel()
                        for k in ('x', 'y', 'z')], axis=1)
        xyz = xyz[np.isfinite(xyz).all(axis=1)]

        q, t = tf.transform.rotation, tf.transform.translation
        R = np.array([[1 - 2*(q.y**2 + q.z**2), 2*(q.x*q.y - q.z*q.w), 2*(q.x*q.z + q.y*q.w)],
                    [2*(q.x*q.y + q.z*q.w), 1 - 2*(q.x**2 + q.z**2), 2*(q.y*q.z - q.x*q.w)],
                    [2*(q.x*q.z - q.y*q.w), 2*(q.y*q.z + q.x*q.w), 1 - 2*(q.x**2 + q.y**2)]])
        pb = xyz @ R.T + np.array([t.x, t.y, t.z])                 # points in base_link

        keep = ((pb[:, 2] > 0.05) & (pb[:, 2] < 0.6) &
                (np.hypot(pb[:, 0], pb[:, 1]) < self.wall_max_range))
        res = self.filter.update_walls(pb[keep, :2])

        out = Float32MultiArray()
        out.data = [-2.0, float(res.err[0]), float(res.err[1]), float(res.err_sq),
                    1.0 if res.accepted else 0.0]
        self.innov_pub.publish(out)
        if not res.accepted:
            self.get_logger().debug(f'walls rejected: {res.reason}', throttle_duration_sec=2.0)
            
    def _on_imu(self, msg: Imu):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        # TODO: confirm the sign on the car: turning LEFT must give positive angular_velocity.z
        self.filter.add_imu_sample(msg.angular_velocity.z, t)

    def _on_map(self, msg: OccupancyGrid):
        self.grid = msg
        self.get_logger().info(
            f'Occupancy grid received: {msg.info.width}x{msg.info.height} @ {msg.info.resolution} m')

    def _on_initial_pose(self, msg: PoseWithCovarianceStamped):
        p = msg.pose.pose
        # The sender's [x, y, yaw] covariance (Mission Control: how well the car is placed);
        # init_std when the message carries none (all zeros, e.g. some RViz versions) or a bad one.
        fallback = np.diag(np.square(self.filter.params['init_std']))
        cov = initial_cov_from_msg(msg.pose.covariance, fallback)
        self.filter.reset([p.position.x, p.position.y, quat_to_yaw(p.orientation)], cov)
        std = np.sqrt(np.diag(cov))
        self.get_logger().info(
            f'Filter re-initialised from initialpose: ({p.position.x:.2f}, {p.position.y:.2f}, '
            f'{math.degrees(quat_to_yaw(p.orientation)):.0f} deg), '
            f'std ({std[0]:.3f} m, {std[1]:.3f} m, {std[2]:.3f} rad)')

    def _on_timer(self):
        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds * 1e-9
        self.last_time = now

        if 0.0 < dt < 0.5:
            self.filter.predict(dt, self._build_control())
        self._publish_estimate()

    def _on_params(self, params):
        for p in params:
            if p.name == 'update_rate_hz' and p.value <= 0:
                return SetParametersResult(successful=False, reason='rate must be > 0')
            if p.name == 'wheelbase':
                if p.value <= 0:
                    return SetParametersResult(successful=False, reason='wheelbase must be > 0')
                self.wheelbase = p.value
                if hasattr(self, 'filter'):
                    self.filter.base.L = p.value
        return SetParametersResult(successful=True)

    # ------------------------------------------------------------ helpers
    def _build_control(self):
        """Speed from robot_odom (measured), steering angle from cmd_vel: delta = atan(L w / v)."""
        v_cmd, w_cmd = self.latest_cmd
        speed = self.latest_speed if self.latest_speed is not None else v_cmd
        if abs(v_cmd) > 0.05:
            steer = math.atan(self.wheelbase * w_cmd / v_cmd)
        else:
            steer = 0.0
        steer = max(-self.max_steer, min(self.max_steer, steer))
        return {'speed': speed, 'steer': steer}

    def grid_is_free(self, x, y):
        """True/False for free/occupied, None if unknown or outside the grid. Ignores grid yaw."""
        if self.grid is None:
            return None
        info = self.grid.info
        col = int((x - info.origin.position.x) / info.resolution)
        row = int((y - info.origin.position.y) / info.resolution)
        if not (0 <= col < info.width and 0 <= row < info.height):
            return None
        v = self.grid.data[row * info.width + col]
        if v < 0:
            return None
        return v < 50 ## From Kiran's README -> Unobserved is 50%

    # ------------------------------------------------------------ outputs
    def _publish_estimate(self):
        state, P = self.filter.estimate()
        x, y, th = state
        now = self.get_clock().now()
        stamp = now.to_msg()

        msg = PoseWithCovarianceStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.global_frame
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.orientation.z = math.sin(th / 2.0)
        msg.pose.pose.orientation.w = math.cos(th / 2.0)
        cov = [0.0] * 36
        cov[14] = 1e6    # z
        cov[21] = 1e6    # roll
        cov[28] = 1e6    # pitch
        cov[0], cov[1], cov[5] = P[0, 0], P[0, 1], P[0, 2]
        cov[6], cov[7], cov[11] = P[1, 0], P[1, 1], P[1, 2]
        cov[30], cov[31], cov[35] = P[2, 0], P[2, 1], P[2, 2]
        msg.pose.covariance = cov
        self.estimate_pub.publish(msg)

        if self.grid_is_free(x, y) is False:
            self.get_logger().warn('Estimate lies in an occupied grid cell',
                                   throttle_duration_sec=2.0)

        self._publish_tf(stamp, x, y, th)

    def _publish_tf(self, stamp, x, y, th):
        if self.tf_mode == 'none':
            return

        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.global_frame

        if self.tf_mode == 'map_to_base':
            t.child_frame_id = self.base_frame
            tx, ty, tth = x, y, th
        else:
            # map -> odom = T_map_base * inverse(T_odom_base), using the robot_odom pose
            if self.odom_pose is None:
                self.get_logger().warn('No robot_odom yet, cannot publish map->odom',
                                       throttle_duration_sec=5.0)
                return
            xo, yo, tho = self.odom_pose
            tth = th - tho
            c, s = math.cos(tth), math.sin(tth)
            tx = x - (c * xo - s * yo)
            ty = y - (s * xo + c * yo)
            t.child_frame_id = self.odom_frame

        t.transform.translation.x = float(tx)
        t.transform.translation.y = float(ty)
        t.transform.rotation.z = math.sin(tth / 2.0)
        t.transform.rotation.w = math.cos(tth / 2.0)
        self.tf_broadcaster.sendTransform(t)


def main(args=None):
    rclpy.init()
    node = EKFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
