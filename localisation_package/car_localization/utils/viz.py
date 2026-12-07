"""RViz visualisation helpers for an EKF.

Publishes (all in `frame_id`):
  * the pose estimate as an arrow
  * the 2-sigma position covariance as an ellipse
  * a trail of past estimates
  * optional landmarks and measurement rays
  * a PoseWithCovarianceStamped for RViz's built-in Pose display

The helper functions are plain functions that build messages. EkfViz wraps
them with publishers. The only EKF-specific assumption is where x, y and
theta sit in your state vector (`state_idx`).
"""

import math
from collections import deque
from typing import Iterable, Optional, Sequence

import numpy as np
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, PoseWithCovarianceStamped
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray
from rclpy.qos import QoSProfile, ReliabilityPolicy


# --------------------------------------------------------------------------
# Math helpers
# --------------------------------------------------------------------------
def yaw_to_quat(yaw: float):
    """Quaternion (x, y, z, w) for a rotation of `yaw` about z."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def cov_ellipse_points(P_xy, n_sigma: float = 2.0, n_points: int = 40) -> np.ndarray:
    """Points (n_points + 1, 2) on the n_sigma ellipse of a 2x2 covariance,
    centred on the origin. The last point repeats the first to close the loop."""
    P = np.asarray(P_xy, dtype=float)[:2, :2]
    P = 0.5 * (P + P.T)                       # enforce symmetry
    vals, vecs = np.linalg.eigh(P)
    vals = np.clip(vals, 0.0, None)           # guard against tiny negative eigenvalues
    t = np.linspace(0.0, 2.0 * np.pi, n_points + 1)
    circle = np.stack([np.cos(t), np.sin(t)])             # (2, n+1)
    scaled = (n_sigma * np.sqrt(vals))[:, None] * circle  # (2, n+1)
    return (vecs @ scaled).T                              # (n+1, 2)


# --------------------------------------------------------------------------
# Message builders
# --------------------------------------------------------------------------
def _base_marker(stamp, frame_id, ns, marker_id, marker_type, rgba) -> Marker:
    m = Marker()
    m.header.stamp = stamp
    m.header.frame_id = frame_id
    m.ns = ns
    m.id = marker_id
    m.type = marker_type
    m.action = Marker.ADD
    m.lifetime = Duration(sec=0)              # 0 = never expires, replaced by id
    m.pose.orientation.w = 1.0
    m.color = rgba
    return m


def make_pose_arrow(stamp, frame_id, x, y, theta,
                    rgba=ColorRGBA(r=0.0, g=0.3, b=1.0, a=1.0),
                    length=0.5, z=0.2, ns='ekf_pose', marker_id=0) -> Marker:
    m = _base_marker(stamp, frame_id, ns, marker_id, Marker.ARROW, rgba)
    m.points = [Point(x=float(x), y=float(y), z=z),
                Point(x=float(x + length * math.cos(theta)),
                      y=float(y + length * math.sin(theta)), z=z)]
    m.scale.x, m.scale.y, m.scale.z = 0.06, 0.15, 0.15   # shaft, head width, head length
    return m


def make_covariance_ellipse(stamp, frame_id, x, y, P_xy, n_sigma=2.0,
                            rgba=ColorRGBA(r=1.0, g=0.5, b=0.0, a=0.9),
                            z=0.05, ns='ekf_cov', marker_id=1) -> Marker:
    m = _base_marker(stamp, frame_id, ns, marker_id, Marker.LINE_STRIP, rgba)
    m.scale.x = 0.03                                      # line width
    pts = cov_ellipse_points(P_xy, n_sigma)
    m.points = [Point(x=float(x + px), y=float(y + py), z=z) for px, py in pts]
    return m


def make_trail_marker(stamp, frame_id, trail_xy: Iterable,
                      rgba=ColorRGBA(r=0.6, g=0.0, b=0.8, a=0.8),
                      z=0.02, ns='ekf_trail', marker_id=2) -> Marker:
    m = _base_marker(stamp, frame_id, ns, marker_id, Marker.LINE_STRIP, rgba)
    m.scale.x = 0.04
    m.points = [Point(x=float(px), y=float(py), z=z) for px, py in trail_xy]
    return m


def make_points_marker(stamp, frame_id, pts: Sequence, ns, marker_id,
                       rgba=ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0),
                       size=0.15, z=0.1) -> Marker:
    """Spheres at (x, y) points, e.g. landmarks or measured positions."""
    m = _base_marker(stamp, frame_id, ns, marker_id, Marker.SPHERE_LIST, rgba)
    m.scale.x = m.scale.y = m.scale.z = size
    m.points = [Point(x=float(p[0]), y=float(p[1]), z=z) for p in pts]
    return m


def make_measurement_lines(stamp, frame_id, robot_xy, targets: Sequence,
                           rgba=ColorRGBA(r=0.2, g=0.8, b=0.2, a=0.6),
                           z=0.1, ns='ekf_meas', marker_id=3) -> Marker:
    """Lines from the robot to each measured/associated point."""
    m = _base_marker(stamp, frame_id, ns, marker_id, Marker.LINE_LIST, rgba)
    m.scale.x = 0.015
    origin = Point(x=float(robot_xy[0]), y=float(robot_xy[1]), z=z)
    for t in targets:
        m.points.append(origin)
        m.points.append(Point(x=float(t[0]), y=float(t[1]), z=z))
    return m


def make_pose_with_covariance(stamp, frame_id, x, y, theta, P3) -> PoseWithCovarianceStamped:
    """P3 is the 3x3 covariance over (x, y, yaw). It is placed into the
    6x6 row-major layout ROS expects (x, y, z, roll, pitch, yaw)."""
    msg = PoseWithCovarianceStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.pose.pose.position.x = float(x)
    msg.pose.pose.position.y = float(y)
    qx, qy, qz, qw = yaw_to_quat(theta)
    msg.pose.pose.orientation.x = qx
    msg.pose.pose.orientation.y = qy
    msg.pose.pose.orientation.z = qz
    msg.pose.pose.orientation.w = qw

    cov = [0.0] * 36
    idx = (0, 1, 5)                            # x, y, yaw in the 6x6 matrix
    for i, a in enumerate(idx):
        for j, b in enumerate(idx):
            cov[a * 6 + b] = float(P3[i][j])
    msg.pose.covariance = cov
    return msg


# --------------------------------------------------------------------------
# Publisher wrapper
# --------------------------------------------------------------------------
class EkfViz:
    def __init__(self, node, frame_id: str = 'map', topic_prefix: str = 'ekf',
                 state_idx=(0, 1, 2), n_sigma: float = 2.0,
                 max_trail: int = 2000, min_trail_step: float = 0.05,
                 enabled: bool = True):
        """
        node:           the rclpy Node that owns the publishers
        state_idx:      indices of (x, y, theta) in your state vector
        n_sigma:        size of the covariance ellipse
        max_trail:      maximum number of trail points kept
        min_trail_step: metres the estimate must move before a trail point is added
        """
        self.node = node
        self.frame_id = frame_id
        self.idx = tuple(state_idx)
        self.n_sigma = n_sigma
        self.min_trail_step = min_trail_step
        self.enabled = enabled
        self.trail = deque(maxlen=max_trail)

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.marker_pub = node.create_publisher(MarkerArray, f'{topic_prefix}/markers', qos)
        self.pose_pub = node.create_publisher(PoseWithCovarianceStamped, f'{topic_prefix}/pose', qos)

    def reset_trail(self):
        self.trail.clear()

    def publish(self, state, P, stamp=None, landmarks: Optional[Sequence] = None,
                measurements: Optional[Sequence] = None):
        """
        state:        full EKF state vector
        P:            full EKF covariance matrix
        landmarks:    optional list of (x, y) map landmarks to draw
        measurements: optional list of (x, y) points (in frame_id) the robot
                      currently observes, drawn as rays from the robot
        """
        if not self.enabled:
            return

        state = np.asarray(state, dtype=float).ravel()
        P = np.asarray(P, dtype=float)
        ix, iy, ith = self.idx
        x, y, th = state[ix], state[iy], state[ith]
        ids = [ix, iy, ith]
        P3 = P[np.ix_(ids, ids)]

        # RViz rejects markers containing NaN/inf
        if not (np.isfinite([x, y, th]).all() and np.isfinite(P3).all()):
            self.node.get_logger().warn('EKF state or covariance not finite, skipping viz',
                                        throttle_duration_sec=2.0)
            return

        stamp = stamp if stamp is not None else self.node.get_clock().now().to_msg()

        # trail: only add a point when the estimate has moved enough
        if (not self.trail or
                math.hypot(x - self.trail[-1][0], y - self.trail[-1][1]) >= self.min_trail_step):
            self.trail.append((float(x), float(y)))

        arr = MarkerArray()
        arr.markers.append(make_pose_arrow(stamp, self.frame_id, x, y, th))
        arr.markers.append(make_covariance_ellipse(stamp, self.frame_id, x, y,
                                                   P3[:2, :2], self.n_sigma))
        arr.markers.append(make_trail_marker(stamp, self.frame_id, self.trail))
        if landmarks is not None:
            arr.markers.append(make_points_marker(stamp, self.frame_id, landmarks,
                                                  ns='ekf_landmarks', marker_id=4))
        if measurements is not None:
            arr.markers.append(make_measurement_lines(stamp, self.frame_id, (x, y), measurements))
        self.marker_pub.publish(arr)

        self.pose_pub.publish(make_pose_with_covariance(stamp, self.frame_id, x, y, th, P3))
