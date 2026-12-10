"""path_follower: Nav2 FollowPath action server that can drive reverse sections (Foxy).

Foxy's Regulated Pure Pursuit cannot reverse. With robot.yaml `reversing.planned`
the planner makes Reeds-Shepp routes and the behaviour tree sends FollowPath to
this node (`server_name`) instead of controller_server. controller_server still
runs: it hosts the local costmap that this node, BackUp and Foxglove use.

    path (map frame) -> follower.py -> cmd_vel_nav -> localisation_watchdog -> car

Collision check on the arc about to be driven: the local costmap (camera and
/map) for lethal cells; reversing, also the global costmap, where unknown space
stays unknown (Foxy's local costmap counts it as free), so the car never backs
into space nobody has seen.

A newer goal replaces the running one (the running one is aborted; Foxy's
behaviour tree ignores results of goals it has replaced). Publishes the
lookahead point on /lookahead_point, like RPP, for Foxglove.
"""

import json
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, Twist
from nav2_msgs.action import FollowPath
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from .follower import DONE, Follower, FollowerSettings, Grid, arc_blocked, footprint_samples


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class PathFollower(Node):
    def __init__(self):
        super().__init__("path_follower")
        defaults = FollowerSettings()
        p = {name: self.declare_parameter(name, default).value for name, default in (
            ("action_name", "follow_path_reversing"),
            ("cmd_topic", "cmd_vel_nav"),
            ("costmap_topic", "local_costmap/costmap"),
            ("global_costmap_topic", "global_costmap/costmap"),
            ("robot_base_frame", "base_link"),
            ("footprint", "[[0.285, 0.2], [0.285, -0.2], [-0.115, -0.2], [-0.115, 0.2]]"),
            ("rate", 20.0),
            ("transform_timeout", 0.5),
            *[(k, float(v)) for k, v in vars(defaults).items()],
        )}
        self.settings = FollowerSettings(**{k: float(p[k]) for k in vars(defaults)})
        self.follower = Follower(self.settings)
        self.lock = threading.Lock()
        self.active = None
        self.base = p["robot_base_frame"]
        self.period = 1.0 / p["rate"]
        self.tf_timeout = p["transform_timeout"]
        self.outline = footprint_samples(np.array(json.loads(p["footprint"]), dtype=float).ravel())
        self.grids = {}   # "local" / "global" -> (Grid, frame)

        group = ReentrantCallbackGroup()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.cmd_pub = self.create_publisher(Twist, p["cmd_topic"], 10)
        self.look_pub = self.create_publisher(PointStamped, "lookahead_point", 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for key, topic in (("local", p["costmap_topic"]), ("global", p["global_costmap_topic"])):
            self.create_subscription(OccupancyGrid, topic, lambda msg, k=key: self._on_costmap(k, msg), latched,
                                     callback_group=group)
        self.server = ActionServer(
            self, FollowPath, p["action_name"], execute_callback=self._execute,
            goal_callback=lambda _: GoalResponse.ACCEPT, cancel_callback=lambda _: CancelResponse.ACCEPT,
            handle_accepted_callback=self._accepted, callback_group=group)
        s = self.settings
        self.get_logger().info(
            f"following paths on '{p['action_name']}': forwards {s.forward_speed:g} m/s, "
            f"reverse {s.reverse_speed:g} m/s for at most {s.max_reverse_section:g} m in one go "
            f"(no rear camera: unknown space behind counts as blocked)")

    # ------------------------------------------------------------------ inputs
    def _on_costmap(self, key: str, msg: OccupancyGrid):
        info = msg.info
        data = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
        self.grids[key] = (Grid(data, info.origin.position.x, info.origin.position.y, info.resolution),
                           msg.header.frame_id)

    def _pose(self, frame: str):
        """(x, y, yaw) of the car in `frame`, or None."""
        try:
            t = self.tf_buffer.lookup_transform(frame, self.base, Time()).transform
        except Exception as e:  # noqa: BLE001 - any TF failure means "no pose yet"
            self.get_logger().warn(f"no transform {frame} -> {self.base}: {e}", throttle_duration_sec=2.0)
            return None
        return (t.translation.x, t.translation.y, yaw_of(t.rotation))

    def _blocked(self, kappa: float, distance: float, reverse: bool) -> bool:
        """Lethal in the local costmap; reversing, also lethal or UNKNOWN in the global one."""
        checks = [("local", False)] + ([("global", True)] if reverse else [])
        for key, unknown_blocks in checks:
            if key not in self.grids:
                if reverse:
                    return True   # no costmap yet: never reverse blind
                continue
            grid, frame = self.grids[key]
            pose = self._pose(frame)
            if pose is None:
                return True
            if arc_blocked(grid, pose, kappa, distance, self.outline, reverse, unknown_blocks):
                return True
        return False

    # ------------------------------------------------------------------ action
    def _accepted(self, goal_handle):
        with self.lock:
            self.active = goal_handle   # a running goal sees this and gives way
        goal_handle.execute()

    def _stop(self):
        self.cmd_pub.publish(Twist())

    def _finish(self, goal_handle, how: str):
        with self.lock:
            mine = self.active is goal_handle
            if mine:
                self.follower.reset()
                self.active = None
        if mine:
            self._stop()
        getattr(goal_handle, how)()
        return FollowPath.Result()

    def _execute(self, goal_handle):
        path = goal_handle.request.path
        frame = path.header.frame_id or "map"
        points = [(ps.pose.position.x, ps.pose.position.y, yaw_of(ps.pose.orientation)) for ps in path.poses]
        now = self.get_clock().now().nanoseconds * 1e-9
        with self.lock:
            if self.active is not goal_handle:
                goal_handle.abort()
                return FollowPath.Result()
            error = self.follower.set_path(points, now)
        if error:
            self.get_logger().error(f"refusing the path: {error}")
            return self._finish(goal_handle, "abort")

        lost_since = None
        while rclpy.ok():
            with self.lock:
                replaced = self.active is not goal_handle
            if replaced:
                goal_handle.abort()   # the behaviour tree has moved on to the newer goal
                return FollowPath.Result()
            if goal_handle.is_cancel_requested:
                return self._finish(goal_handle, "canceled")
            now = self.get_clock().now().nanoseconds * 1e-9
            pose = self._pose(frame)
            if pose is None:
                self._stop()
                lost_since = lost_since or now
                if now - lost_since > self.tf_timeout * 4:
                    self.get_logger().error("no robot pose: giving up on the path")
                    return self._finish(goal_handle, "abort")
                time.sleep(self.period)
                continue
            lost_since = None
            with self.lock:
                if self.active is not goal_handle:
                    continue
                cmd = self.follower.step(now, pose, self._blocked)
            if cmd.status == DONE:
                self.get_logger().info("goal reached")
                return self._finish(goal_handle, "succeed")
            if cmd.failed:
                self.get_logger().warn(f"stopping: {cmd.status}")
                return self._finish(goal_handle, "abort")
            twist = Twist()
            twist.linear.x, twist.angular.z = float(cmd.v), float(cmd.w)
            self.cmd_pub.publish(twist)
            if cmd.target is not None:
                pt = PointStamped()
                pt.header.frame_id = frame
                pt.header.stamp = self.get_clock().now().to_msg()
                pt.point.x, pt.point.y = float(cmd.target[0]), float(cmd.target[1])
                self.look_pub.publish(pt)
            feedback = FollowPath.Feedback()
            feedback.distance_to_goal = float(cmd.remaining)
            feedback.speed = float(cmd.v)
            goal_handle.publish_feedback(feedback)
            time.sleep(self.period)
        return self._finish(goal_handle, "abort")


def main(args=None):
    rclpy.init(args=args)
    node = PathFollower()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node._stop()
        node.destroy_node()
        if rclpy.ok():  # Foxy has no rclpy.try_shutdown
            rclpy.shutdown()
