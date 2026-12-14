#!/usr/bin/env python3
# Copyright 2026 Kiran
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Run node: publish the viewpoints the Mission Controller drives to.

**Fixed list (default).**  ``viewpoints_file`` (default the installed
``config/viewpoints.yaml``) is read once at startup and published once on
``exploration/viewpoints``; the list never changes during the run, even
when ``live_map`` updates ``/map``.  The node does not subscribe to
``/map`` in this mode.  A bad file stops the node with an error.

**Planned from /map** (``viewpoints_file:=''``).  Each new ``/map`` is
queued; at most ``ros.update_rate_hz`` times a second the newest queued map
is checked.  A map is only replanned when its obstacles changed: one
appeared or went, or one moved or resized by more than
``candidates.replan_shift_m`` since the last plan.  A replan keeps every
earlier pose that still sees a face, and the result is published only when
the set of poses changed.  A map with no obstacles publishes an empty
array, which clears the set.  When planning fails (``CoverageError``), the
error is logged and the last published set stays.

Subscribes
    ``/map`` (nav_msgs/OccupancyGrid, reliable, transient local, depth 1),
    in ``ros.map_frame``, only when planning from /map.
Publishes
    ``exploration/viewpoints`` (geometry_msgs/PoseArray, reliable, transient
    local, depth 1), in ``ros.map_frame``.  Each pose is a stopping position
    of ``base_link`` and the camera heading as a yaw quaternion; the array
    is the full snapshot.
ROS parameters
    ``viewpoints_file``: fixed list (default: the installed viewpoints.yaml);
                         empty plans from /map instead.
    ``mapping_config``:  mapping.yaml (default: the installed one).
    ``arena_config``:    arena.yaml (default: the installed one).
"""

from __future__ import annotations

import os
import sys
import time

from ament_index_python.packages import get_package_share_directory
from ament_index_python.packages import PackageNotFoundError
from geometry_msgs.msg import Pose, PoseArray
from mapping_package.config import load_arena_config, load_mapping_config
from mapping_package.errors import MappingError
from mapping_package.geometry import quaternion_from_yaw
from mapping_package.viewpoints import (
    court_size, find_obstacles, load_static_viewpoints, MapGrid, obstacles_changed,
    plan_for_arena)
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

VIEWPOINTS_TOPIC = 'exploration/viewpoints'


def _default_config(name: str) -> str:
    try:
        share = get_package_share_directory('mapping_package')
    except PackageNotFoundError:
        return ''
    return os.path.join(share, 'config', name)


class ViewpointNode(Node):
    """Publishes the fixed viewpoint list, or plans from /map, on exploration/viewpoints."""

    def __init__(self) -> None:
        """Load the configs and set up ROS; publish the fixed list, or wait for /map."""
        super().__init__('viewpoints')
        mapping_path = self.declare_parameter(
            'mapping_config', _default_config('mapping.yaml')).value
        arena_path = self.declare_parameter(
            'arena_config', _default_config('arena.yaml')).value
        static_path = self.declare_parameter(
            'viewpoints_file', _default_config('viewpoints.yaml')).value
        self._config = load_mapping_config(mapping_path)
        self._arena = load_arena_config(arena_path)
        self._ros = self._config.ros
        self._pending: OccupancyGrid | None = None
        self._maps = 0
        self._published: tuple | None = None
        self._planned_obstacles: list | None = None
        self._skipped = 0
        self._last_summary = 'no map yet'
        self._last_error = ''

        latched = QoSProfile(
            depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self._pub = self.create_publisher(PoseArray, VIEWPOINTS_TOPIC, latched)
        self._static = bool(static_path)
        if self._static:
            poses = load_static_viewpoints(static_path, court_size(self._arena))
            self._publish(poses)
            self._last_summary = f'{len(poses)} fixed viewpoints from {static_path}'
            self.create_timer(self._ros.status_period_s, self._log_status)
            self.get_logger().info(
                f'published {self._last_summary} on {VIEWPOINTS_TOPIC} in '
                f'{self._ros.map_frame}; they stay fixed for the run (/map is not used)')
            return
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_timer(1.0 / self._ros.update_rate_hz, self._plan)
        self.create_timer(self._ros.status_period_s, self._log_status)
        self.get_logger().info(
            f'viewpoints: waiting for /map, publishing {VIEWPOINTS_TOPIC} in '
            f'{self._ros.map_frame}, at most {self._ros.update_rate_hz:g} plans/s')

    def _on_map(self, msg: OccupancyGrid) -> None:
        if msg.header.frame_id and msg.header.frame_id != self._ros.map_frame:
            self.get_logger().error(
                f'/map is in {msg.header.frame_id!r}, expected {self._ros.map_frame!r}; ignored',
                throttle_duration_sec=5.0)
            return
        self._pending = msg

    def _plan(self) -> None:
        """Plan the newest queued map, publish if the poses changed (never raises)."""
        msg, self._pending = self._pending, None
        if msg is None:
            return
        self._maps += 1
        q = msg.info.origin.orientation
        if abs(q.x) + abs(q.y) + abs(q.z) > 1e-6:
            self.get_logger().warn('/map origin is rotated; the rotation is ignored',
                                   throttle_duration_sec=30.0)
        start = time.perf_counter()
        origin = (msg.info.origin.position.x, msg.info.origin.position.y)
        try:
            values = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
            grid = MapGrid(values, float(msg.info.resolution), origin, court_size(self._arena))
            obstacles = find_obstacles(grid, self._config.landmarks.min_obstacle_area_m2,
                                       self._config.landmarks.wall_exclusion_band_m)
            if self._planned_obstacles is not None and not obstacles_changed(
                    self._planned_obstacles, obstacles, self._config.candidates.replan_shift_m):
                self._skipped += 1
                return
            plan = plan_for_arena(
                values, float(msg.info.resolution), origin, self._arena, self._config,
                keep=self._published or ())
        except (MappingError, ValueError) as exc:
            text = exc.short() if isinstance(exc, MappingError) else str(exc)
            if text != self._last_error:
                self._last_error = text
                self.get_logger().error(f'viewpoints not updated: {exc}')
            return
        self._last_error = ''
        self._planned_obstacles = plan.obstacles
        elapsed = time.perf_counter() - start
        poses = tuple((vp.x, vp.y, vp.yaw) for vp in plan.viewpoints)
        self._last_summary = f'{plan.summary()}, planned in {1000 * elapsed:.0f} ms'
        if poses == self._published:
            return
        self._publish(poses)
        self.get_logger().info(f'published {self._last_summary}')

    def _publish(self, poses: tuple) -> None:
        out = PoseArray()
        out.header.frame_id = self._ros.map_frame
        out.header.stamp = self.get_clock().now().to_msg()
        for x, y, yaw in poses:
            pose = Pose()
            pose.position.x, pose.position.y = float(x), float(y)
            qx, qy, qz, qw = quaternion_from_yaw(yaw)
            pose.orientation.x, pose.orientation.y = qx, qy
            pose.orientation.z, pose.orientation.w = qz, qw
            out.poses.append(pose)
        self._pub.publish(out)
        self._published = poses

    def _log_status(self) -> None:
        if self._static:
            self.get_logger().info(f'fixed list: {self._last_summary}')
            return
        if self._maps == 0:
            self.get_logger().info('waiting for /map (is live_map running?)')
            return
        published = 'none yet' if self._published is None else str(len(self._published))
        self.get_logger().info(
            f'maps {self._maps} ({self._skipped} without obstacle changes, not replanned), '
            f'last plan: {self._last_summary}; published {published}')


def main(args: list[str] | None = None) -> int:
    """Run the node until Ctrl+C."""
    rclpy.init(args=args)
    try:
        node = ViewpointNode()
    except MappingError as exc:
        print(exc, file=sys.stderr)
        rclpy.shutdown()
        return 1
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
