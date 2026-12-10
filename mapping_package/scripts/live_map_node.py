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
Run node: republish the prior map as ``/map``, corrected live by the camera.

The node waits for the prior map on ``/prior_map`` (nav2_map_server started
by ``prior_map.launch.py``), publishes it as ``/map`` straight away, so
Navigation has a map before the car moves, and starts a
``mapping_package.live_map.LiveMap`` from it.  Then every point cloud is put
in ``ros.map_frame`` with TF (the pose from Localisation) and added; every
``live_map.publish_period_s`` the obstacles are refitted and ``/map`` is
published again if it changed.  See ``live_map.py`` for what can change
(obstacles moved, resized, dropped or added; the walls and everything outside
the court never).  A new ``/prior_map`` message starts again from it.

Subscribes
    ``/prior_map`` (nav_msgs/OccupancyGrid, reliable, transient local).
    ``ros.cloud_topic`` (sensor_msgs/PointCloud2, sensor-data QoS).
Uses TF
    ``ros.map_frame`` <- the cloud's frame, at the cloud's stamp.  Clouds
    wait up to ``ros.tf_max_age_s`` for their TF, as in premap_builder.
Publishes
    ``/map`` (nav_msgs/OccupancyGrid, reliable, transient local, depth 1),
    in ``ros.map_frame``: 100 occupied, 0 free, -1 unknown.
Provides
    ``mapping/save_live_map`` (std_srvs/Trigger): writes ``live_map.pgm``,
    ``live_map.yaml`` and ``live_map_report.yaml`` into ``output_dir``.  The
    node also saves on Ctrl+C.
ROS parameters
    ``mapping_config``: mapping.yaml (default: the installed one).
    ``arena_config``:   arena.yaml (default: the installed one).
    ``output_dir``:     folder for the saved files (default ``~/live_map``).
    ``update``:         correct the map from the camera (default true); false
                        relays the prior map unchanged.
"""

from __future__ import annotations

import array
from collections import deque
import os
from pathlib import Path
import sys
import threading
import time

from ament_index_python.packages import get_package_share_directory
from mapping_package.cloud_msg import xyz_from_cloud_fields
from mapping_package.config import load_arena_config, load_mapping_config
from mapping_package.errors import MappingError
from mapping_package.io_utils import save_yaml
from mapping_package.live_map import LiveMap, MOVED
from mapping_package.prior_map import PriorMap, save_prior_map
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSDurabilityPolicy, QoSProfile
from rclpy.qos import QoSReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_srvs.srv import Trigger
import tf2_ros

RETRY_PERIOD_S = 0.05      # how often waiting clouds are retried
MAX_WAITING = 6            # clouds kept while their TF is missing


class LiveMapNode(Node):
    """Feeds each cloud and its map-frame pose to a LiveMap and publishes /map."""

    def __init__(self) -> None:
        """Load the configs and set up ROS; the map starts when /prior_map arrives."""
        super().__init__('live_map')
        share = os.path.join(get_package_share_directory('mapping_package'), 'config')
        mapping_path = self.declare_parameter(
            'mapping_config', os.path.join(share, 'mapping.yaml')).value
        arena_path = self.declare_parameter(
            'arena_config', os.path.join(share, 'arena.yaml')).value
        output_dir = self.declare_parameter('output_dir', '~/live_map').value
        self._update = str(self.declare_parameter('update', True).value).lower() == 'true'

        self._config = load_mapping_config(mapping_path)
        self._arena = load_arena_config(arena_path)
        self._ros = self._config.ros
        self._live: LiveMap | None = None
        self._output = Path(os.path.expanduser(str(output_dir)))
        self._waiting: deque = deque()
        self._skipped_tf = 0
        self._skipped_bad = 0
        self._proc_times: list = []
        self._last_published = None
        self._last_summary = ''

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_node = rclpy.create_node('live_map_tf', use_global_arguments=False)
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self._tf_node)
        self._tf_executor = SingleThreadedExecutor()
        self._tf_executor.add_node(self._tf_node)
        self._tf_thread = threading.Thread(target=self._tf_executor.spin, daemon=True)
        self._tf_thread.start()

        latched = QoSProfile(
            depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self._map_pub = self.create_publisher(OccupancyGrid, '/map', latched)
        self.create_subscription(OccupancyGrid, '/prior_map', self._on_prior, latched)
        if self._update:
            self.create_subscription(
                PointCloud2, self._ros.cloud_topic, self._on_cloud, qos_profile_sensor_data)
            self.create_timer(RETRY_PERIOD_S, self._process_waiting)
            self.create_timer(self._config.live_map.publish_period_s, self._refresh)
        self.create_service(Trigger, 'mapping/save_live_map', self._on_save)
        self.create_timer(self._ros.status_period_s, self._log_status)
        self.get_logger().info(
            'live_map: waiting for /prior_map, '
            + (f'updating from {self._ros.cloud_topic} in {self._ros.map_frame}'
               if self._update else 'not updating (update:=false)')
            + f', output {self._output}')

    # ------------------------------------------------------------ input

    def _on_prior(self, msg: OccupancyGrid) -> None:
        """Start the live map from a new prior map and publish it."""
        if msg.header.frame_id and msg.header.frame_id != self._ros.map_frame:
            self.get_logger().error(
                f'/prior_map is in {msg.header.frame_id!r}, expected {self._ros.map_frame!r}; '
                'ignored')
            return
        values = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        prior = PriorMap(values=values, resolution_m=float(msg.info.resolution),
                         origin_xy=(msg.info.origin.position.x, msg.info.origin.position.y))
        self._live = LiveMap(prior, self._arena, self._config)
        self._last_published = None
        self._waiting.clear()
        self._publish()
        self.get_logger().info(
            f'prior map received ({msg.info.width} x {msg.info.height} cells), '
            f'{len(self._live.boxes)} obstacles found in it')

    def _on_cloud(self, msg: PointCloud2) -> None:
        if self._live is None:
            return
        self._waiting.append(msg)
        while len(self._waiting) > MAX_WAITING:
            self._waiting.popleft()
        self._process_waiting()

    def _process_waiting(self) -> None:
        """Integrate waiting clouds whose TF is available; drop ones too old (never raises)."""
        max_age = Duration(seconds=self._ros.tf_max_age_s)
        while self._waiting:
            msg = self._waiting[0]
            stamp = Time.from_msg(msg.header.stamp)
            try:
                tf = self._tf_buffer.lookup_transform(
                    self._ros.map_frame, msg.header.frame_id, stamp)
            except tf2_ros.TransformException as exc:
                if self.get_clock().now() - stamp <= max_age:
                    return
                self._waiting.popleft()
                self._skipped_tf += 1
                self.get_logger().warn(f'no TF for cloud: {exc}', throttle_duration_sec=5.0)
                continue
            self._waiting.popleft()
            start = time.perf_counter()
            t, q = tf.transform.translation, tf.transform.rotation
            try:
                xyz = xyz_from_cloud_fields(
                    msg.data, width=msg.width, height=msg.height,
                    point_step=msg.point_step, row_step=msg.row_step,
                    fields=[(f.name, f.offset, f.datatype, f.count) for f in msg.fields],
                    is_bigendian=msg.is_bigendian)
                self._live.add_frame(xyz, (t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
            except ValueError as exc:
                self._skipped_bad += 1
                self.get_logger().error(f'bad cloud skipped: {exc}', throttle_duration_sec=5.0)
                continue
            self._proc_times.append(time.perf_counter() - start)

    # ------------------------------------------------------------ map

    def _refresh(self) -> None:
        """Refit the boxes, publish /map if it changed, and log what changed."""
        if self._live is None or self._live.frames == 0:
            return
        self._live.update()
        self._publish()
        summary = self._live.summary().split(', ', 1)[1]
        if summary != self._last_summary:
            self._last_summary = summary
            changes = [f"{b['label']} {b['status']}"
                       + (f" {b['shift_m']:.2f} m {b['turn_deg']:+.0f} deg size {b['size_m']}"
                          if b['status'] == MOVED else '')
                       for b in self._live.report()['boxes'] if b['status'] != 'unseen']
            self.get_logger().info(f'map changed: {summary}; ' + ', '.join(changes))

    def _publish(self) -> None:
        prior = self._live.prior_map()
        values = prior.values
        data = values.tobytes()
        if data == self._last_published:
            return
        self._last_published = data
        msg = OccupancyGrid()
        msg.header.frame_id = self._ros.map_frame
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = float(prior.resolution_m)
        msg.info.width = values.shape[1]
        msg.info.height = values.shape[0]
        msg.info.origin.position.x = float(prior.origin_xy[0])
        msg.info.origin.position.y = float(prior.origin_xy[1])
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', data)
        self._map_pub.publish(msg)

    def _on_save(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        response.success, response.message = self.save()
        return response

    def save(self) -> tuple[bool, str]:
        """Write the live map and the change report into output_dir."""
        if self._live is None:
            return False, 'no prior map received yet'
        try:
            self._output.mkdir(parents=True, exist_ok=True)
            save_prior_map(self._live.prior_map(), self._output, name='live_map')
            save_yaml(self._output / 'live_map_report.yaml', self._live.report())
        except (MappingError, OSError) as exc:
            self.get_logger().error(f'save failed: {exc}')
            return False, str(exc)
        message = f'saved live map to {self._output} ({self._live.summary()})'
        self.get_logger().info(message)
        return True, message

    def _log_status(self) -> None:
        if self._live is None:
            self.get_logger().info('waiting for /prior_map (is prior_map.launch.py running?)')
            return
        times, self._proc_times = self._proc_times, []
        timing = (f'{1000 * sum(times) / len(times):.0f}/{1000 * max(times):.0f} ms'
                  if times else 'n/a')
        self.get_logger().info(
            f'{self._live.summary()}; process mean/max {timing}, '
            f'skipped: no TF {self._skipped_tf}, bad {self._skipped_bad}')

    def frames(self) -> int:
        """Return how many clouds went into the live map."""
        return 0 if self._live is None else self._live.frames

    def update(self) -> None:
        """Refit the obstacles now."""
        if self._live is not None:
            self._live.update()

    def stop_tf(self) -> None:
        """Stop the TF thread and destroy its helper node."""
        self._tf_executor.shutdown()
        self._tf_thread.join(timeout=1.0)
        self._tf_node.destroy_node()


def main(args: list[str] | None = None) -> int:
    """Run the node until Ctrl+C, then save the live map if any frame came in."""
    rclpy.init(args=args)
    try:
        node = LiveMapNode()
    except MappingError as exc:
        print(exc, file=sys.stderr)
        rclpy.shutdown()
        return 1
    code = 0
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.frames() > 0:
            node.update()
            ok, _ = node.save()
            code = 0 if ok else 1
        node.stop_tf()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
