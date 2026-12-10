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
Phase 1 node: record the premap grid while the robot is driven by hand.

Recording starts on ``mapping/premap_start`` and ends, with a save, on
``mapping/premap_stop`` (the Mission Controller calls both; see
``premap_session.py`` for the rules).  Each start begins a fresh grid with
odom as it is then.  ``autostart`` records from launch instead, for use
without the Mission Controller.

Subscribes
    ``ros.cloud_topic`` (sensor_msgs/PointCloud2, sensor-data QoS): the ZED
    2i point cloud.
Uses TF
    ``ros.odom_frame`` <- the cloud's frame, at the cloud's time stamp.  TF
    is received by a small helper node spun in its own thread, so the TF
    buffer stays current while a cloud is being processed (on one thread,
    TF messages waited behind cloud processing and the buffer fell up to
    0.7 s behind on the Jetson).  A cloud often arrives before its TF, so
    clouds wait in a short queue and are retried every 50 ms; one older than
    ``ros.tf_max_age_s`` is dropped.
Publishes
    ``mapping/premap_grid`` (nav_msgs/OccupancyGrid, reliable, transient
    local, depth 1): a live preview of the grid in ``ros.premap_frame`` for
    RViz or Foxglove, at most ``preview_rate_hz`` times a second and only when new
    frames came in.  Cells: 100 occupied, 0 free, -1 unknown.
    TF ``ros.odom_frame`` -> ``ros.premap_frame`` on ``/tf_static``: the
    grid frame, which is odom with the heading correction (see
    ``premap.py``).  It is sent at start (identity) and again whenever the
    correction changes.  Static, so it holds at every time stamp and a
    cloud can be drawn in the grid frame at its own stamp; the cost is that
    RViz draws older clouds with the latest correction.  The grid frame is
    not called ``map`` because the ZED publishes its own ``map`` frame.
Provides
    ``mapping/premap_start`` (std_srvs/Trigger): start recording a fresh
    grid.  Refused while recording, or when no cloud arrived in the last
    second.
    ``mapping/premap_stop`` (std_srvs/Trigger): stop recording and write
    ``<output_dir>/raw_grid.npz``; the reply message names the file.
    Refused while not recording; a failed save keeps recording.
    ``mapping/save_premap`` (std_srvs/Trigger): writes
    ``<output_dir>/raw_grid.npz``, with ``ros.premap_frame`` as its frame,
    without stopping.
    The node also saves on Ctrl+C when recording with at least one frame.
ROS parameters
    ``mapping_config``: path to mapping.yaml (default: the installed one).
    ``output_dir``:     folder for raw_grid.npz (default ``~/premap``).
    ``preview_rate_hz``: preview publish rate (default 1.0; 0 turns it off).
    ``autostart``:      record from launch, without premap_start (default false).

All mapping work is done by ``mapping_package.premap.PremapRecorder``; this
file only moves data between ROS and it.  Only APIs present in both Foxy
and Humble are used.
"""

from __future__ import annotations

import array
from collections import deque
import math
import os
from pathlib import Path
import sys
import threading
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from mapping_package.cloud_msg import xyz_from_cloud_fields
from mapping_package.config import load_mapping_config
from mapping_package.errors import MappingError
from mapping_package.geometry import quaternion_from_yaw, Rigid2D
from mapping_package.heading import EVENT_LOCKED, EVENT_UNLOCKED
from mapping_package.premap import PremapRecorder
from mapping_package.premap_session import PremapSession
from nav_msgs.msg import OccupancyGrid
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

RAW_GRID_NAME = 'raw_grid.npz'
RETRY_PERIOD_S = 0.05      # how often waiting clouds are retried
MAX_WAITING = 6            # clouds kept while their TF is missing (~0.6 s at 10 Hz)


class PremapBuilder(Node):
    """Feeds each point cloud and its TF pose to a PremapRecorder."""

    def __init__(self) -> None:
        """
        Load mapping.yaml, make the recorder, and set up ROS.

        Inputs:  ROS parameters ``mapping_config``, ``output_dir``,
                 ``preview_rate_hz`` and ``autostart``.
        Outputs: none.
        Errors:  ConfigError (a MappingError) for a bad mapping.yaml; main()
                 logs it and exits.
        """
        super().__init__('premap_builder')
        default_config = os.path.join(
            get_package_share_directory('mapping_package'), 'config', 'mapping.yaml')
        config_path = self.declare_parameter('mapping_config', default_config).value
        output_dir = self.declare_parameter('output_dir', '~/premap').value
        preview_rate_hz = float(self.declare_parameter('preview_rate_hz', 1.0).value)
        # A launch argument may arrive as the text 'false', which bool() takes as True.
        autostart = str(self.declare_parameter('autostart', False).value).lower() == 'true'

        self._config = load_mapping_config(config_path)
        self._ros = self._config.ros
        self._recorder = PremapRecorder(self._config)
        self._output = Path(os.path.expanduser(str(output_dir))) / RAW_GRID_NAME
        self._waiting: deque = deque()
        self._skipped_tf = 0
        self._skipped_queue = 0
        self._skipped_bad = 0
        self._previewed_frames = -1
        self._proc_times: list = []
        self._published_correction = None
        self._session = PremapSession(self._ros.cloud_topic)
        if autostart:
            # No cloud check: the camera may still be starting.
            self._session.recording = True

        # TF on its own node and thread (see module note).
        self._tf_buffer = tf2_ros.Buffer()
        # use_global_arguments=False: launch's ``-r __node:=premap_builder``
        # would otherwise rename this helper too, giving two nodes one name.
        self._tf_node = rclpy.create_node('premap_builder_tf', use_global_arguments=False)
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self._tf_node)
        self._tf_executor = SingleThreadedExecutor()
        self._tf_executor.add_node(self._tf_node)
        self._tf_thread = threading.Thread(target=self._tf_executor.spin, daemon=True)
        self._tf_thread.start()
        self._static_tf = tf2_ros.StaticTransformBroadcaster(self)
        self._publish_correction()
        self.create_subscription(
            PointCloud2, self._ros.cloud_topic, self._on_cloud, qos_profile_sensor_data)
        self.create_service(Trigger, 'mapping/save_premap', self._on_save)
        self.create_service(Trigger, 'mapping/premap_start', self._on_premap_start)
        self.create_service(Trigger, 'mapping/premap_stop', self._on_premap_stop)
        self.create_timer(RETRY_PERIOD_S, self._process_waiting)
        self.create_timer(self._ros.status_period_s, self._log_status)
        self._preview_pub = None
        if preview_rate_hz > 0.0:
            latched = QoSProfile(
                depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
            self._preview_pub = self.create_publisher(
                OccupancyGrid, 'mapping/premap_grid', latched)
            self.create_timer(1.0 / preview_rate_hz, self._publish_preview)

        self.get_logger().info(
            f'premap_builder: config {config_path}, cloud {self._ros.cloud_topic}, '
            f'grid frame {self._ros.premap_frame} (from {self._ros.odom_frame}), '
            f'output {self._output}, '
            f'preview {preview_rate_hz} Hz, '
            + ('recording from launch (autostart)' if autostart
               else 'waiting for mapping/premap_start'))

    def _on_cloud(self, msg: PointCloud2) -> None:
        """Queue a new cloud and try to integrate the queue now."""
        self._session.cloud_seen(time.monotonic())
        if not self._session.recording:
            return
        self._waiting.append(msg)
        while len(self._waiting) > MAX_WAITING:
            self._waiting.popleft()
            self._skipped_queue += 1
        self._process_waiting()

    def _process_waiting(self) -> None:
        """
        Integrate waiting clouds, oldest first, while their TF is available.

        Inputs:  none (uses the queue).
        Outputs: none.  A cloud whose TF is missing stays queued until it is
                 older than ``ros.tf_max_age_s``, then it is dropped and
                 counted.  Never raises.
        """
        max_age = Duration(seconds=self._ros.tf_max_age_s)
        while self._waiting:
            msg = self._waiting[0]
            stamp = Time.from_msg(msg.header.stamp)
            try:
                tf = self._tf_buffer.lookup_transform(
                    self._ros.odom_frame, msg.header.frame_id, stamp)
            except tf2_ros.TransformException as exc:
                if self.get_clock().now() - stamp <= max_age:
                    return                      # TF may still arrive; retry later
                self._waiting.popleft()
                self._skipped_tf += 1
                self.get_logger().warn(f'no TF for cloud: {exc}', throttle_duration_sec=5.0)
                continue
            self._waiting.popleft()
            start = time.perf_counter()
            self._integrate(msg, tf)
            self._proc_times.append(time.perf_counter() - start)

    def _integrate(self, msg: PointCloud2, tf) -> None:
        """
        Read one cloud and add it to the grid.

        Inputs:  the PointCloud2 and its geometry_msgs/TransformStamped
                 (odom <- cloud frame).
        Outputs: none.  A malformed message is logged and counted, not raised.
        """
        t, q = tf.transform.translation, tf.transform.rotation
        try:
            xyz = xyz_from_cloud_fields(
                msg.data, width=msg.width, height=msg.height,
                point_step=msg.point_step, row_step=msg.row_step,
                fields=[(f.name, f.offset, f.datatype, f.count) for f in msg.fields],
                is_bigendian=msg.is_bigendian)
            stats = self._recorder.add_frame(xyz, (t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
        except ValueError as exc:
            self._skipped_bad += 1
            self.get_logger().error(f'bad cloud skipped: {exc}', throttle_duration_sec=5.0)
            return
        if stats.heading_event:
            self._log_heading_event(stats)
        if stats.correction != self._published_correction:
            self._publish_correction()

    def _log_heading_event(self, stats) -> None:
        """Log one line when the heading correction locks, unlocks or recovers."""
        frame = self._recorder.totals().frames
        axis = self._recorder.axis_deg
        if stats.heading_event == EVENT_LOCKED:
            text = f'court axis set: {axis:.1f} deg in {self._ros.premap_frame}'
        elif stats.heading_event == EVENT_UNLOCKED:
            text = 'court axis dropped (no frame matched it), searching again'
        else:
            text = f'heading error past the window turned out: {stats.turn_deg:+.1f} deg'
        self.get_logger().info(f'{text} (frame {frame}, contrast {stats.contrast:.2f})')

    def _publish_correction(self) -> None:
        """
        Send the TF odom -> premap frame for the current correction.

        Inputs:  none (uses the recorder's running correction, odom to grid).
        Outputs: none.  The TF is the pose of the grid frame in odom, the
                 inverse of the correction.
        """
        x, y, yaw = self._recorder.correction()
        pose = Rigid2D.from_yaw(yaw, x, y).inverse()
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = self._ros.odom_frame
        tf.child_frame_id = self._ros.premap_frame
        tf.transform.translation.x = float(pose.tx)
        tf.transform.translation.y = float(pose.ty)
        qx, qy, qz, qw = quaternion_from_yaw(pose.yaw)
        tf.transform.rotation.x = qx
        tf.transform.rotation.y = qy
        tf.transform.rotation.z = qz
        tf.transform.rotation.w = qw
        self._static_tf.sendTransform(tf)
        self._published_correction = (x, y, yaw)

    def _publish_preview(self) -> None:
        """
        Publish the grid as an OccupancyGrid if new frames came in.

        Inputs:  none.
        Outputs: none.  The message is in ``ros.premap_frame`` with its origin
                 at the grid's lower left corner, so RViz draws it in place.
        """
        frames = self._recorder.totals().frames
        if frames == self._previewed_frames:
            return
        self._previewed_frames = frames
        grid = self._recorder.grid
        msg = OccupancyGrid()
        msg.header.frame_id = self._ros.premap_frame
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = float(grid.resolution_m)
        msg.info.width = grid.size
        msg.info.height = grid.size
        msg.info.origin.position.x = float(grid.origin_xy[0])
        msg.info.origin.position.y = float(grid.origin_xy[1])
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', self._recorder.occupancy().tobytes())
        self._preview_pub.publish(msg)

    def _on_premap_start(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        """Service handler: start recording a fresh grid (premap_session rules)."""
        response.success, response.message = self._session.start(time.monotonic())
        if response.success:
            self._reset()
            self.get_logger().info(f'premap started: {response.message}')
        else:
            self.get_logger().warn(f'premap start refused: {response.message}')
        return response

    def _on_premap_stop(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        """Service handler: stop recording and save (premap_session rules)."""
        response.success, response.message = self._session.stop(
            self.frames_recorded(), self.save)
        if response.success:
            self._waiting.clear()
            self.get_logger().info(f'premap stopped: {response.message}')
        else:
            self.get_logger().warn(f'premap stop refused: {response.message}')
        return response

    def _reset(self) -> None:
        """Begin a fresh grid and counts, and send the identity correction."""
        self._recorder = PremapRecorder(self._config)
        self._waiting.clear()
        self._skipped_tf = 0
        self._skipped_queue = 0
        self._skipped_bad = 0
        self._previewed_frames = -1
        self._proc_times = []
        self._publish_correction()

    def recording(self) -> bool:
        """Return whether premap recording is on."""
        return self._session.recording

    def _on_save(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        """Service handler: save raw_grid.npz and report the outcome."""
        response.success, response.message = self.save()
        return response

    def save(self) -> tuple[bool, str]:
        """
        Write raw_grid.npz.

        Inputs:  none.
        Outputs: (success, message) for the service reply and the log.
        """
        totals = self._recorder.totals()
        try:
            self._recorder.save(self._output, frame_id=self._ros.premap_frame)
        except MappingError as exc:
            self.get_logger().error(str(exc))
            return False, exc.short()
        message = f'saved {self._output} ({totals.frames} frames, {totals.n_occupied} occupied)'
        self.get_logger().info(message)
        return True, message

    def frames_recorded(self) -> int:
        """Return how many frames went into the grid."""
        return self._recorder.totals().frames

    def _log_status(self) -> None:
        """
        Log one status line with the running counts.

        Processing time is per integrated cloud (reading plus grid update)
        since the previous status line: mean and maximum in ms.  The heading
        part gives the frames turned so far, the running correction (odom to
        grid: x, y in metres, yaw in degrees) and the court axis in the grid
        frame once it is set.
        """
        if not self._session.recording:
            self.get_logger().info(
                f'idle, waiting for mapping/premap_start; last grid had '
                f'{self.frames_recorded()} frames')
            return
        totals = self._recorder.totals()
        times, self._proc_times = self._proc_times, []
        if times:
            timing = f'{1000 * sum(times) / len(times):.0f}/{1000 * max(times):.0f} ms'
        else:
            timing = 'n/a'
        x, y, yaw = totals.correction
        axis = 'not set' if totals.axis_deg is None else f'{totals.axis_deg:.1f} deg'
        self.get_logger().info(
            f'frames {totals.frames}, occupied cells {totals.n_occupied}, '
            f'process mean/max {timing}, skipped: no TF {self._skipped_tf}, '
            f'queue full {self._skipped_queue}, bad {self._skipped_bad}, '
            f'waiting {len(self._waiting)}; heading: turned {totals.n_turned}/{totals.frames}, '
            f'correction {x:+.2f} m {y:+.2f} m {math.degrees(yaw):+.2f} deg, axis {axis}')

    def stop_tf(self) -> None:
        """Stop the TF thread and destroy its helper node."""
        self._tf_executor.shutdown()
        self._tf_thread.join(timeout=1.0)
        self._tf_node.destroy_node()


def main(args: list[str] | None = None) -> int:
    """
    Run the node until Ctrl+C, then save if recording with any frames.

    Inputs:  command-line arguments for rclpy.
    Outputs: exit code, 0 on success, 1 for a bad config or a failed save.
    """
    rclpy.init(args=args)
    try:
        node = PremapBuilder()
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
        # Never overwrite an earlier file with an empty grid; after
        # premap_stop the grid is already saved.
        if node.recording() and node.frames_recorded() > 0:
            ok, _ = node.save()
            code = 0 if ok else 1
        elif node.recording():
            node.get_logger().warn('no frames recorded, nothing saved')
        node.stop_tf()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
