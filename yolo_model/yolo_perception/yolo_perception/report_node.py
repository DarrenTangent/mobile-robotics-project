"""ROS 2 node: writes the judges' target file from the standee detections.

Subscribes
  perception/standee_detections  StandeeDetection (frame 'map', metres)
  mission/status                 MissionStatus, optional: sightings count only while RUNNING or STOPPING;
                                 a new run_id starts a fresh list; STOPPED / FINISHED writes at once
Writes
  <report_path>                  lines of `CLASS, x_cm, y_cm` in the judges' frame, best first, at most 12;
                                 rewritten every write_period_s while it changes, always whole (atomic)
Publishes
  perception/reported_targets    the targets selected for the file, in map-frame metres
Service
  perception/write_report        std_srvs/Trigger: write now; the message holds the lines written

The grouping, voting and coordinate change live in report.py (plain Python, unit tested).
"""
from __future__ import annotations

import os
import threading
from typing import List

import rclpy
from first_responder_interfaces.msg import ReportedTarget, ReportedTargets, StandeeDetection
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_srvs.srv import Trigger

from .report import Entry, NAME_TO_CLASS, ReportParams, TargetReport, write_atomic

try:
    from first_responder_interfaces.msg import MissionStatus
except ImportError:
    MissionStatus = None

CONTRACT_QOS = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
STATUS_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

PARAMS = {
    'report_path': '~/sar_report/targets.csv',
    'write_period_s': 5.0,
    'merge_radius_m': 0.5,
    'min_votes': 3,
    'unknown_as': '',
    'origin_x_m': 0.0,
    'origin_y_m': 0.0,
    'yaw_deg': 0.0,
    'flip_y': False,
    'court_x_cm': 638.0,
    'court_y_cm': 972.0,
    'court_margin_cm': 50.0,
    'detections_topic': 'perception/standee_detections',
    'mission_status_topic': 'mission/status',
}


class ReportNode(Node):
    def __init__(self, **node_kwargs):
        super().__init__('target_report', **node_kwargs)
        for name, default in PARAMS.items():
            self.declare_parameter(name, default)
        g = {name: self.get_parameter(name).value for name in PARAMS}
        self.path = os.path.expanduser(g['report_path'])
        self.report = TargetReport(ReportParams(
            merge_radius_m=g['merge_radius_m'], min_votes=g['min_votes'], unknown_as=g['unknown_as'],
            origin_x_m=g['origin_x_m'], origin_y_m=g['origin_y_m'], yaw_deg=g['yaw_deg'], flip_y=g['flip_y'],
            court_x_cm=g['court_x_cm'], court_y_cm=g['court_y_cm'], court_margin_cm=g['court_margin_cm']))
        self.lock = threading.Lock()
        self.run_id = None
        self.state = None            # None = no mission status seen: every sighting counts
        self.started_at = None       # capture times before the run are ineligible
        self.written = None          # text last written, to skip identical rewrites
        self.sightings = 0
        self.last_snapshot = None

        self.snapshot_publisher = self.create_publisher(
            ReportedTargets, 'perception/reported_targets', STATUS_QOS)
        self.create_subscription(StandeeDetection, g['detections_topic'], self.on_detection, CONTRACT_QOS)
        if g['mission_status_topic'] and MissionStatus is not None:
            self.create_subscription(MissionStatus, g['mission_status_topic'], self.on_status, STATUS_QOS)
        elif g['mission_status_topic']:
            self.get_logger().warn('MissionStatus is not in first_responder_interfaces: every sighting counts '
                                   'and the list never resets; restart this node before each run')
        self.create_service(Trigger, 'perception/write_report', self.on_trigger)
        self.create_timer(g['write_period_s'], lambda: self.write(force=False))
        self.publish_snapshot([])
        self.get_logger().info(f'Target report -> {self.path}')

    def counting(self) -> bool:
        return self.state is None or self.state in (MissionStatus.RUNNING, MissionStatus.STOPPING)

    def on_detection(self, msg: StandeeDetection) -> None:
        with self.lock:
            if msg.header.frame_id != 'map' or not self.counting():
                return
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if self.started_at is not None and t < self.started_at:
                return
            self.report.add(msg.x, msg.y, msg.target_class, t)
            self.sightings += 1

    def on_status(self, msg) -> None:
        finished = False
        with self.lock:
            if msg.run_id != self.run_id:
                if self.run_id is not None:
                    self.archive(self.run_id)
                    self.get_logger().info(f'New run {msg.run_id}: target list cleared')
                self.report.reset()
                self.sightings = 0
                self.written = None
                self.started_at = None
                self.run_id = msg.run_id
                self.publish_snapshot([])
            was = self.state
            self.state = msg.state
            if self.state == MissionStatus.RUNNING and self.started_at is None:
                stamp = msg.header.stamp
                self.started_at = stamp.sec + stamp.nanosec * 1e-9
            finished = msg.state in (MissionStatus.STOPPED, MissionStatus.FINISHED) and was != msg.state
        if finished:
            self.write(force=True)

    def archive(self, old_run) -> None:
        """Keep the previous run's file as targets.run<N>.csv, so a restart never mixes runs."""
        if os.path.exists(self.path):
            root, ext = os.path.splitext(self.path)
            os.replace(self.path, f'{root}.run{old_run}{ext or ".csv"}')

    def publish_snapshot(self, entries: List[Entry]) -> None:
        targets = [ReportedTarget(x=e.map_x, y=e.map_y, target_class=NAME_TO_CLASS[e.name])
                   for e in entries]
        snapshot = (self.run_id or 0, targets)
        if snapshot == self.last_snapshot:
            return
        message = ReportedTargets(run_id=snapshot[0], targets=targets)
        message.header.frame_id = 'map'
        message.header.stamp = self.get_clock().now().to_msg()
        self.snapshot_publisher.publish(message)
        self.last_snapshot = snapshot

    def write(self, force: bool) -> str:
        with self.lock:
            entries = self.report.entries()
            self.publish_snapshot(entries)
            text = ''.join(e.line() + '\n' for e in entries)
            if not force and (text == self.written or (not entries and self.written is None)):
                return text
            try:
                write_atomic(self.path, text)
            except OSError as e:
                self.get_logger().error(f'Could not write {self.path}: {e}')
                return text
            self.written = text
            summary = '; '.join(f'{e.line()} ({e.support} seen, {e.agreement:.0%} agree)' for e in entries)
            self.get_logger().info(f'{len(entries)} targets from {self.sightings} sightings -> {self.path}: '
                                   f'{summary or "none"}')
            return text

    def on_trigger(self, _req, res):
        text = self.write(force=True)
        res.success = os.path.exists(self.path)
        res.message = text.strip() or '(no targets yet)'
        return res


def main(args=None):
    rclpy.init(args=args)
    node = ReportNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.write(force=False)      # save unsaved changes; never blank the file on the way out
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
