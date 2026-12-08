"""Supervised calibration runs: drives the car at each speed in `speeds`, records
odometry, and appends the measured points to math_model-format CSVs.

    ros2 run vehicle_calibration calibrate --ros-args --params-file config/calibration.yaml
    ros2 run vehicle_calibration calibrate --ros-args --params-file config/calibration.yaml -p test:=turn

Before each run it waits for Enter, so a person can place the car and clear
the area. Keep a hand on the transmitter's kill switch: this node trusts
odometry and has no obstacle sensing.
"""

from __future__ import annotations

import math
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.task import Future

from .analysis import Run, Settings, analyse, append_points, write_run

PARAMS = (
    ("test", "straight"),                 # straight | turn
    ("speeds", [0.3, 0.6, 0.9]),          # m/s: one run per speed
    ("cmd_topic", "cmd_vel"),             # TBD: what the car driver listens to
    ("odom_topic", "odom"),               # TBD: e.g. ZED visual odometry
    ("speed_source", "twist"),            # twist | position (if the odometry twist is empty)
    ("output_dir", "~/calibration"),
    ("control_rate", 20.0),
    ("preroll_s", 1.0),
    ("max_distance", 5.0),
    ("brake_margin", 1.5),
    ("cruise_s", 1.0),
    ("plateau_tol", 0.03),
    ("max_accel_s", 6.0),
    ("full_lock_curvature", 5.0),
    ("turn_direction", "left"),
    ("turn_duration", 12.0),
    ("max_offset", 3.0),
    ("odom_timeout", 0.3),
    ("stop_timeout", 5.0),
    ("time_interval", 0.25),
    ("speed_interval", 0.2),
    ("stop_speed", 0.03),
    ("smooth_s", 0.10),
    ("turn_settle_s", 1.5),
)


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y ** 2 + q.z ** 2))


class CalibrationRunner(Node):
    def __init__(self):
        super().__init__("calibration_runner")
        self.p = {k: self.declare_parameter(k, d).value for k, d in PARAMS}
        if self.p["test"] not in ("straight", "turn"):
            raise ValueError("test must be 'straight' or 'turn'")
        self.out_dir = Path(self.p["output_dir"]).expanduser()
        self.pub = self.create_publisher(Twist, self.p["cmd_topic"], 10)
        self.create_subscription(Odometry, self.p["odom_topic"], self._on_odom, qos_profile_sensor_data)
        self.create_timer(1.0 / self.p["control_rate"], self._tick)
        if self.p["speed_source"] not in ("twist", "position"):
            raise ValueError("speed_source must be 'twist' or 'position'")
        self.odom = None            # (time, x, y, yaw, v)
        self.history = deque()      # recent (time, x, y) for position-derived speed
        self.active = False
        self.future: Future | None = None

    # ------------------------------------------------------------------ public
    def start(self, speed: float) -> Future:
        self.speed = float(speed)
        self.samples, self.live, self.cmd = [], [], (0.0, 0.0)
        self.phase, self.phase_t0 = "wait_odom", self._now()
        self.t0 = None
        self.start_xy = None
        self.abort_reason = None
        self.future = Future()
        self.active = True
        return self.future

    def stop_car(self):
        for _ in range(5):
            self.pub.publish(Twist())
            time.sleep(0.02)

    # ------------------------------------------------------------------ internals
    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, msg: Odometry):
        now = self._now()
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = yaw_of(q)
        self.history.append((now, p.x, p.y))
        while self.history and now - self.history[0][0] > 0.2:
            self.history.popleft()
        if self.p["speed_source"] == "twist":
            v, v_log = msg.twist.twist.linear.x, msg.twist.twist.linear.x
        else:  # forward speed over the last 0.2 s; the log gets NaN so analysis differentiates positions
            t_old, x_old, y_old = self.history[0]
            dt = now - t_old
            v = ((p.x - x_old) * math.cos(yaw) + (p.y - y_old) * math.sin(yaw)) / dt if dt > 0.05 else 0.0
            v_log = float("nan")
        self.odom = (now, p.x, p.y, yaw, v)
        if self.active and self.t0 is not None:
            self.samples.append((now - self.t0, p.x, p.y, yaw, v_log, *self.cmd, self.phase))
            self.live.append((now - self.t0, v))

    def _set_phase(self, name: str):
        self.phase, self.phase_t0 = name, self._now()
        self.get_logger().info(f"phase: {name}")

    def _send(self, v: float, w: float = 0.0):
        self.cmd = (v, w)
        msg = Twist()
        msg.linear.x, msg.angular.z = float(v), float(w)
        self.pub.publish(msg)

    def _abort(self, reason: str):
        self.abort_reason = reason
        self.get_logger().error(f"ABORT: {reason}")
        self._send(0.0)
        self._set_phase("brake")

    def _recent_speeds(self, window: float):
        now = self.live[-1][0] if self.live else 0.0
        return [v for t, v in self.live if t >= now - window]

    def _tick(self):
        if not self.active:
            return
        now, p = self._now(), self.p
        in_phase = now - self.phase_t0
        fresh = self.odom is not None and now - self.odom[0] < p["odom_timeout"]

        if self.phase == "wait_odom":
            if fresh:
                self.t0, self.start_xy = now, self.odom[1:3]
                self._set_phase("preroll")
            elif in_phase > 3.0:
                self.get_logger().error(f"no odometry on {p['odom_topic']}")
                self._finish(save=False)
            return
        if not fresh and self.phase not in ("done",):
            if self.phase != "brake":
                self._abort("odometry stopped")
            else:
                self._send(0.0)
                if in_phase > p["stop_timeout"]:
                    self._finish()
            return

        _, x, y, _, v = self.odom
        travelled = math.hypot(x - self.start_xy[0], y - self.start_xy[1])

        if self.phase == "preroll":
            self._send(0.0)
            if abs(v) > 0.1:
                self._abort("car moving before the run started")
            elif in_phase >= p["preroll_s"]:
                self._set_phase("accel" if p["test"] == "straight" else "turn")
        elif self.phase in ("accel", "cruise"):
            self._send(self.speed)
            if travelled >= p["max_distance"] - p["brake_margin"]:
                self.get_logger().warn("brake distance reached")
                self._set_phase("brake")
            elif self.phase == "accel":
                recent = self._recent_speeds(0.5)
                steady = (in_phase > 1.0 and len(recent) > 3 and max(recent) - min(recent) < p["plateau_tol"])
                if steady or in_phase > p["max_accel_s"]:
                    self._set_phase("cruise")
            elif in_phase >= p["cruise_s"]:
                self._set_phase("brake")
        elif self.phase == "turn":
            sign = 1.0 if p["turn_direction"] == "left" else -1.0
            self._send(self.speed, sign * self.speed * p["full_lock_curvature"])
            if travelled > p["max_offset"]:
                self._abort(f"car is {travelled:.1f} m from the start: is it steering?")
            elif in_phase >= p["turn_duration"]:
                self._set_phase("brake")
        elif self.phase == "brake":
            self._send(0.0)
            stopped = [abs(s) < p["stop_speed"] for s in self._recent_speeds(0.5)]
            if (stopped and all(stopped) and in_phase > 0.5) or in_phase > p["stop_timeout"]:
                self._finish()

    def _finish(self, save: bool = True):
        self._send(0.0)
        self.active = False
        self.phase = "done"
        result = {}
        if save and len(self.samples) > 10:
            result = self._save()
        self.future.set_result(result)

    def _save(self) -> dict:
        a = np.array([s[:7] for s in self.samples], dtype=float)
        phases = [s[7] for s in self.samples]
        tag = f"v{self.speed:.2f}"
        meta = {"recorded": datetime.now().isoformat(timespec="seconds")}
        if self.abort_reason:
            meta["aborted"] = self.abort_reason.replace(" ", "_")
        run = Run(self.p["test"], self.speed, a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], phases, meta)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw = self.out_dir / "runs" / f"{stamp}_{self.p['test']}_{tag}.csv"
        write_run(raw, run, a[:, 5], a[:, 6])
        self.get_logger().info(f"raw run saved: {raw}")
        if self.abort_reason:
            self.get_logger().warn("run aborted: points NOT added (raw file kept for inspection)")
            return {}
        s = Settings(**{k: self.p[k] for k in ("time_interval", "speed_interval", "stop_speed",
                                               "smooth_s", "turn_settle_s")})
        points, summary = analyse(run, s)
        for name, rows in points.items():
            if rows:
                path = append_points(self.out_dir, name, rows, source=f"{stamp}_{tag}")
                self.get_logger().info(f"{len(rows):2d} points -> {path}")
        for k, v in summary.items():
            (self.get_logger().warn if k == "warning" else self.get_logger().info)(f"{k}: {v}")
        return summary


def main(args=None):
    rclpy.init(args=args)
    node = CalibrationRunner()
    speeds = list(node.p["speeds"])
    try:
        for i, speed in enumerate(speeds, 1):
            answer = input(f"\n[{i}/{len(speeds)}] {node.p['test']} run at {speed} m/s. Place the car, "
                           "clear the area, hand on the kill switch. Enter = go, s = skip, q = quit: ")
            if answer.strip().lower() == "q":
                break
            if answer.strip().lower() == "s":
                continue
            rclpy.spin_until_future_complete(node, node.start(speed))
        print(f"\nDone. Points are in {node.out_dir}; copy them to math_model/data or pass --csv.")
    except KeyboardInterrupt:
        print("\nInterrupted: stopping the car.")
    finally:
        node.active = False
        node.stop_car()
        node.destroy_node()
        if rclpy.ok():  # Foxy has no rclpy.try_shutdown
            rclpy.shutdown()
