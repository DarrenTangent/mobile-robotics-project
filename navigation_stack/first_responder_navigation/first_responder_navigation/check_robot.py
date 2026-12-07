"""Pre-flight check on the car: is everything navigation needs actually there?

    ros2 run first_responder_navigation check_robot [--robot-config robot.yaml] [--seconds 5]

Reads the topic and frame names from robot.yaml (the same file the launch uses),
listens for a few seconds, and prints one line per check: OK, WARN or FAIL, with
what to change. Runs on Foxy (Python 3.8) and Humble. Nothing is sent to the car.
"""

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import PointCloud2

from .params import load_yaml

MAX_XY_STD, MAX_YAW_STD = 0.15, 0.20  # localisation_watchdog defaults (nav2_params.yaml)


class Probe:
    """Counts messages on one topic and keeps the last one."""

    def __init__(self, node: Node, topic: str, msg_type, qos):
        self.topic, self.count, self.last, self.first_at = topic, 0, None, None
        node.create_subscription(msg_type, topic, self._cb, qos)

    def _cb(self, msg):
        self.count += 1
        self.last = msg
        self.first_at = self.first_at or time.monotonic()

    def rate(self, now: float) -> float:
        if self.count < 2 or self.first_at is None:
            return 0.0
        return (self.count - 1) / max(now - self.first_at, 1e-6)


class Report:
    def __init__(self):
        self.lines: List[str] = []
        self.fails = 0
        self.warns = 0

    def add(self, level: str, what: str, detail: str = "") -> None:
        self.fails += level == "FAIL"
        self.warns += level == "WARN"
        self.lines.append(f"[{level:4s}] {what}" + (f"\n         {detail}" if detail else ""))


def topic_types(node: Node) -> Dict[str, List[str]]:
    return {name: types for name, types in node.get_topic_names_and_types()}


def resolve(node: Node, topic: str) -> str:
    if topic.startswith("/"):
        return topic
    ns = node.get_namespace().rstrip("/")
    return f"{ns}/{topic}"


def similar(types: Dict[str, List[str]], type_name: str) -> str:
    hits = [t for t, ts in types.items() if type_name in ts]
    return ", ".join(sorted(hits)[:6]) if hits else "none"


def std_from_cov(cov) -> tuple:
    return math.sqrt(max(cov[0], cov[7], 0.0)), math.sqrt(max(cov[35], 0.0))


def main(argv=None) -> int:
    rclpy.init(args=argv)
    args_in = remove_ros_args(argv if argv is not None else sys.argv)[1:]
    p = argparse.ArgumentParser(prog="check_robot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot-config", help="robot.yaml to check against (default: the installed one)")
    p.add_argument("--seconds", type=float, default=5.0, help="how long to listen")
    a = p.parse_args(args_in)

    if a.robot_config:
        cfg_path = Path(a.robot_config)
    else:
        from ament_index_python.packages import get_package_share_directory
        cfg_path = Path(get_package_share_directory("first_responder_navigation")) / "config" / "robot.yaml"
    robot = load_yaml(cfg_path)
    topics, frames = robot["topics"], robot["frames"]

    node = Node("check_robot")
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    probes = {
        "map": Probe(node, topics["map"], OccupancyGrid, latched),
        "pose": Probe(node, topics["pose"], PoseWithCovarianceStamped, 10),
        "odom": Probe(node, topics["odom"], Odometry, qos_profile_sensor_data),
        "cloud": Probe(node, topics["pointcloud"], PointCloud2, qos_profile_sensor_data),
    }
    from tf2_ros import Buffer, TransformListener
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)

    print(f"checking against {cfg_path} for {a.seconds:.0f} s ...")
    end = time.monotonic() + a.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    now = time.monotonic()
    types = topic_types(node)
    r = Report()

    # ------------------------------------------------------------------ ROS itself
    import os
    distro = os.environ.get("ROS_DISTRO", "?")
    r.add("OK" if distro in ("foxy", "humble") else "WARN", f"ROS_DISTRO = {distro}",
          "" if distro in ("foxy", "humble") else "navigation supports foxy and humble")
    domain = os.environ.get("ROS_DOMAIN_ID", "")
    r.add("OK", f"ROS_DOMAIN_ID = {domain or '(unset, 0)'}",
          "every terminal (camera, mapping, driver, navigation) must use the same value")

    # ------------------------------------------------------------------ inputs
    needs = [
        ("map", "nav_msgs/msg/OccupancyGrid", "Mapping's map (topics.map)"),
        ("pose", "geometry_msgs/msg/PoseWithCovarianceStamped", "Localisation pose (topics.pose)"),
        ("odom", "nav_msgs/msg/Odometry", "odometry (topics.odom)"),
        ("cloud", "sensor_msgs/msg/PointCloud2", "camera point cloud (topics.pointcloud)"),
    ]
    for key, type_name, label in needs:
        pr = probes[key]
        name = resolve(node, pr.topic)
        if pr.count == 0:
            seen = name in types
            r.add("FAIL", f"{label}: no message on {name}",
                  ("topic exists but nothing arrived (QoS or the publisher is idle)" if seen else
                   "topic does not exist") + f"; {type_name.split('/')[-1]} topics seen: {similar(types, type_name)}")
            continue
        rate = pr.rate(now)
        detail = f"{pr.count} msgs" + (f", {rate:.1f} Hz" if rate else "")
        frame = getattr(pr.last, "header", None) and pr.last.header.frame_id
        r.add("OK", f"{label}: {name}", f"{detail}, frame '{frame}'")
        if key == "map":
            i = pr.last.info
            r.add("OK" if frame == frames["map"] else "FAIL", f"map frame '{frame}' vs frames.map '{frames['map']}'")
            r.add("OK", f"map grid {i.width} x {i.height} at {i.resolution:.3f} m",
                  f"origin ({i.origin.position.x:.2f}, {i.origin.position.y:.2f})")
        if key == "pose":
            xy, yaw = std_from_cov(list(pr.last.pose.covariance))
            ok = xy <= MAX_XY_STD and yaw <= MAX_YAW_STD
            r.add("OK" if ok else "FAIL", f"pose confidence: xy std {xy:.3f} m, yaw std {yaw:.3f} rad",
                  "" if ok else f"the watchdog stops the car above {MAX_XY_STD} m / {MAX_YAW_STD} rad "
                                "(max_xy_std / max_yaw_std in nav2_params.yaml)")
            if frame != frames["map"]:
                r.add("FAIL", f"pose frame '{frame}' must be '{frames['map']}'")
        if key in ("pose", "cloud") and rate and rate < 1.0:
            r.add("FAIL", f"{label} at {rate:.1f} Hz", "the watchdog stops the car if it is older than 1 s")

    # ------------------------------------------------------------------ TF
    def tf_ok(target: str, source: str) -> Optional[str]:
        try:
            tf_buffer.lookup_transform(target, source, Time())
            return None
        except Exception as e:  # noqa: BLE001
            return str(e).splitlines()[0]

    for target, source in ((frames["map"], frames["odom"]), (frames["odom"], frames["base_link"]),
                           (frames["map"], frames["base_link"])):
        err = tf_ok(target, source)
        r.add("OK" if err is None else "FAIL", f"TF {target} -> {source}", err or "")
    if probes["cloud"].count:
        cf = probes["cloud"].last.header.frame_id
        err = tf_ok(frames["base_link"], cf)
        r.add("OK" if err is None else "FAIL", f"TF {frames['base_link']} -> {cf} (camera, for the stop box)", err or "")
    if any("FAIL" in line and "TF" in line for line in r.lines):
        r.add("WARN", "frames TF knows about", tf_buffer.all_frames_as_string().strip().replace("\n", "; ")[:400]
              or "none")

    # ------------------------------------------------------------------ outputs and partners
    cmd = resolve(node, topics["cmd_vel_out"])
    subs = node.count_subscribers(cmd)
    r.add("OK" if subs else "FAIL", f"car driver listening on {cmd}: {subs} subscriber(s)",
          "" if subs else "start car_control (car_control.launch.py), or change topics.cmd_vel_out")
    manual = resolve(node, "mission/manual_control")
    pubs = node.count_publishers(manual)
    r.add("OK" if pubs else "WARN", f"{manual}: {pubs} publisher(s)",
          "" if pubs else "car_control follows cmd_vel when this is silent for 1 s: fine without mission_control")
    for topic, who in (("exploration/viewpoints", "Mapping"), ("perception/exit_clue", "Perception")):
        n = node.count_publishers(resolve(node, topic))
        r.add("OK" if n else "WARN", f"{resolve(node, topic)}: {n} publisher(s) ({who})",
              "" if n else "optional tonight: mock_mission takes --goals instead")
    nav_up = node.count_publishers(resolve(node, "cmd_vel_nav"))
    r.add("OK", f"navigation running: {'yes' if nav_up else 'no'}",
          "" if nav_up else "start it with: ros2 launch first_responder_navigation navigation.launch.py")

    try:
        import numpy
        r.add("OK", f"numpy {numpy.__version__}, Python {sys.version.split()[0]}")
    except ImportError:
        r.add("FAIL", "numpy missing", "apt install python3-numpy")

    print("\n".join(r.lines))
    print(f"\n{r.fails} FAIL, {r.warns} WARN")
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    return 1 if r.fails else 0


if __name__ == "__main__":
    sys.exit(main())
