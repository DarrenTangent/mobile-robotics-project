"""Mock Mission Controller: send navigation the same requests mission_control does.

Uses the real interfaces (navigation/estimate_travel_time, navigate_to_pose,
localization/pose, exploration/viewpoints), so it tests the navigation stack on the
car without the rest of the mission. Runs on Foxy (Python 3.8) and Humble.

    mock_mission estimate                 time from the car to every viewpoint
    mock_mission tour                     best order to visit all viewpoints, and its time
    mock_mission go X Y YAW               drive to one pose, compare estimate with actual
    mock_mission run                      greedy loop like mission_control: go to the
                                          quickest unvisited viewpoint, repeat

Goals come from exploration/viewpoints unless --goals "x,y,yaw x,y,yaw ..." is given.
The start is the localization/pose unless --start x,y,yaw is given (estimate/tour only).
Namespace: append  --ros-args -r __ns:=/robot
"""

import argparse
import csv
import math
import sys
import time
from typing import List, Optional, Tuple

import rclpy
from builtin_interfaces.msg import Duration
from first_responder_interfaces.srv import EstimateTravelTime
from geometry_msgs.msg import PoseArray, PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Path
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.utilities import remove_ros_args

from .plan_follow import FollowStats
from .tour import best_order

STATUS = {0: "NOT_READY", 1: "OK", 2: "UNREACHABLE", 3: "INVALID_REQUEST"}
MISSION_TIMEOUT = 1.0  # mission_control gives each round of estimates one second


def pose_xyyaw(p: PoseStamped) -> Tuple[float, float, float]:
    q = p.pose.orientation
    return p.pose.position.x, p.pose.position.y, math.atan2(2 * (q.w * q.z + q.x * q.y),
                                                            1 - 2 * (q.y * q.y + q.z * q.z))


def make_pose(x: float, y: float, yaw: float) -> PoseStamped:
    p = PoseStamped()
    p.header.frame_id = "map"
    p.pose.position.x, p.pose.position.y = float(x), float(y)
    p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return p


def parse_pose(text: str) -> PoseStamped:
    x, y, yaw = (float(v) for v in text.split(","))
    return make_pose(x, y, yaw)


def fmt(p: PoseStamped) -> str:
    x, y, yaw = pose_xyyaw(p)
    return f"({x:6.2f}, {y:6.2f}, {math.degrees(yaw):5.0f} deg)"


def seconds(d: Duration) -> float:
    return d.sec + d.nanosec / 1e9


class MockMission(Node):
    def __init__(self):
        super().__init__("mock_mission")
        self.pose: Optional[PoseStamped] = None
        self.viewpoints: List[PoseStamped] = []
        self.create_subscription(PoseWithCovarianceStamped, "localization/pose", self._on_pose, 10)
        self.create_subscription(PoseArray, "exploration/viewpoints", self._on_viewpoints,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.cost = self.create_client(EstimateTravelTime, "navigation/estimate_travel_time")
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.follow: Optional[FollowStats] = None   # set while a goal is being driven
        self.create_subscription(Path, "plan", self._on_plan, 10)

    def _on_pose(self, msg: PoseWithCovarianceStamped) -> None:
        self.pose = PoseStamped(header=msg.header, pose=msg.pose.pose)
        if self.follow is not None:
            self.follow.on_pose(msg.pose.pose.position.x, msg.pose.pose.position.y)

    def _on_plan(self, msg: Path) -> None:
        if self.follow is not None:
            self.follow.on_plan([(p.pose.position.x, p.pose.position.y) for p in msg.poses])

    def _on_viewpoints(self, msg: PoseArray) -> None:
        if msg.header.frame_id == "map":
            self.viewpoints = [PoseStamped(header=msg.header, pose=p) for p in msg.poses]

    # ------------------------------------------------------------------ waiting helpers
    def wait_for(self, what: str, ready, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while rclpy.ok() and not ready() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
        if not ready():
            print(f"!! no {what} after {timeout:.0f} s")
        return ready()

    def start_pose(self, given: Optional[str]) -> Optional[PoseStamped]:
        if given:
            return parse_pose(given)
        if self.wait_for("localization/pose", lambda: self.pose is not None, 5.0):
            return self.pose
        return None

    def goals(self, given: Optional[str]) -> List[PoseStamped]:
        if given:
            return [parse_pose(t) for t in given.split()]
        self.wait_for("exploration/viewpoints", lambda: bool(self.viewpoints), 5.0)
        return list(self.viewpoints)

    # ------------------------------------------------------------------ estimates
    def estimate_many(self, pairs: List[Tuple[PoseStamped, PoseStamped]], timeout: float):
        """Ask for all pairs at once (as mission_control does). Returns, per pair,
        (status name, seconds or None, reply latency or None)."""
        if not self.cost.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("navigation/estimate_travel_time is not available")
        sent = time.monotonic()
        futures = [self.cost.call_async(EstimateTravelTime.Request(start=s, goal=g)) for s, g in pairs]
        answered_at = [None] * len(futures)
        end = sent + timeout
        while rclpy.ok() and None in answered_at and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.005)
            now = time.monotonic()
            for i, f in enumerate(futures):
                if answered_at[i] is None and f.done():
                    answered_at[i] = now
        out = []
        for f, at in zip(futures, answered_at):
            if not f.done() or f.result() is None:
                out.append(("NO_REPLY", None, None))
                continue
            r = f.result()
            secs = seconds(r.travel_time) if r.status == EstimateTravelTime.Response.OK else None
            out.append((STATUS.get(r.status, str(r.status)), secs, at - sent))
        return out

    # ------------------------------------------------------------------ driving
    def drive(self, goal: PoseStamped, cancel_after: float = 0.0) -> Tuple[bool, float]:
        """NavigateToPose; returns (succeeded, wall seconds). Ctrl-C cancels the goal, and so does
        `cancel_after` > 0 seconds after the goal was accepted (wheels test on blocks)."""
        if not self.nav.wait_for_server(timeout_sec=5.0):
            raise RuntimeError("navigate_to_pose action server is not available")
        goal.header.stamp = self.get_clock().now().to_msg()
        last_print = [0.0]

        def feedback(msg):
            fb = msg.feedback
            if time.monotonic() - last_print[0] > 1.0:
                last_print[0] = time.monotonic()
                left = getattr(fb, "distance_remaining", float("nan"))
                print(f"   ... {left:5.2f} m left, recoveries {getattr(fb, 'number_of_recoveries', '?')}")

        self.follow = FollowStats()
        t0 = time.monotonic()
        send = self.nav.send_goal_async(NavigateToPose.Goal(pose=goal), feedback_callback=feedback)
        rclpy.spin_until_future_complete(self, send)
        handle = send.result()
        if handle is None or not handle.accepted:
            print("!! goal rejected")
            return False, 0.0
        result = handle.get_result_async()
        print(f"   goal accepted{f', cancelling after {cancel_after:.0f} s' if cancel_after > 0 else ''}", flush=True)
        try:
            if cancel_after > 0:
                rclpy.spin_until_future_complete(self, result, timeout_sec=cancel_after)
                if not result.done():
                    print("   time up: cancelling goal", flush=True)
                    cancel = handle.cancel_goal_async()
                    rclpy.spin_until_future_complete(self, cancel, timeout_sec=3.0)
                    return False, time.monotonic() - t0
            else:
                rclpy.spin_until_future_complete(self, result)
        except KeyboardInterrupt:
            print("\n!! cancelling goal")
            cancel = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancel, timeout_sec=3.0)
            raise
        status = result.result().status if result.result() else -1
        return status == 4, time.monotonic() - t0  # 4 = GoalStatus.STATUS_SUCCEEDED


# ---------------------------------------------------------------------- commands
def cmd_estimate(node: MockMission, a) -> int:
    start, goals = node.start_pose(a.start), node.goals(a.goals)
    if start is None or not goals:
        return 1
    rows = node.estimate_many([(start, g) for g in goals], a.timeout)
    print(f"from {fmt(start)}  ->  {len(goals)} goals")
    order = sorted(range(len(goals)), key=lambda i: (rows[i][1] is None, rows[i][1] or 0.0))
    for rank, i in enumerate(order, 1):
        status, secs, lat = rows[i]
        t = f"{secs:6.1f} s" if secs is not None else "      -"
        late = "  LATE (> mission_control's 1 s)" if lat is not None and lat > MISSION_TIMEOUT else ""
        lat_s = f"{lat * 1000:5.0f} ms" if lat is not None else "      -"
        print(f"{rank:3d}. goal {i:2d} {fmt(goals[i])}  {status:15s} {t}   reply {lat_s}{late}")
    return 0


def cmd_tour(node: MockMission, a) -> int:
    start, goals = node.start_pose(a.start), node.goals(a.goals)
    if start is None or not goals:
        return 1
    points = [start] + goals
    n = len(points)
    pairs = [(points[i], points[j]) for i in range(n) for j in range(1, n) if i != j]
    t0 = time.monotonic()
    rows = node.estimate_many(pairs, a.timeout)
    took = time.monotonic() - t0
    times = [[0.0] * n for _ in range(n)]
    for (i, j), (_, secs, _) in zip([(i, j) for i in range(n) for j in range(1, n) if i != j], rows):
        times[i][j] = secs if secs is not None else math.inf
    order, total, dropped = best_order(times)
    print(f"{len(pairs)} estimates in {took:.2f} s")
    print(f"start {fmt(start)}")
    here = 0
    for k, g in enumerate(order, 1):
        print(f"{k:3d}. goal {g - 1:2d} {fmt(points[g])}   leg {times[here][g]:6.1f} s")
        here = g
    print(f"total {total:.1f} s" if math.isfinite(total) else "total: no finite route through every goal")
    for g in dropped:
        print(f"  unreachable from start: goal {g - 1} {fmt(points[g])}")
    return 0


def _log_row(path: Optional[str], row: list) -> None:
    if path:
        with open(path, "a", newline="") as f:
            csv.writer(f).writerow(row)


def _go(node: MockMission, goal: PoseStamped, log: Optional[str], cancel_after: float = 0.0) -> bool:
    start = node.start_pose(None)
    est = None
    if start is not None:
        status, est, _ = node.estimate_many([(start, goal)], 2.0)[0]
        print(f"-> {fmt(goal)}   estimate: {status} {'' if est is None else f'{est:.1f} s'}")
    try:
        ok, actual = node.drive(goal, cancel_after)
    finally:
        follow, node.follow = node.follow, None
        if follow is not None:
            print(f"   {follow.line()}")
    err = "" if est is None or not ok else f"   error {actual - est:+.1f} s ({(actual - est) / max(est, 1e-6):+.0%})"
    print(f"   {'SUCCEEDED' if ok else 'FAILED'} in {actual:.1f} s{err}")
    gx, gy, gyaw = pose_xyyaw(goal)
    f = follow.summary()
    _log_row(log, [time.strftime("%H:%M:%S"), f"{gx:.3f}", f"{gy:.3f}", f"{gyaw:.3f}",
                   "" if est is None else f"{est:.2f}", f"{actual:.2f}", int(ok),
                   f"{f['max_current']:.3f}", f"{f['mean_current']:.3f}", f"{f['max_first']:.3f}", f["plans"]])
    return ok


def cmd_go(node: MockMission, a) -> int:
    return 0 if _go(node, make_pose(a.x, a.y, math.radians(a.yaw) if a.deg else a.yaw), a.log,
                    a.cancel_after) else 1


def cmd_run(node: MockMission, a) -> int:
    goals = node.goals(a.goals)
    left = list(goals)
    visits = 0
    while left and (a.max_goals <= 0 or visits < a.max_goals):
        start = node.start_pose(None)
        if start is None:
            return 1
        rows = node.estimate_many([(start, g) for g in left], MISSION_TIMEOUT)
        usable = [(secs, i) for i, (_, secs, _) in enumerate(rows) if secs is not None]
        if not usable:
            print(f"!! none of the {len(left)} remaining goals is reachable: "
                  + ", ".join(sorted({r[0] for r in rows})))
            return 1
        _, i = min(usable)
        _go(node, left.pop(i), a.log)
        visits += 1
        if not a.goals:  # mapping may have published new viewpoints while we drove
            rclpy.spin_once(node, timeout_sec=0.1)
            done = [g for g in goals if g not in left]
            left = [v for v in node.viewpoints if all(pose_xyyaw(v) != pose_xyyaw(d) for d in done)]
            goals = done + left
    print(f"done: {visits} goals visited")
    return 0


def main(argv=None) -> int:
    rclpy.init(args=argv)
    args = remove_ros_args(argv if argv is not None else sys.argv)[1:]
    p = argparse.ArgumentParser(prog="mock_mission", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, timeout in (("estimate", MISSION_TIMEOUT), ("tour", 10.0)):
        s = sub.add_parser(name)
        s.add_argument("--goals", help='"x,y,yaw x,y,yaw ..." (yaw in rad); default: exploration/viewpoints')
        s.add_argument("--start", help="x,y,yaw; default: localization/pose")
        s.add_argument("--timeout", type=float, default=timeout, help="seconds to wait for replies")
    s = sub.add_parser("go")
    s.add_argument("x", type=float)
    s.add_argument("y", type=float)
    s.add_argument("yaw", type=float, help="radians (or degrees with --deg)")
    s.add_argument("--deg", action="store_true")
    s.add_argument("--log", help="append estimate vs actual to this CSV")
    s.add_argument("--cancel-after", type=float, default=0.0,
                   help="cancel the goal this many seconds after it was accepted (0 = never)")
    s = sub.add_parser("run")
    s.add_argument("--goals", help='"x,y,yaw x,y,yaw ..."; default: exploration/viewpoints (refreshed)')
    s.add_argument("--max-goals", type=int, default=0, help="stop after this many (0 = all)")
    s.add_argument("--log", help="append estimate vs actual to this CSV")
    a = p.parse_args(args)

    node = MockMission()
    try:
        return {"estimate": cmd_estimate, "tour": cmd_tour, "go": cmd_go, "run": cmd_run}[a.cmd](node, a)
    except KeyboardInterrupt:
        return 130
    except RuntimeError as e:
        print(f"!! {e}")
        return 1
    finally:
        node.nav.destroy()  # before the node, or rclpy complains at exit
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
