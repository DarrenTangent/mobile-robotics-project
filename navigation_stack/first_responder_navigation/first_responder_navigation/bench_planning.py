"""Benchmark the planning side on the car's computer (no driving needed).

    ros2 run first_responder_navigation bench_planning                 # both parts
    ros2 run first_responder_navigation bench_planning --only estimates --sizes 1 5 10 20 50 100
    ros2 run first_responder_navigation bench_planning --only planner --plans 10 --csv ~/bench.csv

Part 1, travel-time estimates (navigation/estimate_travel_time, what mission_control
asks every round): for each batch size N, N requests are sent at once, as
mission_control does. "new start" uses a start the service has not seen (one
Dijkstra search, the first request of a round); "same start" repeats it (cached).
Reports the time until every reply arrived and whether that fits in
mission_control's 1 s. It also times the full pairwise table a best-order route
needs (mock_mission tour).

Part 2, route planning (Smac Hybrid-A*, ComputePathToPose, what Nav2 runs for the
goal it drives to): plans from the current pose to goals one at a time, and then
several at once to show what happens to concurrent requests.

Goals are the published viewpoints, topped up with random free poses from /map.
Needs navigation running, plus /map, TF and a pose: on the bench, the simulator
provides all three (ros2 launch navigation_sim sim.launch.py with_mission:=false).
Runs on Foxy (Python 3.8) and Humble.
"""

import argparse
import csv
import math
import os
import random
import sys
import time
from typing import List, Optional

import numpy as np
import rclpy
from first_responder_interfaces.srv import EstimateTravelTime
from geometry_msgs.msg import PoseArray, PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args

from .mock_mission import fmt, make_pose

LIMIT = 1.0  # mission_control's estimate timeout per round


def load_average() -> str:
    try:
        return " / ".join(open("/proc/loadavg").read().split()[:3])
    except OSError:
        return "?"


class Bench(Node):
    def __init__(self):
        super().__init__("bench_planning")
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map: Optional[OccupancyGrid] = None
        self.pose: Optional[PoseStamped] = None
        self.viewpoints: List[PoseStamped] = []
        self.create_subscription(OccupancyGrid, "/map", self._on_map, latched)
        self.create_subscription(PoseWithCovarianceStamped, "localization/pose", self._on_pose, 10)
        self.create_subscription(PoseArray, "exploration/viewpoints", self._on_vp, latched)
        self.cost = self.create_client(EstimateTravelTime, "navigation/estimate_travel_time")
        self.planner = ActionClient(self, ComputePathToPose, "compute_path_to_pose")

    def _on_map(self, m):
        self.map = m

    def _on_pose(self, m):
        self.pose = PoseStamped(header=m.header, pose=m.pose.pose)

    def _on_vp(self, m):
        if m.header.frame_id == "map":
            self.viewpoints = [PoseStamped(header=m.header, pose=p) for p in m.poses]

    def spin_for(self, seconds: float, until=None) -> None:
        end = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < end and not (until and until()):
            rclpy.spin_once(self, timeout_sec=0.05)

    # ------------------------------------------------------------------ goals
    def free_poses(self, n: int, rng: random.Random, clearance_cells: int = 6) -> List[PoseStamped]:
        """Random poses in known-free map cells at least clearance_cells from anything else."""
        m = self.map
        if m is None or n <= 0:
            return []
        grid = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        free = grid == 0
        k = clearance_cells
        ok = free.copy()  # erode: a cell is usable if its whole neighbourhood is free
        for dy in range(-k, k + 1, max(1, k // 2)):
            for dx in range(-k, k + 1, max(1, k // 2)):
                ok &= np.roll(np.roll(free, dy, axis=0), dx, axis=1)
        rows, cols = np.nonzero(ok)
        if len(rows) == 0:
            return []
        out = []
        for i in rng.sample(range(len(rows)), min(n, len(rows))):
            x = m.info.origin.position.x + (cols[i] + 0.5) * m.info.resolution
            y = m.info.origin.position.y + (rows[i] + 0.5) * m.info.resolution
            out.append(make_pose(x, y, rng.uniform(-math.pi, math.pi)))
        return out

    def goals(self, n: int, rng: random.Random) -> List[PoseStamped]:
        g = list(self.viewpoints[:n])
        return g + self.free_poses(n - len(g), rng)

    # ------------------------------------------------------------------ estimates
    def batch(self, start: PoseStamped, goals: List[PoseStamped], timeout: float = 10.0):
        """Send all at once; returns (seconds until all replied or None, replies, ok count, max latency)."""
        return self.batch_pairs([(start, g) for g in goals], timeout)

    def batch_pairs(self, pairs, timeout: float = 10.0):
        sent = time.monotonic()
        futures = [self.cost.call_async(EstimateTravelTime.Request(start=s, goal=g)) for s, g in pairs]
        done_at = [None] * len(futures)
        end = sent + timeout
        while rclpy.ok() and time.monotonic() < end and None in done_at:
            rclpy.spin_once(self, timeout_sec=0.005)
            now = time.monotonic()
            for i, f in enumerate(futures):
                if done_at[i] is None and f.done():
                    done_at[i] = now
        replies = [f.result() for f in futures if f.done() and f.result() is not None]
        ok = sum(r.status == EstimateTravelTime.Response.OK for r in replies)
        lat = [t - sent for t in done_at if t is not None]
        total = max(lat) if len(lat) == len(futures) else None
        return total, len(replies), ok, (max(lat) if lat else None)

    # ------------------------------------------------------------------ planner
    def plan(self, goal: PoseStamped, wait: bool = True):
        msg = ComputePathToPose.Goal()
        if hasattr(msg, "goal"):   # Humble: goal / start / use_start
            msg.goal = goal
        else:                      # Foxy: pose
            msg.pose = goal
        msg.planner_id = "GridBased"
        goal.header.stamp = self.get_clock().now().to_msg()
        t0 = time.monotonic()
        send = self.planner.send_goal_async(msg)
        if not wait:
            return send, t0
        rclpy.spin_until_future_complete(self, send, timeout_sec=10.0)
        handle = send.result()
        if handle is None or not handle.accepted:
            return False, time.monotonic() - t0, 0.0
        res = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res, timeout_sec=30.0)
        elapsed = time.monotonic() - t0
        r = res.result()
        if r is None or r.status != 4:  # 4 = SUCCEEDED
            return False, elapsed, 0.0
        poses = r.result.path.poses
        length = sum(math.hypot(b.pose.position.x - a.pose.position.x, b.pose.position.y - a.pose.position.y)
                     for a, b in zip(poses, poses[1:]))
        return True, elapsed, length


# ---------------------------------------------------------------------- reports
def bench_estimates(b: Bench, sizes: List[int], rng: random.Random, rows: list) -> None:
    print("\n== Travel-time estimates (navigation/estimate_travel_time) ==")
    if not b.cost.wait_for_service(timeout_sec=5.0):
        print("!! service not available: is navigation running?")
        return
    b.spin_for(2.0, until=lambda: b.map is not None)
    if b.map is None:
        print("!! no /map: estimates need the costmap")
        return
    print(f"{'goals':>6} {'start':>10} {'all replied':>12} {'OK':>5} {'fits 1 s':>9}")
    for n in sizes:
        goals = b.goals(n, rng)
        if len(goals) < n:
            print(f"   only {len(goals)} free poses found for {n} goals")
        start = b.free_poses(1, rng)[0]
        for label in ("new start", "same start"):
            total, replies, ok, _ = b.batch(start, goals)
            fits = "yes" if total is not None and total <= LIMIT else "NO"
            t = f"{total * 1000:9.0f} ms" if total is not None else f"{replies}/{len(goals)} replied"
            print(f"{len(goals):6d} {label:>10} {t:>12} {ok:5d} {fits:>9}")
            rows.append(["estimates", len(goals), label, "" if total is None else round(total, 4), ok, fits])
    print()
    print("   mission control's exit round (car -> 3 exit headings, car -> each viewpoint,")
    print("   each viewpoint -> 3 exit headings, all sent at once; must fit in 1 s):")
    for n in (5, 10, 20):
        car, ex = b.free_poses(2, rng)
        x, y = ex.pose.position.x, ex.pose.position.y
        exits = [make_pose(x, y, a) for a in (-math.pi / 4, 0.0, math.pi / 4)]
        vps = b.goals(n, rng)
        pairs = [(car, e) for e in exits]
        for vp in vps:
            pairs += [(car, vp)] + [(vp, e) for e in exits]
        total, replies, ok, _ = b.batch_pairs(pairs)
        fits = "yes" if total is not None and total <= LIMIT else "NO"
        t = f"{total * 1000:.0f} ms" if total is not None else f"{replies}/{len(pairs)} replied"
        print(f"   {len(vps):3d} viewpoints ({len(pairs):3d} estimates): {t:>10}  fits 1 s: {fits}")
        rows.append(["exit_round", len(vps), "", "" if total is None else round(total, 4), ok, fits])
    for m in (5, 10):
        pts = [b.free_poses(1, rng)[0]] + b.goals(m, rng)
        t0 = time.monotonic()
        for i, s in enumerate(pts):  # one batch per start, like mock_mission tour
            b.batch(s, [g for j, g in enumerate(pts) if j != i and j != 0])
        took = time.monotonic() - t0
        print(f"   best-order table for {m} goals ({len(pts) * (len(pts) - 1) - (len(pts) - 1)} estimates): "
              f"{took:.2f} s")
        rows.append(["tour_table", m, "", round(took, 4), "", ""])


def bench_planner(b: Bench, plans: int, concurrent: int, rng: random.Random, rows: list) -> None:
    print("\n== Route planning (Smac, compute_path_to_pose) ==")
    if not b.planner.wait_for_server(timeout_sec=5.0):
        print("!! compute_path_to_pose not available: is navigation running?")
        return
    b.spin_for(2.0, until=lambda: b.pose is not None and b.map is not None)
    if b.pose is not None:
        print(f"from the current pose {fmt(b.pose)} (Foxy always plans from the robot's pose)")
    times, ok_count = [], 0
    for i, goal in enumerate(b.goals(plans, rng)):
        ok, secs, length = b.plan(goal)
        ok_count += ok
        if ok:
            times.append(secs)
        print(f"{i + 1:3d}. {fmt(goal)}  {'OK    ' if ok else 'FAILED'} {secs * 1000:7.0f} ms"
              + (f"  path {length:5.2f} m" if ok else ""))
        rows.append(["plan", i + 1, "ok" if ok else "failed", round(secs, 4), round(length, 3), ""])
    if times:
        print(f"   {ok_count}/{plans} planned; median {np.median(times) * 1000:.0f} ms, "
              f"max {max(times) * 1000:.0f} ms")

    if concurrent > 1:
        print(f"\n   {concurrent} plan requests sent at the same moment:")
        sends = [b.plan(g, wait=False) for g in b.goals(concurrent, rng)]
        results = []
        for send, t0 in sends:
            rclpy.spin_until_future_complete(b, send, timeout_sec=10.0)
            h = send.result()
            if h is None or not h.accepted:
                results.append(("rejected", time.monotonic() - t0))
                continue
            res = h.get_result_async()
            rclpy.spin_until_future_complete(b, res, timeout_sec=30.0)
            st = res.result().status if res.result() else -1
            results.append(({4: "succeeded", 5: "canceled", 6: "aborted"}.get(st, f"status {st}"),
                            time.monotonic() - t0))
        for k, (what, secs) in enumerate(results, 1):
            print(f"   request {k}: {what:10s} after {secs * 1000:6.0f} ms")
            rows.append(["concurrent_plan", k, what, round(secs, 4), "", ""])
        print("   The planner server works on one request at a time: a new goal replaces the one in progress.")


def main(argv=None) -> int:
    rclpy.init(args=argv)
    args = remove_ros_args(argv if argv is not None else sys.argv)[1:]
    p = argparse.ArgumentParser(prog="bench_planning", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=("estimates", "planner"))
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 5, 10, 20, 50])
    p.add_argument("--plans", type=int, default=10)
    p.add_argument("--concurrent", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--csv", help="also write the results to this CSV")
    a = p.parse_args(args)

    b = Bench()
    rng = random.Random(a.seed)
    rows: list = []
    print(f"host load average (1/5/15 min): {load_average()}, CPUs: {os.cpu_count()}")
    try:
        if a.only in (None, "estimates"):
            bench_estimates(b, a.sizes, rng, rows)
        if a.only in (None, "planner"):
            bench_planner(b, a.plans, a.concurrent, rng, rows)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"\nhost load average after: {load_average()}")
        if a.csv and rows:
            with open(a.csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["test", "n", "case", "seconds", "ok_or_length", "fits_1s"])
                w.writerows(rows)
            print(f"results written to {a.csv}")
        b.planner.destroy()  # before the node, or rclpy complains at exit
        b.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
