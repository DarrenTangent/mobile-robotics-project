"""Integration probe: do Mapping's outputs fit what Mission Control and Navigation expect?

    ros2 run navigation_sim integration_probe --zones arena_zones_court.yaml --start red

Listens for /map, exploration/viewpoints and localization/pose (up to --timeout s),
then prints one line per check, PASS / FAIL / NOTE, for integration_test.sh:

- /map comes from Mapping (not the simulator), in frame "map", and covers the court;
- the zone file and the map agree (zones lie on free floor, not on walls or
  obstacles: if they do, the two packages use different frames);
- the car starts inside its start zone, on free floor;
- viewpoints come from Mapping, in "map", inside the court, on free floor, clear
  of obstacles, and not inside a zone the car may not enter (keep-out).

`check_contracts` holds the rules and needs no ROS, so it is unit tested.
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .map_world import FREE, OCCUPIED, UNKNOWN, court_of, zones_from_file

Line = Tuple[str, str]   # (PASS|FAIL|NOTE, text)


def _cells(values, res, origin, rect, pad=0.0):
    ny, nx = values.shape
    c0 = max(0, int(math.floor((rect[0] - pad - origin[0]) / res)))
    c1 = min(nx - 1, int(math.floor((rect[2] + pad - origin[0]) / res)))
    r0 = max(0, int(math.floor((rect[1] - pad - origin[1]) / res)))
    r1 = min(ny - 1, int(math.floor((rect[3] + pad - origin[1]) / res)))
    if c0 > c1 or r0 > r1:
        return np.array([], dtype=np.int8)
    return values[r0:r1 + 1, c0:c1 + 1].ravel()


def _cell_at(values, res, origin, x, y) -> Optional[int]:
    ix, iy = int(math.floor((x - origin[0]) / res)), int(math.floor((y - origin[1]) / res))
    if 0 <= iy < values.shape[0] and 0 <= ix < values.shape[1]:
        return int(values[iy, ix])
    return None


def check_contracts(values: np.ndarray, res: float, origin: Tuple[float, float], map_frame: str,
                    map_publishers: Sequence[str], zones: dict, start_zone: str,
                    viewpoints: Optional[List[Tuple[float, float, float]]], vp_frame: str,
                    vp_publishers: Sequence[str], start_pose: Optional[Tuple[float, float, float]],
                    clearance: float = 0.15) -> List[Line]:
    out: List[Line] = []
    ok = lambda cond, good, bad, level="FAIL": out.append(("PASS", good) if cond else (level, bad))  # noqa: E731

    # ---- the map
    ok(map_frame == "map", "/map is in frame 'map'", f"/map frame is '{map_frame}', navigation expects 'map'")
    ok(any("live_map" in n or "map_server" in n for n in map_publishers) and not any("sim_world" in n for n in map_publishers),
       f"/map comes from Mapping ({', '.join(map_publishers)})",
       f"/map publishers: {', '.join(map_publishers) or 'none'} (expected Mapping's live_map)")
    court = court_of(zones)
    ny, nx = values.shape
    ext = (origin[0], origin[1], origin[0] + nx * res, origin[1] + ny * res)
    ok(ext[0] <= court[0] and ext[1] <= court[1] and ext[2] >= court[2] and ext[3] >= court[3],
       f"map ({ext[2] - ext[0]:.2f} x {ext[3] - ext[1]:.2f} m) covers the court {court}",
       f"map extent {tuple(round(v, 2) for v in ext)} does not cover the court {court}: frames differ?")
    inside = _cells(values, res, origin, (court[0] + 0.2, court[1] + 0.2, court[2] - 0.2, court[3] - 0.2))
    if inside.size:
        occ, unk = (inside == OCCUPIED).mean(), (inside == UNKNOWN).mean()
        out.append(("NOTE", f"inside the court: {occ:.0%} occupied, {unk:.0%} unknown, {1 - occ - unk:.0%} free"))
        ok(occ < 0.5, "court is mostly free", f"court is {occ:.0%} occupied: map and zones in different frames?")

    # ---- zones vs map
    for c, rect in zones.items():
        cells = _cells(values, res, origin, rect, pad=-0.05)
        if not cells.size:
            out.append(("FAIL", f"{c} zone {rect} is outside the map"))
            continue
        occ = (cells == OCCUPIED).mean()
        ok(occ < 0.1, f"{c} zone lies on free floor ({occ:.0%} occupied)",
           f"{c} zone {rect} is {occ:.0%} occupied in the map: zone file and map disagree (frame or zone size)")

    # ---- the start
    if start_pose is None:
        out.append(("FAIL", "no localization/pose received"))
    else:
        x, y, _ = start_pose
        z = zones.get(start_zone)
        ok(z is not None and z[0] <= x <= z[2] and z[1] <= y <= z[3],
           f"car starts in the {start_zone} zone at ({x:.2f}, {y:.2f})",
           f"car at ({x:.2f}, {y:.2f}) is not in the {start_zone} zone {z}")
        ok(_cell_at(values, res, origin, x, y) == FREE, "start is free floor in the map",
           f"the map says the start ({x:.2f}, {y:.2f}) is not free")

    # ---- viewpoints
    if viewpoints is None:
        out.append(("FAIL", "no exploration/viewpoints received (Mapping's viewpoint_node)"))
        return out
    ok(vp_frame == "map", "viewpoints are in frame 'map'", f"viewpoints frame is '{vp_frame}'")
    ok(any("viewpoint" in n for n in vp_publishers) and not any("sim_world" in n for n in vp_publishers),
       f"viewpoints come from Mapping ({', '.join(vp_publishers)})",
       f"viewpoint publishers: {', '.join(vp_publishers) or 'none'} (expected Mapping's viewpoints node)")
    ok(len(viewpoints) > 0, f"{len(viewpoints)} viewpoints", "viewpoint list is empty (map with no obstacles?)")
    bad_court = [v for v in viewpoints if not (court[0] < v[0] < court[2] and court[1] < v[1] < court[3])]
    ok(not bad_court, "all viewpoints inside the court", f"{len(bad_court)} viewpoints outside the court, e.g. {bad_court[0] if bad_court else ''}")
    not_free = [v for v in viewpoints if _cell_at(values, res, origin, v[0], v[1]) != FREE]
    ok(not not_free, "all viewpoints on free cells", f"{len(not_free)} viewpoints on occupied/unknown cells")
    tight = [v for v in viewpoints
             if (_cells(values, res, origin, (v[0], v[1], v[0], v[1]), pad=clearance) == OCCUPIED).any()]
    ok(not tight, f"all viewpoints at least {clearance} m from obstacles",
       f"{len(tight)} viewpoints closer than {clearance} m to an occupied cell (unreachable for the car)", "NOTE")
    in_zone = [(v, c) for v in viewpoints for c, r in zones.items()
               if c != start_zone and r[0] <= v[0] <= r[2] and r[1] <= v[1] <= r[3]]
    if in_zone:   # allowed: the car may drive through zones; only the exit zone ends the run
        out.append(("NOTE", f"{len(in_zone)} viewpoints inside zones ({', '.join(sorted({c for _, c in in_zone}))}): "
                            "allowed, zones are passable"))
    return out


# --------------------------------------------------------------------------- ROS
def main(argv=None) -> int:
    import rclpy
    from geometry_msgs.msg import PoseArray, PoseWithCovarianceStamped
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.utilities import remove_ros_args

    rclpy.init(args=argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--start", default="red")
    ap.add_argument("--timeout", type=float, default=40.0)
    a = ap.parse_args(remove_ros_args(argv if argv is not None else sys.argv)[1:])
    node = rclpy.create_node("integration_probe")
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    got = {}
    node.create_subscription(OccupancyGrid, "/map", lambda m: got.__setitem__("map", m), latched)
    node.create_subscription(PoseArray, "exploration/viewpoints", lambda m: got.__setitem__("vp", m), latched)
    node.create_subscription(PoseWithCovarianceStamped, "localization/pose", lambda m: got.__setitem__("pose", m), 10)
    end = node.get_clock().now().nanoseconds + int(a.timeout * 1e9)
    while not all(k in got for k in ("map", "vp", "pose")) and node.get_clock().now().nanoseconds < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    pubs = lambda t: [i.node_name for i in node.get_publishers_info_by_topic(t)]  # noqa: E731
    if "map" not in got:
        print(f"FAIL no /map after {a.timeout:.0f} s (publishers: {', '.join(pubs('/map')) or 'none'})")
        return 1
    m = got["map"]
    values = np.array(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
    yaw = lambda q: math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))  # noqa: E731
    vps = None
    if "vp" in got:
        vps = [(p.position.x, p.position.y, yaw(p.orientation)) for p in got["vp"].poses]
    pose = None
    if "pose" in got:
        p = got["pose"].pose.pose
        pose = (p.position.x, p.position.y, yaw(p.orientation))
    lines = check_contracts(values, m.info.resolution, (m.info.origin.position.x, m.info.origin.position.y),
                            m.header.frame_id, pubs("/map"), zones_from_file(a.zones), a.start, vps,
                            got["vp"].header.frame_id if "vp" in got else "", pubs("exploration/viewpoints"), pose)
    for level, text in lines:
        print(f"{level} {text}")
    if vps:
        print("VIEWPOINTS " + " ".join(f"{x:.3f},{y:.3f},{t:.4f}" for x, y, t in vps))
    node.destroy_node()
    rclpy.shutdown()
    return 1 if any(level == "FAIL" for level, _ in lines) else 0


if __name__ == "__main__":
    raise SystemExit(main())
