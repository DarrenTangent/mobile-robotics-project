"""Offline integration check, no ROS: Mapping's planner -> Navigation's Cost Service core.

    python -m navigation_sim.offline_integration --map ~/premap/arena1/prior_map.yaml --start red
    python -m navigation_sim.offline_integration --test-map-seed 3 --start blue

On one prior map (Mapping's file format) it runs the real code of both packages:
1. Mapping: ``mapping_package.viewpoints.plan_for_arena`` with Mapping's own
   arena.yaml / mapping.yaml, as viewpoint_node does;
2. the contract checks of integration_probe (frames, zones on free floor,
   viewpoints inside the court, not in keep-out zones);
3. Navigation: a Nav2-style global costmap from the map as map_server and the
   costmap layers would build it (unknown = lethal, inflation 0.55 / 5.0;
   zones passable), and the Cost Service's
   TravelTimeEstimator with the parameters navigation.launch.py would give it:
   which viewpoints, and which exits, the car can reach from the start.

What it does NOT cover: Mission Control's logic, timing, and the ROS plumbing
(integration_test.sh does those on the Jetson).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .integration_probe import check_contracts
from .map_world import FREE, OCCUPIED, UNKNOWN, court_of, load_map_yaml, rasterise, start_pose_in, zones_from_file

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
NAV_PKG = REPO / "navigation_stack" / "first_responder_navigation"
MAPPING_PKG = REPO / "mapping_package"
for p in (NAV_PKG, MAPPING_PKG):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

LETHAL, INSCRIBED, MAX_NON_OBSTACLE = 254, 253, 252


def distance_to(mask: np.ndarray, res: float, max_dist: float) -> np.ndarray:
    """Distance (m) from each cell centre to the nearest `mask` cell centre, exact up to
    `max_dist`, inf beyond (numpy only: shifts over a disc of offsets)."""
    n = int(math.ceil(max_dist / res))
    d = np.full(mask.shape, np.inf)
    ny, nx = mask.shape
    for dy in range(-n, n + 1):
        for dx in range(-n, n + 1):
            r = math.hypot(dx, dy) * res
            if r > max_dist:
                continue
            src = mask[max(0, -dy):ny - max(0, dy), max(0, -dx):nx - max(0, dx)]
            view = d[max(0, dy):ny - max(0, -dy), max(0, dx):nx - max(0, -dx)]
            np.minimum(view, np.where(src, r, np.inf), out=view)
    return d


def nav2_costs(values: np.ndarray, res: float, inscribed: float, inflation_radius: float, scaling: float,
               lethal_extra: Optional[np.ndarray] = None) -> np.ndarray:
    """Costs as Nav2's static + inflation layers would make them: occupied and unknown lethal
    (track_unknown_space, unknown is not free), then exponential inflation."""
    lethal = (values == OCCUPIED) | (values == UNKNOWN)
    if lethal_extra is not None:
        lethal |= lethal_extra
    d = distance_to(lethal, res, inflation_radius + res)
    costs = np.zeros(values.shape, dtype=np.uint8)
    band = (d > inscribed) & (d <= inflation_radius)
    costs[band] = np.round(MAX_NON_OBSTACLE * np.exp(-scaling * (d[band] - inscribed))).astype(np.uint8)
    costs[(d <= inscribed) & ~lethal] = INSCRIBED
    costs[lethal] = LETHAL
    return costs


def zone_mask(values, res, origin, zones: dict, colours) -> np.ndarray:
    ny, nx = values.shape
    xs = origin[0] + (np.arange(nx) + 0.5) * res
    ys = origin[1] + (np.arange(ny) + 0.5) * res
    gx, gy = np.meshgrid(xs, ys)
    m = np.zeros(values.shape, dtype=bool)
    for c in colours:
        x0, y0, x1, y1 = zones[c]
        m |= (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)
    return m


def navigation_params(zones_file: Path, start: str) -> Tuple[dict, dict]:
    """(cost_service params, global costmap inflation params) exactly as navigation.launch.py
    builds them on Foxy."""
    from first_responder_navigation.params import build_params, load_yaml
    cfg = NAV_PKG / "config"
    params, _ = build_params(load_yaml(cfg / "nav2_params.yaml"), load_yaml(cfg / "robot.yaml"),
                             load_yaml(zones_file), start_zone=start, distro="foxy",
                             nav2_foxy=load_yaml(cfg / "nav2_params_foxy.yaml"))
    cs = params["cost_service"]["ros__parameters"]
    infl = params["global_costmap"]["global_costmap"]["ros__parameters"]["inflation_layer"]
    return cs, infl


def estimator_from(cs: dict):
    from first_responder_navigation.travel_time import SpeedModel, TravelTimeEstimator
    model = SpeedModel(cs["max_linear_vel"], cs["min_regulated_vel"], cs["inscribed_radius"],
                       cs["inflation_cost_scaling_factor"], cs["cost_scaling_dist"], cs["cost_scaling_gain"],
                       cs["passable_clearance"])
    return TravelTimeEstimator(model, cs["minimum_turning_radius"], time_scale=cs["time_scale"],
                               fixed_overhead_s=cs["fixed_overhead_s"], start_escape_radius=cs["start_escape_radius"],
                               cache_size=int(cs["cache_size"]), approach_length=cs["approach_length"],
                               body_offsets=cs["body_offsets"])


def mapping_viewpoints(values, res, origin):
    """Mapping's own planner and config files, as viewpoint_node runs them."""
    from mapping_package.config import load_arena_config, load_mapping_config
    from mapping_package.viewpoints import plan_for_arena
    arena = load_arena_config(MAPPING_PKG / "config" / "arena.yaml")
    config = load_mapping_config(MAPPING_PKG / "config" / "mapping.yaml")
    plan = plan_for_arena(values, res, origin, arena, config)
    return [(v.x, v.y, v.yaw) for v in plan.viewpoints], plan


def run(values, res, origin, zones_file: Path, start: str,
        zones_keepout: bool = False) -> Tuple[List[Tuple[str, str]], Dict]:
    """All checks on one map. Returns (lines, numbers)."""
    from first_responder_navigation.travel_time import OK
    from first_responder_navigation.zones import exit_poses_from_params
    from first_responder_navigation.params import load_yaml
    zones = zones_from_file(zones_file)
    exits = exit_poses_from_params(load_yaml(zones_file)["/**"]["ros__parameters"])
    start_pose = start_pose_in(zones, start)
    lines: List[Tuple[str, str]] = []
    try:
        vps, plan = mapping_viewpoints(values, res, origin)
        lines.append(("NOTE", f"Mapping planned {len(vps)} viewpoints for {len(plan.faces)} faces "
                              f"of {len(plan.obstacles)} obstacles ({len(plan.blind)} faces blind)"))
    except Exception as e:  # CoverageError and friends: report, keep checking the rest
        vps = []
        lines.append(("FAIL", f"Mapping's viewpoint planner failed: {type(e).__name__}: {str(e).splitlines()[0]}"))
    lines += check_contracts(values, res, origin, "map", ["live_map"], zones, start, vps, "map", ["viewpoints"],
                             start_pose)
    cs, infl = navigation_params(zones_file, start)
    # Zones are passable (2026-12-10); zones_keepout=True checks the old keep-out rule.
    keepout = [c for c in zones if c != start] if zones_keepout else []
    est = estimator_from(cs)
    costs = nav2_costs(values, res, cs["inscribed_radius"], infl["inflation_radius"], infl["cost_scaling_factor"],
                       zone_mask(values, res, origin, zones, keepout))
    est.set_costmap(costs, res, origin)
    reach = [est.estimate(start_pose, v) for v in vps]
    ok_vp = [(v, t) for v, (s, t) in zip(vps, reach) if s == OK]
    if vps:
        level = "PASS" if len(ok_vp) == len(vps) else ("FAIL" if not ok_vp else "NOTE")
        lines.append((level, f"{len(ok_vp)}/{len(vps)} viewpoints reachable from the {start} start"
                             + (f" (nearest {min(t for _, t in ok_vp):.1f} s)" if ok_vp else "")))
        for v, (s, _) in zip(vps, reach):
            if s != OK:
                lines.append(("NOTE", f"  viewpoint ({v[0]:.2f}, {v[1]:.2f}, {math.degrees(v[2]):.0f} deg): {s}"))
    for colour, pose in exits.items():
        if colour == start:
            continue
        lifted = [c for c in zones if c not in (start, colour)] if zones_keepout else []
        est_e = estimator_from(cs)
        est_e.set_costmap(nav2_costs(values, res, cs["inscribed_radius"], infl["inflation_radius"],
                                     infl["cost_scaling_factor"], zone_mask(values, res, origin, zones, lifted)),
                          res, origin)
        s, t = est_e.estimate(start_pose, pose)
        lines.append(("PASS" if s == OK else "FAIL",
                      f"{colour} exit {'reachable: ' + format(t, '.1f') + ' s' if s == OK else 'NOT reachable: ' + s} "
                      f"from the {start} start"))
    return lines, {"viewpoints": len(vps), "reachable": len(ok_vp)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--map", help="Mapping prior map YAML")
    src.add_argument("--test-map-seed", type=int, help="a simulated arena as the map")
    ap.add_argument("--zones", default=str(NAV_PKG / "config" / "arena_zones_court.yaml"))
    ap.add_argument("--start", default="all", help="start zone, or 'all'")
    a = ap.parse_args(argv)
    zones_file = Path(a.zones)
    zones = zones_from_file(zones_file)
    if a.map:
        values, res, origin = load_map_yaml(a.map)
        name = a.map
    else:
        from .sim_core import generate_arena
        truth = generate_arena(zones, "red", seed=a.test_map_seed)
        values, origin = rasterise(court_of(zones), truth.obstacles)
        res, name = 0.05, f"test map seed {a.test_map_seed}"
    fails = 0
    for start in (list(zones) if a.start == "all" else [a.start]):
        print(f"\n== {name}, start {start}")
        lines, _ = run(values, res, origin, zones_file, start)
        for level, text in lines:
            print(f"  {level:4s} {text}")
        fails += sum(level == "FAIL" for level, _ in lines)
    print(f"\n{fails} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
