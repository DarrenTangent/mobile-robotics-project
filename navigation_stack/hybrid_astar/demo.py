"""Plan on a random arena and plot the result.

Usage:
    python demo.py                       # random arena, plan from the start zone to a random exit
    python demo.py --seed 7              # reproducible arena
    python demo.py --goal viewpoint      # plan to a random free pose instead of an exit zone
    python demo.py --goal exit --exit blue
    python demo.py --no-exit-known       # all non-start zones stay keep-out (before the star is seen)
    python demo.py --config my.yaml --no-show
"""

import argparse
import math
from pathlib import Path

import matplotlib
import numpy as np

from arena import generate_arena
from collision import FootprintChecker, footprint_polygon
from config import load_config
from costmap import INSCRIBED, LETHAL, UNKNOWN, Costmap
from planner import HybridAStar

HERE = Path(__file__).parent

ZONE_COLOURS = {"red": "#ec4647", "blue": "#257de0", "green": "#008a17", "yellow": "#f2a600"}
PATH_COLOUR = "#191919"
TEXT_SECONDARY = "#666666"


def random_viewpoint(arena, checker, rng, tries=2000):
    for _ in range(tries):
        x = rng.uniform(0.5, arena.cfg.width - 0.5)
        y = rng.uniform(0.5, arena.cfg.length - 0.5)
        pose = (x, y, rng.uniform(-math.pi, math.pi))
        if checker.is_free(pose):
            return pose
    raise RuntimeError("No free viewpoint found.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--start", default=None, help="start zone colour (default: random)")
    ap.add_argument("--goal", choices=["exit", "viewpoint"], default="exit")
    ap.add_argument("--exit", default=None, help="exit zone colour (default: random non-start zone)")
    ap.add_argument("--no-exit-known", action="store_true",
                    help="keep every non-start zone as keep-out (goal must be a viewpoint)")
    ap.add_argument("--out", default=str(HERE / "output" / "demo.png"))
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for w in cfg.warnings:
        print(f"WARNING: {w}")
    rng = np.random.default_rng(args.seed)
    seed = args.seed if args.seed is not None else int(rng.integers(1_000_000))
    arena = generate_arena(cfg.arena, cfg.costmap.resolution, seed=seed, start_zone=args.start)

    exit_zone = None
    if not args.no_exit_known:
        exit_zone = args.exit or str(rng.choice(arena.other_zones()))
    if args.no_exit_known and args.goal == "exit":
        args.goal = "viewpoint"

    base = Costmap.from_occupancy(arena.occupancy, arena.resolution, arena.origin, cfg.costmap,
                                  inscribed_radius=cfg.vehicle.padded_half_width)
    costmap = base.with_keepout(arena.keepout_rects(exit_zone))
    planner = HybridAStar(costmap, cfg)

    start = arena.start_pose()
    goal = arena.zone_goal_pose(exit_zone) if args.goal == "exit" else \
        random_viewpoint(arena, FootprintChecker(costmap, cfg.vehicle), rng)

    result = planner.plan(start, goal)
    print(f"seed={seed}  start zone={arena.start_zone}  exit={exit_zone or 'unknown'}  goal={args.goal}")
    print(f"  start=({start[0]:.2f}, {start[1]:.2f}, {math.degrees(start[2]):.0f} deg)  "
          f"goal=({goal[0]:.2f}, {goal[1]:.2f}, {math.degrees(goal[2]):.0f} deg)")
    print(f"  success={result.success} ({result.reason})  length={result.length:.2f} m  "
          f"expansions={result.expansions}  time={result.planning_time:.2f} s")
    if result.success:
        d = costmap.obstacle_distance
        ix, iy = costmap.world_to_cell(result.poses[:, 0], result.poses[:, 1])
        print(f"  closest obstacle to base_link along path: {np.min(d[iy, ix]):.2f} m")

    # ---------------------------------------------------------------- plot
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    fig, ax = plt.subplots(figsize=(6.5, 8.5))
    img = np.ones(costmap.data.shape + (3,))
    c = costmap.data.astype(float)
    shade = np.where(c <= INSCRIBED, 1.0 - 0.35 * c / INSCRIBED, 1.0)
    img[...] = shade[..., None]
    img[costmap.data == UNKNOWN] = (0.80, 0.80, 0.85)
    img[base.data == LETHAL] = (0.25, 0.25, 0.25)
    extent = (costmap.origin[0], costmap.origin[0] + costmap.width * costmap.resolution,
              costmap.origin[1], costmap.origin[1] + costmap.height * costmap.resolution)
    ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")

    keepout = arena.keepout_rects(exit_zone)
    for name, (x0, y0, x1, y1) in arena.zones.items():
        r = (x0, y0, x1, y1)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=ZONE_COLOURS.get(name, "#999999"),
                               alpha=0.25, edgecolor=ZONE_COLOURS.get(name, "#999999"), lw=1.5,
                               hatch="///" if r in keepout else None))
        tag = " (start)" if name == arena.start_zone else " (exit)" if name == exit_zone else " (keep-out)"
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, name + tag, ha="center", va="center", fontsize=8,
                color="#191919")

    if result.success:
        P = result.poses
        ax.plot(P[:, 0], P[:, 1], color=PATH_COLOUR, lw=2, label="Planned path (base_link)")
        for i in range(0, len(P), max(1, len(P) // 15)):
            ax.add_patch(Polygon(footprint_polygon(cfg.vehicle, P[i]), closed=True, fill=False,
                                 edgecolor=PATH_COLOUR, lw=0.6, alpha=0.6))
    for pose, label in ((start, "Start"), (goal, "Goal")):
        ax.add_patch(Polygon(footprint_polygon(cfg.vehicle, pose), closed=True, fill=False,
                             edgecolor=PATH_COLOUR, lw=1.5))
        ax.annotate("", xy=(pose[0] + 0.4 * math.cos(pose[2]), pose[1] + 0.4 * math.sin(pose[2])),
                    xytext=pose[:2], arrowprops=dict(arrowstyle="->", color=PATH_COLOUR, lw=1.5))
        ax.text(pose[0], pose[1] - 0.35, label, ha="center", va="top", fontsize=8, color=PATH_COLOUR)

    status = (f"{result.length:.2f} m, {result.expansions} expansions, {result.planning_time:.2f} s"
              if result.success else f"FAILED: {result.reason}")
    ax.set_title(f"Hybrid-A* (Dubins, R = {cfg.vehicle.minimum_turning_radius} m)   seed {seed}",
                 loc="left", fontsize=11, fontweight="bold", pad=16)
    ax.text(0, 1.005, status, transform=ax.transAxes, fontsize=8, color=TEXT_SECONDARY, va="bottom")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    if result.success:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=8)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved plot to {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
