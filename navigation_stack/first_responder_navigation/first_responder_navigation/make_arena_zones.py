"""Write the shared zone parameter file for the day's start zone.

    ros2 run first_responder_navigation make_arena_zones --start blue -o arena_zones.yaml
    ros2 run first_responder_navigation make_arena_zones --all-starts config/   # one file per colour

(0,0) is the start zone's centre, where the car starts; the car can start in any
of the four zones. The room layout is fixed (zones.ROOM_CORNERS): red bottom-left,
yellow along the short wall (6.38 m), green along the long wall (9.72 m), blue the
far corner. From that, `--start` alone sets the axes: +x points along the
`--facing` wall (default: short) to the neighbouring zone, +y to the left.
Mapping's `heading_towards` must be the same zone (the file's comment names it).

Explicit axes, for a different room:

    make_arena_zones --start red --ahead yellow --left green --ahead-wall short

`--origin green` moves (0,0) to that zone's centre instead of the start's.

Mapping's court frame (the integration test, and the run when Mapping's prior map is used):

    make_arena_zones --mapping-arena mapping_package/config/arena.yaml -o arena_zones_court.yaml
    make_arena_zones --mapping-arena .../arena.yaml --sheet -o ...   # zones = the measured sheets

Origin at the court corner of the first zone in corner_zones_ccw, as Mapping's /map. The
file is the same whatever the start zone. Zones are --zone-size squares (default 1.5, the
scoring sheet), or with --sheet the measured sheets (zone_length_m along the long walls:
[CHECK] the real orientation).
"""

import argparse
import sys
from pathlib import Path

import yaml

from .zones import ZONE_COLOURS, court_layout, layout_zones, room_axes, zones_param_file


def shift_origin(bounds: dict, exits: dict, colour: str):
    """Move (0,0) to the centre of `colour`'s zone. Axes and headings are unchanged."""
    x0, y0, x1, y1 = bounds[colour]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    b = {c: (round(a - cx, 4), round(b_ - cy, 4), round(c_ - cx, 4), round(d - cy, 4))
         for c, (a, b_, c_, d) in bounds.items()}
    e = {c: (round(x - cx, 4), round(y - cy, 4), yaw) for c, (x, y, yaw) in exits.items()}
    return b, e


def zone_file(start, ahead, side, side_is_left, along_long, args, command):
    bounds, exits = layout_zones(args.width, args.length, args.zone_size, start, ahead, side,
                                 side_is_left, along_long)
    if args.origin:
        bounds, exits = shift_origin(bounds, exits, args.origin)
    return zones_param_file(bounds, exits, comment=(
        f"Start zone: {start}. +x towards {ahead} (Mapping's heading_towards: {ahead}), "
        f"{side} to the {'left' if side_is_left else 'right'}.\n"
        f"Generated: make_arena_zones {command}\n"
        "Exit poses are zone centres; navigation checks at launch that the whole car fits."))


def court_zone_file(args, command) -> str:
    """The zone file in Mapping's court frame, from its arena.yaml."""
    a = yaml.safe_load(Path(args.mapping_arena).expanduser().read_text(encoding="utf-8"))
    length, width = float(a["court_length_m"]), float(a["court_width_m"])
    first = width if a["first_wall"] == "short" else length
    other = length if a["first_wall"] == "short" else width
    if args.sheet:
        zl, zw = float(a["zone_length_m"]), float(a["zone_width_m"])
        # [CHECK] sheet orientation: zone_length_m along the long walls.
        zone_x, zone_y = (zw, zl) if a["first_wall"] == "short" else (zl, zw)
    else:
        zone_x = zone_y = args.zone_size
    bounds, exits = court_layout(first, other, a["corner_zones_ccw"], zone_x, zone_y)
    c = a["corner_zones_ccw"]
    return zones_param_file(bounds, exits, frame=(
        f"Mapping's court frame: origin {c[0]} corner, +x to {c[1]}, +y to {c[3]}"), comment=(
        f"Court {first} x {other} m, zones {zone_x} x {zone_y} m; same file for every start zone.\n"
        f"Generated: make_arena_zones {command}\n"
        "Exit poses are zone centres; navigation checks at launch that the whole car fits."))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", choices=ZONE_COLOURS, help="start zone colour (drawn on the day)")
    ap.add_argument("--all-starts", metavar="DIR",
                    help="write arena_zones_<colour>.yaml for every start zone into DIR")
    ap.add_argument("--facing", choices=["short", "long"], default="short",
                    help="room layout: +x runs along this wall from the start (default: short, 6.38 m)")
    ap.add_argument("--ahead", help="explicit axes: zone the map x axis points at (Mapping's heading_towards)")
    side = ap.add_mutually_exclusive_group()
    side.add_argument("--left", help="explicit axes: zone next to the start on the other wall, to the left (+y)")
    side.add_argument("--right", help="... or to the right (-y)")
    ap.add_argument("--ahead-wall", choices=["long", "short"], default="short",
                    help="explicit axes: is the ahead zone along the long or the short wall from the start")
    ap.add_argument("--width", type=float, default=6.38, help="short side of the court, m (measure it)")
    ap.add_argument("--length", type=float, default=9.72, help="long side of the court, m (measure it)")
    ap.add_argument("--zone-size", type=float, default=1.5, help="corner zone edge, m (scoring sheet: 1.5)")
    ap.add_argument("--origin", choices=ZONE_COLOURS, help="colour of the zone whose centre is (0,0); "
                                                         "default: the start zone")
    ap.add_argument("--mapping-arena", metavar="ARENA_YAML",
                    help="zones in Mapping's court frame, from mapping_package/config/arena.yaml")
    ap.add_argument("--sheet", action="store_true",
                    help="with --mapping-arena: zones are the measured sheets, not --zone-size squares")
    ap.add_argument("-o", "--output", default="-", help="output file (default: stdout)")
    args = ap.parse_args(argv)
    command = " ".join(sys.argv[1:] if argv is None else argv)

    if args.mapping_arena:
        try:
            text = court_zone_file(args, command)
        except (ValueError, KeyError, OSError) as e:
            ap.error(f"{args.mapping_arena}: {e}")
        if args.output == "-":
            print(text, end="")
        else:
            Path(args.output).write_text(text, encoding="utf-8")
            print(f"wrote {args.output}")
        return

    if args.all_starts:
        if args.start or args.ahead:
            ap.error("--all-starts uses the room layout: leave out --start and --ahead")
        out = Path(args.all_starts)
        for colour in ZONE_COLOURS:
            text = zone_file(colour, *room_axes(colour, args.facing), args, command)
            path = out / f"arena_zones_{colour}.yaml"
            path.write_text(text, encoding="utf-8")
            print(f"wrote {path}")
        return
    if not args.start:
        ap.error("give --start (or --all-starts DIR)")
    if args.ahead:
        if not (args.left or args.right):
            ap.error("--ahead needs --left or --right")
        axes = (args.ahead, args.left or args.right, args.left is not None, args.ahead_wall == "long")
    elif args.left or args.right:
        ap.error("--left/--right need --ahead")
    else:
        axes = room_axes(args.start, args.facing)
    try:
        text = zone_file(args.start, *axes, args, command)
    except ValueError as e:
        ap.error(str(e))
    if args.output == "-":
        print(text, end="")
    else:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
