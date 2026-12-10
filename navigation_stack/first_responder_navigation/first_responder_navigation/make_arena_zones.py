"""Write the shared zone parameter file.

    ros2 run first_responder_navigation make_arena_zones -o config/arena_zones.yaml
    ros2 run first_responder_navigation make_arena_zones --width 6.25 --length 10.2   # measured court

The zones are in Mapping's map frame (mapping_package/config/arena.yaml), which is
fixed to the court whatever zone the car starts in: origin at the court corner
inside the red zone, +x along the short wall from red to yellow, +y along the long
wall from red to green. So one file serves every start zone: the start zone is a
separate choice (navigation's `start_zone` launch argument, or inferred from the
first pose), and the exit is one of the other three.

Every zone gets an exit pose at its centre; navigation checks at launch that the
whole car fits there.
"""

import argparse
import sys
from pathlib import Path

from .zones import COURT_X, COURT_Y, ZONE_X, ZONE_Y, court_zones, zones_param_file


def zone_file(args, command: str) -> str:
    bounds, exits = court_zones(args.width, args.length, args.zone_x, args.zone_y)
    return zones_param_file(bounds, exits, comment=(
        f"Court {args.width} m (x, short wall) by {args.length} m (y, long wall); "
        f"zones {args.zone_x} m along x by {args.zone_y} m along y.\n"
        "Same file for every start zone: the start is navigation's start_zone (or inferred), "
        "the exit one of the other three.\n"
        f"Generated: make_arena_zones {command}\n"
        "Exit poses are zone centres; navigation checks at launch that the whole car fits."))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=float, default=COURT_X,
                    help=f"short side of the court, red -> yellow, along x, m (default {COURT_X})")
    ap.add_argument("--length", type=float, default=COURT_Y,
                    help=f"long side of the court, red -> green, along y, m (default {COURT_Y})")
    ap.add_argument("--zone-x", type=float, default=ZONE_X,
                    help=f"zone sheet side along x (the short wall), m (default {ZONE_X})")
    ap.add_argument("--zone-y", type=float, default=ZONE_Y,
                    help=f"zone sheet side along y (the long wall), m (default {ZONE_Y})")
    ap.add_argument("-o", "--output", default="-", help="output file (default: stdout)")
    args = ap.parse_args(argv)
    command = " ".join(sys.argv[1:] if argv is None else argv)
    try:
        text = zone_file(args, command)
    except ValueError as e:
        ap.error(str(e))
    if args.output == "-":
        print(text, end="")
    else:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
