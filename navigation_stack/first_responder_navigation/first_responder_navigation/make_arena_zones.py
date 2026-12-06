"""Write the shared zone parameter file for the day's layout.

    ros2 run first_responder_navigation make_arena_zones --start red --ahead green --left blue
    python -m first_responder_navigation.make_arena_zones --start red --ahead green --right blue \
        --width 7.0 --length 10.0 --ahead-wall short -o arena_zones.yaml

The map frame follows Mapping's arena.yaml: origin at the centre of the start
zone, x axis towards `--ahead` (Mapping's `heading_towards`). `--left`/`--right`
is the zone next to the start on the other wall; the fourth colour is the
diagonal. Measure the court and use the same numbers as Mapping.
"""

import argparse
import sys
from pathlib import Path

from .zones import layout_zones, zones_param_file


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, help="start zone colour (drawn on the day)")
    ap.add_argument("--ahead", required=True, help="zone the map x axis points at (Mapping's heading_towards)")
    side = ap.add_mutually_exclusive_group(required=True)
    side.add_argument("--left", help="zone next to the start on the other wall, to the left (+y)")
    side.add_argument("--right", help="... or to the right (-y)")
    ap.add_argument("--width", type=float, default=7.0, help="short side of the court, m (measure it)")
    ap.add_argument("--length", type=float, default=10.0, help="long side of the court, m (measure it)")
    ap.add_argument("--zone-size", type=float, default=1.5, help="corner zone edge, m (scoring sheet: 1.5)")
    ap.add_argument("--ahead-wall", choices=["long", "short"], default="long",
                    help="is the ahead zone along the long or the short wall from the start")
    ap.add_argument("-o", "--output", default="-", help="output file (default: stdout)")
    args = ap.parse_args(argv)

    bounds, exits = layout_zones(args.width, args.length, args.zone_size, args.start, args.ahead,
                                 args.left or args.right, args.left is not None, args.ahead_wall == "long")
    text = zones_param_file(bounds, exits, comment=(
        f"Generated: make_arena_zones {' '.join(sys.argv[1:] if argv is None else argv)}\n"
        "Exit poses are zone centres; navigation checks at launch that the whole car fits."))
    if args.output == "-":
        print(text, end="")
    else:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
