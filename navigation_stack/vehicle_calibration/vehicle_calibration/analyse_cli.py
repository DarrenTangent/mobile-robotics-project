"""Re-analyse saved raw runs, with different intervals if you like. No ROS needed.

    python -m vehicle_calibration.analyse_cli runs/*.csv --out measured
    python -m vehicle_calibration.analyse_cli runs/*.csv --out measured --time-interval 0.1 --speed-interval 0.1
    ros2 run vehicle_calibration analyse_run ~/calibration/runs/*.csv --out ~/calibration/reanalysed
"""

import argparse
import glob
from pathlib import Path

from .analysis import Settings, analyse, append_points, read_run


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="raw run CSVs written by the calibrate node")
    ap.add_argument("--out", required=True, help="folder for math_model-format CSVs (appended to)")
    ap.add_argument("--time-interval", type=float, default=Settings.time_interval)
    ap.add_argument("--speed-interval", type=float, default=Settings.speed_interval)
    ap.add_argument("--stop-speed", type=float, default=Settings.stop_speed)
    ap.add_argument("--smooth", type=float, default=Settings.smooth_s)
    ap.add_argument("--turn-settle", type=float, default=Settings.turn_settle_s)
    args = ap.parse_args(argv)
    s = Settings(args.time_interval, args.speed_interval, args.stop_speed, args.smooth, args.turn_settle)

    paths = sorted({p for pattern in args.runs for p in (glob.glob(pattern) or [pattern])})
    for path in paths:
        run = read_run(path)
        print(f"\n{Path(path).name}  ({run.test}, target {run.target_speed} m/s)")
        if "aborted" in run.meta:
            print(f"  skipped: run was aborted ({run.meta['aborted']})")
            continue
        points, summary = analyse(run, s)
        for name, rows in points.items():
            if rows:
                out = append_points(args.out, name, rows, source=Path(path).stem)
                print(f"  {len(rows):2d} points -> {out}")
        for k, v in summary.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
