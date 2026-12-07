"""Fit and plot minimum turning radius vs speed.

Usage:
    python fit_turning_radius.py                         # uses data/turning_radius.csv
    python fit_turning_radius.py --csv my_runs.csv
    python fit_turning_radius.py --point 0.5,0.85 --point 1.0,1.05 --point 1.5,1.40
    python fit_turning_radius.py --query 0.8 1.2         # print R at chosen speeds
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from plot_style import SERIES_1, TEXT_SECONDARY, apply_style, plot_points
from vehicle_models import TurningRadiusModel, load_points

HERE = Path(__file__).parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=None, help="CSV of speed_mps,radius_m (default: data/turning_radius.csv)")
    ap.add_argument("--point", action="append", metavar="V,R", help="extra point: speed m/s, radius m")
    ap.add_argument("--query", type=float, nargs="*", default=[], help="speeds (m/s) to evaluate")
    ap.add_argument("--v-max", type=float, default=None, help="x-axis limit for the curve (m/s)")
    ap.add_argument("--out", default=str(HERE / "output" / "turning_radius.png"))
    ap.add_argument("--no-show", action="store_true", help="save the PNG without opening a window")
    args = ap.parse_args()

    csv_path = args.csv if args.csv or args.point else HERE / "data" / "turning_radius.csv"
    v, r = load_points(csv_path, args.point)
    model = TurningRadiusModel.fit(v, r)

    print("Turning radius model (understeer)")
    print(f"  {model.equation()}")
    print(f"  R0 (low-speed min radius) = {model.r0:.3f} m")
    print(f"  K  (understeer gradient)  = {model.k:.4f} s^2/m^2")
    print(f"  fit: n={model.stats.n}  R^2={model.stats.r2:.3f}  RMSE={model.stats.rmse:.3f} m")
    if model.stats.n < 3:
        print("  WARNING: only 2 points - the fit is exact and cannot show error. Measure more.")
    for q in args.query:
        flag = "  (extrapolated)" if not model.v_range[0] <= q <= model.v_range[1] else ""
        print(f"  v={q:.2f} m/s -> R={float(model.radius(q)):.3f} m, "
              f"lateral accel={float(model.lateral_accel(q)):.2f} m/s^2{flag}")
    print("  Nav2: set Smac `minimum_turning_radius` >= R at the controller's max speed, plus margin.")

    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_style()
    v_hi = args.v_max or max(v.max() * 1.25, 0.1)
    vv = np.linspace(0, v_hi, 200)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(vv, model.radius(vv), color=SERIES_1, label="Fitted model")
    plot_points(ax, v, r, SERIES_1)
    ax.axvspan(model.v_range[1], v_hi, color="#000000", alpha=0.04, lw=0)
    ax.text(0.99, 0.97, "extrapolated", transform=ax.transAxes, ha="right", va="top",
            color=TEXT_SECONDARY, fontsize=9)
    ax.set_title("Minimum turning radius vs speed", loc="left")
    ax.text(0.02, 0.97, model.equation() + f"\nR² = {model.stats.r2:.3f}", transform=ax.transAxes,
            color=TEXT_SECONDARY, fontsize=9, va="top")
    ax.set_xlabel("Speed (m/s)")
    ax.set_ylabel("Turning radius (m)")
    ax.set_xlim(0, v_hi)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right")
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved plot to {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
