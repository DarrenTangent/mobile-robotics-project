"""Fit and plot acceleration and deceleration vs speed (two separate models).

Usage:
    python fit_acceleration.py              # uses data/acceleration.csv and data/deceleration.csv
    python fit_acceleration.py --accel-csv a.csv --decel-csv d.csv
    python fit_acceleration.py --accel-point 0.2,1.9 --accel-point 1.0,1.2 \
                               --decel-point 0.3,1.5 --decel-point 1.5,2.1
    python fit_acceleration.py --query 0.8 1.2   # time-to-speed and stopping distance

Deceleration values are magnitudes (positive numbers); signs are ignored.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from plot_style import SERIES_1, SERIES_2, TEXT_SECONDARY, apply_style, plot_points
from vehicle_models import AccelerationModel, DecelerationModel, load_points

HERE = Path(__file__).parent


def _report_fit(name, model):
    print(f"{name}")
    print(f"  {model.equation()}")
    print(f"  fit: n={model.stats.n}  R^2={model.stats.r2:.3f}  RMSE={model.stats.rmse:.3f} m/s^2")
    if model.stats.n < 3:
        print("  WARNING: only 2 points - the fit is exact and cannot show error. Measure more.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accel-csv", default=None, help="CSV of speed_mps,accel_mps2")
    ap.add_argument("--decel-csv", default=None, help="CSV of speed_mps,decel_mps2 (magnitude)")
    ap.add_argument("--accel-point", action="append", metavar="V,A", help="extra accel point")
    ap.add_argument("--decel-point", action="append", metavar="V,D", help="extra decel point")
    ap.add_argument("--query", type=float, nargs="*", default=[], help="speeds (m/s) to evaluate")
    ap.add_argument("--latency", type=float, default=0.2,
                    help="reaction latency (s) added to stopping distance: sensing + control + ESC")
    ap.add_argument("--v-max", type=float, default=None, help="x-axis limit (m/s)")
    ap.add_argument("--out", default=str(HERE / "output" / "acceleration.png"))
    ap.add_argument("--no-show", action="store_true", help="save the PNG without opening a window")
    args = ap.parse_args()

    a_csv = args.accel_csv if args.accel_csv or args.accel_point else HERE / "data" / "acceleration.csv"
    d_csv = args.decel_csv if args.decel_csv or args.decel_point else HERE / "data" / "deceleration.csv"
    va, a = load_points(a_csv, args.accel_point)
    vd, d = load_points(d_csv, args.decel_point)
    acc = AccelerationModel.fit(va, a)
    dec = DecelerationModel.fit(vd, np.abs(d))

    _report_fit("Acceleration model (DC motor, full throttle)", acc)
    print(f"  a0 (accel from rest) = {acc.a0:.3f} m/s^2,  v_top (accel -> 0) = {acc.v_top:.3f} m/s")
    _report_fit("Deceleration model (friction + drag)", dec)
    print(f"  d0 (low-speed braking) = {dec.d0:.3f} m/s^2,  c = {dec.c:.4f} 1/m")

    for q in args.query:
        t_up, s_up = acc.time_and_distance_to(q)
        s_stop = float(dec.stopping_distance(q)) + q * args.latency
        print(f"  v={q:.2f} m/s: a={float(acc.accel(q)):.2f}, d={float(dec.decel(q)):.2f} m/s^2 | "
              f"0->v in {t_up:.2f} s / {s_up:.2f} m | stop in {float(dec.stopping_time(q)):.2f} s / "
              f"{s_stop:.2f} m (incl. {args.latency:.2f} s latency)")
    print("  Nav2: use the LOWER of a(v) and d(v) over your speed range for the velocity smoother limits;")
    print("        Collision Monitor stop polygon must reach past the stopping distance at max speed.")

    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_style()
    v_data_max = max(va.max(), vd.max())
    v_hi = args.v_max or max(v_data_max * 1.25, 0.1)
    vv = np.linspace(0, v_hi, 200)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(vv, acc.accel(vv), color=SERIES_1, label="Acceleration (fit)")
    plot_points(ax1, va, a, SERIES_1, label="Acceleration (measured)")
    ax1.plot(vv, dec.decel(vv), color=SERIES_2, label="Deceleration (fit)")
    plot_points(ax1, vd, np.abs(d), SERIES_2, label="Deceleration (measured)")
    ax1.set_title("Acceleration & deceleration vs speed", loc="left")
    ax1.text(0.02, 0.03, f"{acc.equation()}   R²={acc.stats.r2:.3f}\n{dec.equation()}   R²={dec.stats.r2:.3f}",
             transform=ax1.transAxes, color=TEXT_SECONDARY, fontsize=8, va="bottom")
    ax1.set_xlabel("Speed (m/s)")
    ax1.set_ylabel("Magnitude (m/s²)")
    ax1.set_xlim(0, v_hi)
    ax1.set_ylim(bottom=0)
    ax1.legend(loc="best", fontsize=8)

    s_brake = dec.stopping_distance(vv)
    ax2.plot(vv, s_brake + vv * args.latency, color=SERIES_2, label=f"Incl. {args.latency:.2f} s latency")
    ax2.plot(vv, s_brake, color=SERIES_2, linestyle="--", linewidth=1.5, label="Braking only")
    ax2.set_title("Stopping distance vs speed", loc="left")
    ax2.set_xlabel("Speed (m/s)")
    ax2.set_ylabel("Distance (m)")
    ax2.set_xlim(0, v_hi)
    ax2.set_ylim(bottom=0)
    ax2.legend(loc="upper left", fontsize=8)

    for ax in (ax1, ax2):
        ax.axvspan(v_data_max, v_hi, color="#000000", alpha=0.04, lw=0)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved plot to {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
