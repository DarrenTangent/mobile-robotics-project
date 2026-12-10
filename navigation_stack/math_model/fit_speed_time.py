"""Fit and plot speed vs time for a full-throttle run and a braking run.

Gives the time (and distance) to accelerate to a speed and to stop from a speed.

Usage:
    python fit_speed_time.py              # uses data/accel_time.csv and data/decel_time.csv
    python fit_speed_time.py --accel-csv runs/launch.csv --decel-csv runs/brake.csv
    python fit_speed_time.py --accel-point 0,0 --accel-point 0.5,0.9 --accel-point 1.5,1.8 \
                             --decel-point 0,1.8 --decel-point 0.4,1.0 --decel-point 0.9,0.1
    python fit_speed_time.py --query 0.8 1.2   # time to reach / stop from these speeds

CSV columns: time_s, speed_mps. t = 0 is the throttle or brake command (the
first row). Times are shifted so the first row is t = 0.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from plot_style import SERIES_1, SERIES_2, TEXT_SECONDARY, apply_style, plot_points
from vehicle_models import AccelTimeModel, DecelTimeModel, load_points

HERE = Path(__file__).parent


def _warn_if_few(stats):
    if stats.n < 4:
        print("  WARNING: fewer than 4 points - the fit is poorly constrained. Log more samples.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accel-csv", default=None, help="CSV of time_s,speed_mps for a full-throttle run")
    ap.add_argument("--decel-csv", default=None, help="CSV of time_s,speed_mps for a braking run")
    ap.add_argument("--accel-point", action="append", metavar="T,V", help="extra accel-run point")
    ap.add_argument("--decel-point", action="append", metavar="T,V", help="extra braking-run point")
    ap.add_argument("--query", type=float, nargs="*", default=[], help="speeds (m/s) to evaluate")
    ap.add_argument("--latency", type=float, default=0.2,
                    help="reaction latency (s) added to stopping time/distance: sensing + control + ESC")
    ap.add_argument("--out", default=str(HERE / "output" / "speed_time.png"))
    ap.add_argument("--no-show", action="store_true", help="save the PNG without opening a window")
    args = ap.parse_args()

    a_csv = args.accel_csv if args.accel_csv or args.accel_point else HERE / "data" / "accel_time.csv"
    d_csv = args.decel_csv if args.decel_csv or args.decel_point else HERE / "data" / "decel_time.csv"
    ta, va = load_points(a_csv, args.accel_point, x_name="Times")
    td, vd = load_points(d_csv, args.decel_point, x_name="Times")
    ta, td = ta - ta.min(), td - td.min()
    acc = AccelTimeModel.fit(ta, va)
    dec = DecelTimeModel.fit(td, vd)

    print("Acceleration vs time (full throttle from rest)")
    print(f"  {acc.equation()}")
    print(f"  fit: n={acc.stats.n}  R^2={acc.stats.r2:.3f}  RMSE={acc.stats.rmse:.3f} m/s")
    _warn_if_few(acc.stats)
    print(f"  v_top = {acc.v_top:.3f} m/s, tau = {acc.tau:.3f} s  ->  a0 = v_top/tau = {acc.a0:.3f} m/s^2")
    for frac in (0.63, 0.9, 0.95):
        print(f"  time to {frac:.0%} of v_top ({frac * acc.v_top:.2f} m/s): {float(acc.time_to(frac * acc.v_top)):.2f} s")

    print("Deceleration vs time (braking)")
    print(f"  {dec.equation()}")
    print(f"  fit: n={dec.stats.n}  R^2={dec.stats.r2:.3f}  RMSE={dec.stats.rmse:.3f} m/s")
    _warn_if_few(dec.stats)
    print(f"  from {dec.v_start:.2f} m/s: stop in {float(dec.stopping_time()):.2f} s over "
          f"{float(dec.stopping_distance()):.2f} m (braking only)")

    for q in args.query:
        t_up = float(acc.time_to(q))
        s_up = float(acc.distance(t_up)) if np.isfinite(t_up) else float("inf")
        t_stop = float(dec.stopping_time(q)) + args.latency
        s_stop = float(dec.stopping_distance(q)) + q * args.latency
        note = "  (above measured braking speed: extrapolated)" if q > dec.v_start else ""
        print(f"  v={q:.2f} m/s: 0->v in {t_up:.2f} s / {s_up:.2f} m | "
              f"v->0 in {t_stop:.2f} s / {s_stop:.2f} m (incl. {args.latency:.2f} s latency){note}")
    print("  Cross-check: a0, d0 and c should roughly match fit_acceleration.py if both data sets are good.")

    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    t_hi = max(ta.max() * 1.25, 3 * acc.tau)
    tt = np.linspace(0, t_hi, 300)
    ax1.plot(tt, acc.speed(tt), color=SERIES_1, label="Fitted model")
    plot_points(ax1, ta, va, SERIES_1)
    ax1.axhline(acc.v_top, color=TEXT_SECONDARY, linewidth=1, linestyle=":")
    ax1.text(0.98 * t_hi, acc.v_top, f"v_top {acc.v_top:.2f} m/s", ha="right", va="bottom",
             color=TEXT_SECONDARY, fontsize=8)
    ax1.set_title("Acceleration: speed vs time", loc="left")
    ax1.text(0.98, 0.03, f"{acc.equation()}\nR²={acc.stats.r2:.3f}", transform=ax1.transAxes,
             ha="right", va="bottom", color=TEXT_SECONDARY, fontsize=8)
    ax1.set_xlim(0, t_hi)
    ax1.set_ylim(0, acc.v_top * 1.15)

    t_stop = float(dec.stopping_time())
    t_hi2 = max(td.max(), t_stop) * 1.15
    tt2 = np.linspace(0, t_hi2, 300)
    ax2.plot(tt2, dec.speed(tt2), color=SERIES_2, label="Fitted model")
    plot_points(ax2, td, np.abs(vd), SERIES_2)
    ax2.axvline(t_stop, color=TEXT_SECONDARY, linewidth=1, linestyle=":")
    ax2.text(t_stop, dec.v_start * 0.5, f"stop {t_stop:.2f} s ", ha="right", va="bottom",
             color=TEXT_SECONDARY, fontsize=8)
    ax2.set_title("Deceleration: speed vs time", loc="left")
    ax2.text(0.02, 0.03, f"{dec.equation()}\nR²={dec.stats.r2:.3f}", transform=ax2.transAxes,
             ha="left", va="bottom", color=TEXT_SECONDARY, fontsize=8)
    ax2.set_xlim(0, t_hi2)
    ax2.set_ylim(0, dec.v_start * 1.2)

    for ax in (ax1, ax2):
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Speed (m/s)")
        ax.legend(loc="upper right" if ax is ax2 else "upper left", fontsize=8)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved plot to {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
