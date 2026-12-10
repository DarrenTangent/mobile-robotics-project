"""Click points onto a graph and watch the model curve refit live.

Usage:
    python interactive_fit.py stop-time            # time to stop vs start speed
    python interactive_fit.py time-to-speed        # time from rest to a speed
    python interactive_fit.py turning-radius
    python interactive_fit.py accel                # accel vs speed
    python interactive_fit.py decel                # decel vs speed
    python interactive_fit.py brake-log            # one braking run: speed vs time
    python interactive_fit.py accel-log            # one full-throttle run: speed vs time

    python interactive_fit.py stop-time --point 1,2 --point 2,5    # preload points
    python interactive_fit.py turning-radius --csv data/turning_radius.csv
    python interactive_fit.py stop-time --point 1,2 --point 2,5 --no-show --query 1.5

Controls in the window:
    left click   add a point             right click   remove the nearest point
    u            undo last point         c             clear all points
    s            save points (CSV) and plot (PNG) to output/
    Move the mouse to read the curve's value at that x.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib
import numpy as np

from plot_style import SERIES_1, SERIES_2, TEXT_PRIMARY, TEXT_SECONDARY, apply_style
from vehicle_models import (AccelerationModel, AccelTimeModel, DecelerationModel, DecelTimeModel,
                            TurningRadiusModel, load_points)

HERE = Path(__file__).parent


@dataclass
class ModelSpec:
    title: str
    x_label: str
    y_label: str
    x_unit: str
    y_unit: str
    fit: Callable          # (x, y) -> fitted model
    curve: Callable        # (model, x array) -> y array
    equation: Callable     # model -> str
    limits: tuple          # default (x_max, y_max)
    color: str
    min_points: int = 2
    extra: Callable | None = None  # model -> extra info line


def _turning_extra(m):
    return f"R0 = {m.r0:.3f} m at low speed"


def _accel_extra(m):
    return f"v_top = {m.v_top:.2f} m/s"


def _decel_extra(m):
    s = f"d0 = {m.d0:.3f} m/s²,  c = {m.c:.4f}"
    if m.c < 0:
        s += f"  (braking weakens with speed; never stops above {m.v_ceiling:.2f} m/s)"
    return s


def _time_to_speed_extra(m):
    return f"v_top = {m.v_top:.2f} m/s,  τ = {m.tau:.3f} s,  a0 = {m.a0:.2f} m/s²"


def _brake_log_extra(m):
    return (f"d0 = {m.d0:.3f}, c = {m.c:.4f}  →  stop from {m.v_start:.2f} m/s in "
            f"{float(m.stopping_time()):.2f} s over {float(m.stopping_distance()):.2f} m")


MODELS: dict[str, ModelSpec] = {
    "stop-time": ModelSpec(
        "Time to stop vs start speed", "Start speed (m/s)", "Time to stop (s)", "m/s", "s",
        fit=DecelerationModel.fit_from_stop_times, curve=lambda m, x: m.stopping_time(x),
        equation=lambda m: m.stop_time_equation(), limits=(3.0, 6.0), color=SERIES_2,
        extra=_decel_extra),
    "time-to-speed": ModelSpec(
        "Time to reach speed from rest", "Target speed (m/s)", "Time from rest (s)", "m/s", "s",
        fit=lambda v, t: AccelTimeModel.fit(t, v, shift_time=False), curve=lambda m, x: m.time_to(x),
        equation=lambda m: m.equation(), limits=(3.0, 6.0), color=SERIES_1, extra=_time_to_speed_extra),
    "turning-radius": ModelSpec(
        "Minimum turning radius vs speed", "Speed (m/s)", "Turning radius (m)", "m/s", "m",
        fit=TurningRadiusModel.fit, curve=lambda m, x: m.radius(x),
        equation=lambda m: m.equation(), limits=(2.5, 3.0), color=SERIES_1, extra=_turning_extra),
    "accel": ModelSpec(
        "Acceleration vs speed", "Speed (m/s)", "Acceleration (m/s²)", "m/s", "m/s²",
        fit=AccelerationModel.fit, curve=lambda m, x: m.accel(x),
        equation=lambda m: m.equation(), limits=(3.0, 4.0), color=SERIES_1, extra=_accel_extra),
    "decel": ModelSpec(
        "Deceleration vs speed", "Speed (m/s)", "Deceleration (m/s²)", "m/s", "m/s²",
        fit=DecelerationModel.fit, curve=lambda m, x: m.decel(x),
        equation=lambda m: m.equation(), limits=(3.0, 4.0), color=SERIES_2, extra=_decel_extra),
    "accel-log": ModelSpec(
        "Full-throttle run: speed vs time", "Time since throttle (s)", "Speed (m/s)", "s", "m/s",
        fit=AccelTimeModel.fit, curve=lambda m, x: m.speed(x),
        equation=lambda m: m.equation(), limits=(4.0, 3.0), color=SERIES_1, min_points=3,
        extra=_time_to_speed_extra),
    "brake-log": ModelSpec(
        "Braking run: speed vs time", "Time since brake (s)", "Speed (m/s)", "s", "m/s",
        fit=DecelTimeModel.fit, curve=lambda m, x: m.speed(x),
        equation=lambda m: m.equation(), limits=(3.0, 3.0), color=SERIES_2, min_points=3,
        extra=_brake_log_extra),
}


def _ascii(s: str) -> str:
    """The Windows console can't always print these; the plot can."""
    return s.replace("²", "^2").replace("τ", "tau").replace("→", "->")


class InteractiveFit:
    def __init__(self, name: str, spec: ModelSpec, xs, ys, x_max: float, y_max: float, out_dir: Path):
        import matplotlib.pyplot as plt

        self.plt, self.name, self.spec, self.out_dir = plt, name, spec, out_dir
        self.xs, self.ys = list(xs), list(ys)
        self.model = None

        apply_style()
        for key in ("keymap.save", "keymap.back", "keymap.quit"):
            plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ("s", "c", "u", "q")]
        self.fig, self.ax = plt.subplots(figsize=(9, 5.8))
        self.fig.subplots_adjust(bottom=0.2, top=0.86)
        ax = self.ax
        ax.set_title(spec.title, loc="left")
        ax.set_xlabel(spec.x_label)
        ax.set_ylabel(spec.y_label)
        ax.set_xlim(0, x_max)
        ax.set_ylim(0, y_max)

        self.grid_x = np.linspace(0, x_max, 400)
        (self.line,) = ax.plot([], [], color=spec.color, label="Fitted model")
        self.scatter = ax.scatter([], [], s=64, color=spec.color, edgecolor="white", linewidth=2,
                                  zorder=3, label="Your points")
        self.extrap = None
        (self.cursor,) = ax.plot([], [], "o", ms=6, mfc="white", mec=TEXT_PRIMARY, zorder=4)
        ax.legend(loc="upper left")
        self.eq_text = self.fig.text(0.125, 0.905, "", color=TEXT_SECONDARY, fontsize=9, va="bottom")
        self.read_text = self.fig.text(0.125, 0.065, "", color=TEXT_PRIMARY, fontsize=10)
        self.fig.text(0.125, 0.02,
                      "left click: add   right click: remove   u: undo   c: clear   s: save",
                      color=TEXT_SECONDARY, fontsize=8)

        c = self.fig.canvas
        c.mpl_connect("button_press_event", self.on_click)
        c.mpl_connect("key_press_event", self.on_key)
        c.mpl_connect("motion_notify_event", self.on_move)
        self.refit()

    # ---- fitting / drawing ------------------------------------------------ #
    def refit(self):
        spec, ax = self.spec, self.ax
        pts = np.array([self.xs, self.ys]).T if self.xs else np.empty((0, 2))
        self.scatter.set_offsets(pts)
        self.model = None
        if self.extrap is not None:
            self.extrap.remove()
            self.extrap = None

        if len(self.xs) < spec.min_points:
            self.line.set_data([], [])
            self.eq_text.set_text(f"Add at least {spec.min_points} points to fit "
                                  f"({len(self.xs)} so far).")
        else:
            order = np.argsort(self.xs)
            x, y = np.array(self.xs)[order], np.array(self.ys)[order]
            try:
                self.model = spec.fit(x, y)
            except (ValueError, FloatingPointError) as e:
                self.line.set_data([], [])
                self.eq_text.set_text(f"Can't fit these points: {e}")
            else:
                with np.errstate(all="ignore"):
                    yy = np.asarray(spec.curve(self.model, self.grid_x), dtype=float)
                yy = np.where(np.isfinite(yy), yy, np.nan)
                self.line.set_data(self.grid_x, yy)
                st = self.model.stats
                lines = [f"{spec.equation(self.model)}    R² = {st.r2:.3f}, RMSE = {st.rmse:.3g} {spec.y_unit}"]
                if spec.extra:
                    lines.append(spec.extra(self.model))
                if st.n <= 2:
                    lines.append("Only 2 points: the curve passes through them exactly. Add more to check the fit.")
                self.eq_text.set_text("\n".join(lines))
                self.extrap = ax.axvspan(x.max(), ax.get_xlim()[1], color="#000000", alpha=0.04, lw=0)
        self.fig.canvas.draw_idle()

    def value_at(self, x: float) -> float | None:
        if self.model is None:
            return None
        with np.errstate(all="ignore"):
            y = float(np.asarray(self.spec.curve(self.model, np.array([x]))).ravel()[0])
        return y

    # ---- events ----------------------------------------------------------- #
    def _toolbar_busy(self) -> bool:
        tb = getattr(self.fig.canvas, "toolbar", None)
        return bool(tb is not None and getattr(tb, "mode", ""))

    def on_click(self, event):
        if event.inaxes is not self.ax or self._toolbar_busy() or event.xdata is None:
            return
        if event.button == 1:
            self.xs.append(max(float(event.xdata), 0.0))
            self.ys.append(max(float(event.ydata), 0.0))
        elif event.button == 3 and self.xs:
            disp = self.ax.transData.transform(np.array([self.xs, self.ys]).T)
            d = np.hypot(disp[:, 0] - event.x, disp[:, 1] - event.y)
            i = int(np.argmin(d))
            if d[i] < 20:
                del self.xs[i], self.ys[i]
        else:
            return
        self.refit()

    def on_key(self, event):
        if event.key == "u" and self.xs:
            self.xs.pop()
            self.ys.pop()
            self.refit()
        elif event.key == "c":
            self.xs.clear()
            self.ys.clear()
            self.refit()
        elif event.key == "s":
            self.save()
            self.report()

    def on_move(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        x = float(event.xdata)
        y = self.value_at(x)
        s = self.spec
        if y is None:
            self.read_text.set_text("")
            self.cursor.set_data([], [])
        elif not np.isfinite(y):
            self.read_text.set_text(f"{s.x_label.split(' (')[0]} = {x:.2f} {s.x_unit}  →  out of model range")
            self.cursor.set_data([], [])
        else:
            self.read_text.set_text(f"{s.x_label.split(' (')[0]} = {x:.2f} {s.x_unit}  →  "
                                    f"{s.y_label.split(' (')[0]} = {y:.2f} {s.y_unit}")
            self.cursor.set_data([x], [y])
        self.fig.canvas.draw_idle()

    # ---- output ----------------------------------------------------------- #
    def save(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.out_dir / f"{self.name}_points.csv"
        png_path = self.out_dir / f"{self.name}.png"
        x_col = self.spec.x_label.split(" (")[0].lower().replace(" ", "_")
        y_col = self.spec.y_label.split(" (")[0].lower().replace(" ", "_")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([f"{x_col}_{self.spec.x_unit}", f"{y_col}_{self.spec.y_unit}"])
            for x, y in sorted(zip(self.xs, self.ys)):
                w.writerow([f"{x:.4f}", f"{y:.4f}"])
        self.cursor.set_data([], [])
        self.read_text.set_text("")
        self.fig.savefig(png_path, dpi=150)
        print(f"Saved {len(self.xs)} points to {csv_path}")
        print(f"Saved plot to {png_path}")

    def report(self, queries=()):
        if self.model is None:
            print("No fit yet.")
            return
        print(_ascii(self.eq_text.get_text()))
        for q in queries:
            y = self.value_at(q)
            print(_ascii(f"  x={q:.2f} {self.spec.x_unit} -> {y:.3f} {self.spec.y_unit}"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=MODELS.keys(), help="which model to fit")
    ap.add_argument("--csv", default=None, help="preload points from a CSV (x,y)")
    ap.add_argument("--point", action="append", metavar="X,Y", help="preload a point")
    ap.add_argument("--x-max", type=float, default=None, help="x-axis limit (fixed so clicks land where you expect)")
    ap.add_argument("--y-max", type=float, default=None, help="y-axis limit")
    ap.add_argument("--query", type=float, nargs="*", default=[], help="x values to print the curve at")
    ap.add_argument("--out-dir", default=str(HERE / "output"))
    ap.add_argument("--no-show", action="store_true", help="fit preloaded points, save, and exit")
    args = ap.parse_args()

    spec = MODELS[args.model]
    xs, ys = np.array([]), np.array([])
    if args.csv or args.point:
        xs, ys = load_points(args.csv, args.point, x_name="X values", min_points=1)

    x_max = args.x_max or max(spec.limits[0], float(xs.max()) * 1.2 if len(xs) else 0)
    y_max = args.y_max or max(spec.limits[1], float(ys.max()) * 1.2 if len(ys) else 0)

    if args.no_show:
        matplotlib.use("Agg")
    app = InteractiveFit(args.model, spec, xs, ys, x_max, y_max, Path(args.out_dir))
    if args.no_show:
        app.save()
        app.report(args.query)
    else:
        app.plt.show()
        app.report(args.query)


if __name__ == "__main__":
    main()
