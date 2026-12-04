"""Turn a recorded test run into math_model points. ROS-free.

A run is a time series logged by the runner node: odometry pose and speed,
plus a `phase` label. Phase changes mark the events the models need:

  straight run:  preroll -> accel -> cruise -> brake -> done
  turn run:      preroll -> turn -> brake -> done

Outputs use the exact CSV formats in ../math_model/data:

  accel_time.csv      time_s,speed_mps     speed every `time_interval` s from the throttle step
  acceleration.csv    speed_mps,accel_mps2 a = dv / dt across each `speed_interval` band
  decel_time.csv      time_s,speed_mps     speed every `time_interval` s from the brake command
  deceleration.csv    speed_mps,decel_mps2 same bands, braking (positive)
  turning_radius.csv  speed_mps,radius_m   circle fitted to the steady part of a full-lock run
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PER_RUN = ("accel_time", "decel_time", "acceleration")
RAW_COLUMNS = ("t", "x", "y", "yaw", "v_odom", "cmd_v", "cmd_w", "phase")

OUTPUT_FILES = {
    "accel_time": ("accel_time.csv", "time_s,speed_mps",
                   "Full throttle from standstill. t = 0 at the throttle command; speed from odometry."),
    "acceleration": ("acceleration.csv", "speed_mps,accel_mps2",
                     "Acceleration at each speed: a = (v2 - v1) / (t2 - t1) from odometry, v = (v1 + v2) / 2."),
    "decel_time": ("decel_time.csv", "time_s,speed_mps",
                   "Braking from cruise. t = 0 at the brake command (first row = speed at that moment)."),
    "deceleration": ("deceleration.csv", "speed_mps,decel_mps2",
                     "Braking deceleration magnitude (positive) at each speed, measured the same way."),
    "turning_radius": ("turning_radius.csv", "speed_mps,radius_m",
                       "Speed held constant at full steering lock; radius from a circle fit to odometry."),
}


@dataclass
class Settings:
    time_interval: float = 0.25    # s between speed-vs-time samples
    speed_interval: float = 0.2    # m/s width of each acceleration / deceleration band
    stop_speed: float = 0.03       # m/s, below this the car counts as stopped
    smooth_s: float = 0.10         # s, moving-average window on speed
    turn_settle_s: float = 1.5     # s ignored at the start of a turn before fitting
    min_turn_angle: float = math.pi  # rad of heading change needed for a trustworthy circle


@dataclass
class Run:
    test: str                      # "straight" or "turn"
    target_speed: float
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    v_odom: np.ndarray
    phase: list[str]
    meta: dict = field(default_factory=dict)

    def phase_start(self, name: str) -> float | None:
        for ti, p in zip(self.t, self.phase):
            if p == name:
                return float(ti)
        return None


# --------------------------------------------------------------------------- raw run files
def write_run(path, run: Run, cmd_v=None, cmd_w=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(run.t)
    cmd_v = np.zeros(n) if cmd_v is None else cmd_v
    cmd_w = np.zeros(n) if cmd_w is None else cmd_w
    with open(path, "w", newline="") as f:
        f.write(f"# test={run.test} target_speed={run.target_speed}\n")
        for k, v in run.meta.items():
            f.write(f"# {k}={v}\n")
        w = csv.writer(f)
        w.writerow(RAW_COLUMNS)
        for i in range(n):
            w.writerow([f"{run.t[i]:.4f}", f"{run.x[i]:.4f}", f"{run.y[i]:.4f}", f"{run.yaw[i]:.5f}",
                        f"{run.v_odom[i]:.4f}", f"{cmd_v[i]:.3f}", f"{cmd_w[i]:.3f}", run.phase[i]])


def read_run(path) -> Run:
    meta, rows = {}, []
    with open(path, newline="") as f:
        for line in f:
            if line.startswith("#"):
                for item in line[1:].split():
                    if "=" in item:
                        k, v = item.split("=", 1)
                        meta[k] = v
            else:
                rows.append(line)
    data = list(csv.DictReader(rows))
    col = lambda k: np.array([float(r[k]) for r in data])  # noqa: E731
    test, target = meta.pop("test"), float(meta.pop("target_speed"))
    return Run(test, target, col("t"), col("x"), col("y"), col("yaw"), col("v_odom"),
               [r["phase"] for r in data], meta)


# --------------------------------------------------------------------------- signal helpers
def speed_signal(run: Run, smooth_s: float, dt: float = 0.02):
    """Uniformly resampled, smoothed forward speed. Uses odometry twist when present,
    otherwise differentiates position along the heading."""
    t = run.t
    if np.mean(np.isfinite(run.v_odom)) > 0.9:
        v = np.interp(t, t[np.isfinite(run.v_odom)], run.v_odom[np.isfinite(run.v_odom)])
    else:
        dx, dy, dtt = np.diff(run.x), np.diff(run.y), np.maximum(np.diff(t), 1e-6)
        fwd = (dx * np.cos(run.yaw[:-1]) + dy * np.sin(run.yaw[:-1])) / dtt
        v = np.concatenate(([fwd[0]], 0.5 * (fwd[1:] + fwd[:-1]), [fwd[-1]])) if len(fwd) > 1 else np.zeros_like(t)
    grid = np.arange(t[0], t[-1] + 1e-9, dt)
    vg = np.interp(grid, t, v)
    k = max(1, int(round(smooth_s / dt)))
    if k > 1:
        pad = np.pad(vg, (k // 2, k - 1 - k // 2), mode="edge")
        vg = np.convolve(pad, np.ones(k) / k, mode="valid")
    return grid, vg


def _first_crossing(t, v, level, t_from, rising: bool):
    """Interpolated first time after t_from that v crosses `level`."""
    def past(val):
        return val >= level if rising else val <= level

    i0 = int(np.searchsorted(t, t_from))
    if i0 >= len(t):
        return None
    if past(v[i0]):
        return float(t[i0])
    for i in range(i0 + 1, len(t)):
        if past(v[i]):
            a, b = v[i - 1], v[i]
            return float(t[i - 1] + (level - a) / (b - a) * (t[i] - t[i - 1])) if b != a else float(t[i])
    return None


def sample_every(t, v, t0, t_end, interval):
    """Rows (time since t0, speed) every `interval` s from t0 to t_end."""
    times = np.arange(t0, t_end + 1e-9, interval)
    return [(round(float(ti - t0), 3), round(float(np.interp(ti, t, v)), 3)) for ti in times]


def band_rates(t, v, t_from, v_start, v_end, width, rising: bool):
    """Rows (band mid speed, |dv/dt|) for each `width` band between v_start and v_end."""
    rows = []
    if rising:
        edges = np.arange(width, v_end + 1e-9, width)
    else:
        top = math.floor(v_start / width + 1e-9) * width
        edges = np.arange(top, v_end - 1e-9, -width)
    t_prev = None
    for lo, hi in zip(edges[:-1], edges[1:]):
        t1 = t_prev if t_prev is not None else _first_crossing(t, v, lo, t_from, rising)
        t2 = _first_crossing(t, v, hi, t1 if t1 is not None else t_from, rising)
        if t1 is None or t2 is None or t2 <= t1:
            break
        rows.append((round(float((lo + hi) / 2), 3), round(float(abs(hi - lo) / (t2 - t1)), 3)))
        t_prev = t2
    return rows


def fit_circle(x, y):
    """Least-squares (Kasa) circle fit. Returns (cx, cy, r)."""
    A = np.column_stack((x, y, np.ones_like(x)))
    b = x ** 2 + y ** 2
    (a0, a1, a2), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = a0 / 2, a1 / 2
    return float(cx), float(cy), float(math.sqrt(max(a2 + cx ** 2 + cy ** 2, 0.0)))


# --------------------------------------------------------------------------- analyses
def analyse_straight(run: Run, s: Settings) -> tuple[dict, dict]:
    """Returns ({output name: rows}, summary)."""
    t, v = speed_signal(run, s.smooth_s)
    t_acc, t_cruise, t_brake = run.phase_start("accel"), run.phase_start("cruise"), run.phase_start("brake")
    out, summary = {}, {}
    if t_acc is not None:
        t_end = t_cruise if t_cruise is not None else (t_brake if t_brake is not None else t[-1])
        v_top = float(np.max(v[(t >= t_acc) & (t <= t_end)]))
        out["accel_time"] = sample_every(t, v, t_acc, t_end, s.time_interval)
        out["acceleration"] = band_rates(t, v, t_acc, 0.0, v_top * 0.95, s.speed_interval, rising=True)
        summary["top_speed_mps"] = round(v_top, 3)
    if t_brake is not None:
        v_brake = float(np.interp(t_brake, t, v))
        after = (t >= t_brake) & (v <= s.stop_speed)
        t_stop = float(t[after][0]) if np.any(after) else None
        t_end = t_stop if t_stop is not None else t[-1]
        out["decel_time"] = sample_every(t, v, t_brake, t_end, s.time_interval)
        if t_stop is not None and out["decel_time"][-1][0] < round(t_stop - t_brake, 3):
            out["decel_time"].append((round(t_stop - t_brake, 3), round(float(np.interp(t_stop, t, v)), 3)))
        out["deceleration"] = band_rates(t, v, t_brake, v_brake, s.speed_interval, s.speed_interval, rising=False)
        summary["brake_speed_mps"] = round(v_brake, 3)
        if t_stop is not None:
            ib, ist = np.searchsorted(run.t, t_brake), np.searchsorted(run.t, t_stop)
            dist = float(np.sum(np.hypot(np.diff(run.x[ib:ist + 1]), np.diff(run.y[ib:ist + 1]))))
            summary["stop_time_s"] = round(t_stop - t_brake, 3)
            summary["stop_distance_m"] = round(dist, 3)
        else:
            summary["warning"] = "car never stopped in the recording"
    return out, summary


def analyse_turn(run: Run, s: Settings) -> tuple[dict, dict]:
    t_turn, t_brake = run.phase_start("turn"), run.phase_start("brake")
    if t_turn is None:
        return {}, {"warning": "no turn phase recorded"}
    t_end = t_brake if t_brake is not None else run.t[-1]
    m = (run.t >= t_turn + s.turn_settle_s) & (run.t <= t_end)
    if m.sum() < 10:
        return {}, {"warning": "turn too short after settling; increase turn_duration"}
    swept = float(np.sum(np.abs(np.diff(np.unwrap(run.yaw[m])))))
    cx, cy, r = fit_circle(run.x[m], run.y[m])
    tg, vg = speed_signal(run, s.smooth_s)
    mg = (tg >= t_turn + s.turn_settle_s) & (tg <= t_end)
    v_mean = float(np.mean(vg[mg]))
    dt = run.t[m][-1] - run.t[m][0]
    r_yaw = float(v_mean / (swept / dt)) if swept > 0 else math.inf   # cross-check: R = v / yaw rate
    summary = {"radius_circle_fit_m": round(r, 3), "radius_v_over_w_m": round(r_yaw, 3),
               "speed_mps": round(v_mean, 3), "heading_swept_deg": round(math.degrees(swept), 1)}
    if swept < s.min_turn_angle:
        summary["warning"] = (f"only {math.degrees(swept):.0f} deg of turn: circle fit unreliable, "
                              "point not saved; increase turn_duration")
        return {}, summary
    if abs(r - r_yaw) > 0.15 * r:
        summary["warning"] = "circle fit and v/yaw-rate disagree by > 15 %: check odometry / wheel slip"
    return {"turning_radius": [(round(v_mean, 3), round(r, 3))]}, summary


def analyse(run: Run, s: Settings | None = None):
    s = s or Settings()
    if run.test == "straight":
        return analyse_straight(run, s)
    if run.test == "turn":
        return analyse_turn(run, s)
    raise ValueError(f"unknown test {run.test!r}")


# --------------------------------------------------------------------------- outputs
def append_points(out_dir, name: str, rows, source: str = "") -> Path:
    """Append rows to out_dir/<file>.csv in math_model format, creating it with a header.

    Some outputs hold ONE run each, tagged with the run name:
    - accel_time / decel_time: the fit assumes a single speed-vs-time curve.
    - acceleration: if the driver treats commands as a target speed, a slow
      target accelerates more gently than full throttle, so runs must not be
      mixed. Use the fastest run's file for the full-throttle curve.
    deceleration and turning_radius pool every run into one file.
    """
    filename, header, comment = OUTPUT_FILES[name]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if name in PER_RUN and source:
        filename = filename.replace(".csv", f"_{source}.csv")
    path = out_dir / filename
    new = not path.exists()
    with open(path, "a", newline="") as f:
        if new:
            f.write("# MEASURED with vehicle_calibration.\n")
            f.write(f"# {comment}\n")
            f.write(header + "\n")
        w = csv.writer(f)
        for row in rows:
            w.writerow(row)
    return path
