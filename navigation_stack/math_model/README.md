# math_model — vehicle models for tuning Nav2

Measure a few points on the real car, fit a curve, and read off the parameters for the Navigation Stack. Each model is fitted by least squares from points you give it.

| Model | Equation | Feeds |
| --- | --- | --- |
| Turning radius vs speed | `R(v) = R0 · (1 + K·v²)` | Smac Hybrid-A* `minimum_turning_radius`; RPP curvature limits |
| Acceleration vs speed | `a(v) = a0 · (1 − v / v_top)` | Velocity smoother max accel; Cost Service time estimates |
| Deceleration vs speed | `d(v) = d0 + c·v²` | Velocity smoother max decel; Collision Monitor stop polygon size |
| Acceleration vs time | `v(t) = v_top·(1 − e^(−t/τ))` | Time and distance to reach a speed; Cost Service start-up time |
| Deceleration vs time | `dv/dt = −(d0 + c·v²)` | Time and distance to stop from a speed |

What the equations mean:

- **Turning radius:** `R0` is the full-lock radius at walking pace. `K` is the understeer gradient: at speed the tyres slip, so the car turns wider.
- **Acceleration:** motor torque falls about linearly with speed, so full-throttle acceleration falls to zero at top speed `v_top`.
- **Deceleration:** `d0` is the constant braking/friction part, and `c·v²` is drag that grows with speed. The script also plots **stopping distance** `s(v) = ln(1 + c·v²/d0) / (2c)` plus a reaction-latency term (`--latency`, default 0.2 s).
- **Speed vs time:** the same physics written as speed against time, fitted straight from a speed log. The acceleration curve rises towards `v_top` with time constant `τ`: the car reaches 63 % of top speed after `τ` seconds and 95 % after about `3τ`. Time to reach a speed is `t(v) = −τ·ln(1 − v/v_top)`. The braking curve uses the same `d0` and `c` as the deceleration model and gives the time to stop, `t_stop = atan(v·√(c/d0)) / √(c·d0)`.

The two methods measure the same thing. If your speed-based and time-based data are both good, `a0 = v_top/τ`, `d0` and `c` should roughly agree between the scripts. A big mismatch means one data set is off.

## Interactive: click points, get the curve

`interactive_fit.py` opens a graph. **Left-click** to add a point and the curve refits immediately, with its equation shown above the plot. **Move the mouse** to read the curve's value at any x, such as the time to stop from 1.7 m/s.

| Key / mouse | Action |
| --- | --- |
| Left click | Add a point |
| Right click | Remove the nearest point |
| `u` / `c` | Undo the last point / clear all points |
| `s` | Save points (CSV) and plot (PNG) to `output/`, and print the fit |

```bash
python interactive_fit.py stop-time          # time to stop vs start speed, e.g. 1 m/s -> 2 s, 2 m/s -> 5 s
python interactive_fit.py time-to-speed      # time from rest to a speed
python interactive_fit.py turning-radius     # also: accel, decel, accel-log, brake-log
python interactive_fit.py stop-time --point 1,2 --point 2,5        # preload points, then click more
python interactive_fit.py stop-time --point 1,2 --point 2,5 --no-show --query 1.5   # no window
```

Each model is the same physics as the scripts below:

- **stop-time** fits `d(v) = d0 + c·v²` from `(start speed, time to stop)` pairs. Use this if you time several stops with a stopwatch.
- **time-to-speed** fits `v_top` and `τ` from `(speed, time from rest)` pairs.

The axes stay fixed so clicks land where you expect. Change the range with `--x-max` / `--y-max`.

**Braking that weakens at speed:** a negative `c` means the car brakes more weakly at higher speed, which some RC ESCs do. The model then has a ceiling speed `√(d0/−c)`, and above it the model says the car never stops. If you see this, keep the max speed well below that ceiling, and take more measurements near it.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Turning radius: reads data/turning_radius.csv
python fit_turning_radius.py
python fit_turning_radius.py --query 0.8 1.2          # radius at chosen speeds
python fit_turning_radius.py --point 0.5,0.85 --point 1.0,1.05 --point 1.5,1.40

# Acceleration and deceleration: reads data/acceleration.csv and data/deceleration.csv
python fit_acceleration.py
python fit_acceleration.py --query 1.0                # time to reach speed and stopping distance
python fit_acceleration.py --accel-csv runs/a.csv --decel-csv runs/d.csv --latency 0.3

# Speed vs time: reads data/accel_time.csv and data/decel_time.csv (columns time_s, speed_mps)
python fit_speed_time.py
python fit_speed_time.py --query 0.8 1.2              # time to reach / stop from these speeds
python fit_speed_time.py --accel-csv runs/launch.csv --decel-csv runs/brake.csv
python fit_speed_time.py --accel-point 0,0 --accel-point 0.5,0.9 --accel-point 1.5,1.8
```

For speed-vs-time data, the first row is the moment of the throttle or brake command, and its time is taken as `t = 0`. An acceleration run should start at `v = 0`. A braking run starts at the cruise speed.

Passing `--point`/`--accel-point`/`--decel-point` without a CSV fits only those points. Plots are saved to `output/` (which git ignores). Add `--no-show` to skip the plot window.

## ⚠️ The data in `data/` is placeholder

The CSV values are **made-up examples** so the scripts run. Replace them with measurements from our car before using any output in the Nav2 YAML.

## How to measure

Use at least 3 points per model, spread across the speeds we'll actually drive at. 5 or more is better.

The [vehicle_calibration](../vehicle_calibration/) package automates all of the steps below. It drives supervised runs at a list of speeds and writes these CSVs for you. Do it by hand only if that package can't drive the car yet.

- **Turning radius:** hold full steering lock at a constant speed (from odometry) and let the car drive a full circle. Measure the diameter with tape and halve it. Repeat at several speeds.
- **Acceleration:** from a standstill, give full throttle and log speed against time (ZED odometry or a ROS bag). Take pairs of samples: `a = (v2 − v1)/(t2 − t1)` at `v = (v1 + v2)/2`.
- **Deceleration:** cruise at a speed, then command a stop. Use the same calculation and enter **positive** magnitudes.
- **Speed vs time:** use the same full-throttle and braking runs, but log `(time, speed)` directly with no differencing. This is easier and less noisy, so it's the better place to start. Record a ROS bag of the odometry and pick 5–10 samples per run.

## Using the numbers safely

- Set `minimum_turning_radius` from `R(v)` at the controller's **maximum** speed, plus a margin. If you set it from `R0`, the planner will produce turns the car cannot follow at speed.
- The stop polygon must reach past the stopping distance at max speed (with latency). If it can't, lower the max speed.
- Anything past the last measured speed (the grey band on the plots) is extrapolated, so don't rely on it.
