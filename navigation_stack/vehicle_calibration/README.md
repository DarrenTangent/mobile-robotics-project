# vehicle_calibration (ROS 2 Foxy and Humble)

Measures the car for [../math_model](../math_model/). It drives **supervised test runs** at each speed in a list, records odometry, and writes the points straight into the math_model CSV formats.

| Test | One run gives | Files |
| --- | --- | --- |
| `straight` | Accelerate to the target speed, hold, then brake | `accel_time_*.csv`, `acceleration_*.csv` and `decel_time_*.csv`, one file per run. `deceleration.csv` collects all runs. |
| `turn` | Full steering lock at constant speed for about a circle | `turning_radius.csv`, one point per run, collecting all runs |

**Intervals** are set in [config/calibration.yaml](config/calibration.yaml):

- `speeds`: the speeds to test, one run each, e.g. `[0.3, 0.6, 0.9, 1.2]`.
- `time_interval`: a speed-vs-time point every 0.25 s.
- `speed_interval`: an acceleration or deceleration point for every 0.2 m/s speed band, computed as `a = Δv / Δt` across the band.

## With Ryan's car_control driver (the real car)

`car_control` turns `cmd_vel` into **throttle steps**, not speeds:

| `linear.x` (m/s) | Throttle |
| --- | --- |
| exactly 0 | 100 (stop) |
| 0 to 0.1 | **unchanged: keeps the last throttle** |
| 0.1–0.5 | 104 |
| 0.5–1.0 | 105 |
| above 1.0 | **unchanged: keeps the last throttle** |

So there are only **two forward levels** to calibrate. The default `speeds: [0.3, 0.7]` does one run each. Never use speeds in the "unchanged" rows.

It also follows `cmd_vel` only while `mission/manual_control` is false or silent. Don't run mission control during calibration.

Use the car's normal ROS domain, the one `car_control` and the ZED run on. Don't `source ~/rtest.sh`: that is the isolated simulator domain.

## Run it on the car

Before every run, the program waits for you to press Enter.

```bash
colcon build --packages-select vehicle_calibration && source install/setup.bash
CFG=$(ros2 pkg prefix vehicle_calibration)/share/vehicle_calibration/config/calibration.yaml

ros2 run vehicle_calibration calibrate --ros-args --params-file $CFG                  # straight runs
ros2 run vehicle_calibration calibrate --ros-args --params-file $CFG -p test:=turn    # turn runs
ros2 run vehicle_calibration calibrate --ros-args --params-file $CFG -p test:=turn -p turn_direction:=right
ros2 run vehicle_calibration calibrate --ros-args --params-file $CFG -p speeds:="[0.4, 0.8]"   # write decimals
```

The output goes to `~/calibration/`:

- **Raw logs:** one per run in `runs/`.
- **Points:** in math_model format next to them. Fit them on any computer:

```bash
python fit_turning_radius.py --csv ~/calibration/turning_radius.csv
python fit_acceleration.py --accel-csv ~/calibration/acceleration_<fastest run>.csv --decel-csv ~/calibration/deceleration.csv
python fit_speed_time.py --accel-csv ~/calibration/accel_time_<run>.csv --decel-csv ~/calibration/decel_time_<run>.csv
python interactive_fit.py stop-time --csv ...     # or check and edit points by clicking
```

For acceleration, use the file from the **fastest run**. If the driver treats commands as a target speed, slower targets accelerate more gently than full throttle, so the runs aren't mixed.

To re-analyse the raw logs with other intervals, no ROS is needed. This works on Windows too:

```bash
python -m vehicle_calibration.analyse_cli ~/calibration/runs/*.csv --out reanalysed --time-interval 0.1
```

## Safety

This node has **no obstacle sensing**. It trusts odometry and nothing else.

- **Before each run:**
  - Clear the floor.
  - Keep a hand on the transmitter's kill switch.
  - Set `max_distance` to the clear straight length in front of the car.
- **Automatic stops:** the car brakes at `max_distance − brake_margin`. A run aborts and stops if:
  - odometry stops for more than 0.3 s;
  - the car is moving before the run starts;
  - a turn drifts more than `max_offset` from the start.
- **Aborted runs:** the raw log is kept, but no points are added.
- **Ctrl-C:** sends stop commands before exiting.
- **Start slow:** begin with the lowest speeds. Measure `brake_margin` from the first straight runs, using `stop_distance_m` in the output.

## Placeholders to confirm (TBD)

| Item | Default | Why it matters |
| --- | --- | --- |
| `cmd_topic` / message type | `cmd_vel`, `geometry_msgs/Twist` | Confirmed in `car_control`'s source. |
| How Twist becomes throttle and steering | Speed in `linear.x`. For full lock, `angular.z = speed × full_lock_curvature` (5 /m), which assumes the driver turns curvature into steering and clamps it at full lock. | If the driver maps differently, turn runs won't be at full lock. |
| Braking | A zero command | If the ESC coasts on zero instead of braking, the decel curves measure coasting. That's still what Nav2 gets when it commands zero, but check it. |
| `odom_topic` | `/zed/zed_node/odom` | What `car_control`'s launch uses. Set `speed_source: position` if its twist is always zero. |

## How it was checked

- **Analysis unit tests:** 9 tests in `test/`, ROS-free, run with `python -m unittest discover -s test`. They use synthetic runs with known answers: the motor-model acceleration, constant braking, an exact circle, noisy odometry, and speed from positions only.
- **Simulated runs:** the runner node was driven against a simulated car with stubbed ROS. It recovered the true acceleration within 0.04 m/s², the true braking (1.5 m/s²) and the true radius (0.85 m). It braked early when space ran out and aborted when odometry stopped.
- **Real ROS:** it has **not** been run on the car or under real ROS yet.
