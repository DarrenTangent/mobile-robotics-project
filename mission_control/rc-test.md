# Run a mission with the gamepad

This practice run uses the real Mission Controller, dashboard, mapping, localization,
perception and target report. A fixed viewpoint in the centre of the court gives the
controller a search goal. In place of Nav2, an RC test node prints each goal, estimates
straight-line travel time at 1 m/s and waits for the operator to report the result.
The operator steers around obstacles and checks arrival. The estimated times and
operator-confirmed arrivals are only for this test.

## Prepare the Jetson

1. Park the car inside one coloured zone with the sticks centred. Use localization
   aligned to mapping's court frame. The red corner is (0, 0), +X points toward yellow,
   and +Y points toward green. The court is 6.38 m by 9.72 m. All four zone bounds
   span 0.76 m in X and 1.07 m in Y.
2. Build the checkout containing this guide. Source the same install in each terminal
   and use the ROS domain of the live sensors and micro-ROS agent.

   ```bash
   cd ~/rc_ws/mobile-robotics-project-main
   source /opt/ros/foxy/setup.bash
   colcon build --packages-up-to mission_control car_control yolo_perception
   source install/setup.bash
   ```

3. Bring up or reuse the micro-ROS agent, ZED, mapping and real localization. Verify
   that `ros2 topic echo /localization/pose` streams fresh poses in `map` with the
   car inside its physical start zone. Ctrl+C ends an echo.
   The test reads its own viewpoint topic, so mapping can publish its usual viewpoints.
4. Use one joystick publisher and one motor driver. End any previous mission controller,
   motor driver or Nav2 launch before starting the test driver. Check
   `ros2 topic info /joy --verbose` and
   `ros2 topic info /micro_ros_arduino_subscriber --verbose` to identify their owners.
   Reuse the existing joystick input if it works. If no joystick publisher is running,
   start `python3 car_control/scripts/js_joy_bridge.py` in its own terminal.

## Start the test

Run each block in its own sourced terminal.

**Motor driver.** The driver receives gamepad permission from the RC test node.
Its autonomous velocity input is remapped to an unused test topic. Leave that topic
without publishers. With the car supported and wheels clear, check that centred sticks
give the neutral motor command `97100`. Use the left stick for throttle and the right
stick for steering. Keep the right trigger released. Its throttle value of 150 has
firmware-dependent behavior. See the [driver controls](../car_control/README.md).

```bash
ros2 run car_control car_control_test --ros-args \
  -r mission/manual_control:=/rc_test/manual_control \
  -r cmd_vel:=/rc_test/unused_cmd_vel
```

**Perception and report.** Use the real ZED image, depth and camera-to-map TF.
If perception is already running, reuse that detector. For a fresh practice setup,
start the detector with the Jetson's model and the separate report writer below.
Use a single report writer during practice. Its dedicated path keeps the practice CSV
separate from scored reports.

```bash
ros2 launch yolo_perception perception.launch.py \
  weights:="$HOME/perception_ws/models/v2_synth_best.engine" report:=false
```

```bash
ros2 run yolo_perception report_node --ros-args \
  -p report_path:="$HOME/sar_report/rc-test/targets.csv"
```

**Mission Control.** This launch starts the controller, RC navigation stand-in, mock
viewpoint and dashboard. The logs print the requested map coordinates. Open
`http://127.0.0.1:8084` on the Jetson. The CLI commands below work without the browser.

```bash
ros2 launch mission_control rc_test.launch.py
```

## Drive one run

1. In READY, check the start colour, fresh pose, navigation and travel-time readiness,
   and one viewpoint. If checking by CLI, use `ros2 topic echo /mission/status`.
   Keep the exit star out of view until the search goal is issued.
2. Press **Start**, or call `ros2 service call /mission/start std_srvs/srv/Trigger`.
   Expect a search goal at **(3.19, 4.86) m**. Drive there with the gamepad and face +X.
   Show the camera a standee and a star in a colour different from the start zone.
   Check the dashboard for the reported class, position and exit colour.
3. Centre the sticks when the car reaches the viewpoint, then acknowledge that leg.

   ```bash
   ros2 service call /rc_test/finish_goal std_srvs/srv/SetBool "{data: true}"
   ```

4. Wait for the exit goal in the log. Match it to the star colour using the table below.
   Drive fully inside that zone, centre the sticks and call the same service again.
   A pass shows **FINISHED** with outcome `exit_goal_reached`, and
   `cat ~/sar_report/rc-test/targets.csv` shows the confirmed targets, one
   `CLASS, x_cm, y_cm` row each. If the star was missed at the only viewpoint, the
   controller waits for a clue. Present the star again while the camera can see it.

| Zone | Exit centre X (m) | Exit centre Y (m) |
| --- | ---: | ---: |
| Red | 0.38 | 0.535 |
| Yellow | 6.00 | 0.535 |
| Green | 0.38 | 9.185 |
| Blue | 6.00 | 9.185 |

During a run, gamepad permission requires an active goal, a fresh RUNNING status and
a ready pose. Acknowledging a goal releases permission between legs. For a failed
arrival, call the same service with `"{data: false}"`. A failed exit gives
`exit_goal_failed`. Premapping also permits gamepad driving while the controller
reports PREMAPPING.

## Stop, reset and shut down

Centre the sticks and press **Stop** during a leg, or use the first command below.
Expect STOPPED, `false` on `/rc_test/manual_control` and neutral `97100` on
`/micro_ros_arduino_subscriber`. Check that the car has stopped. After STOPPED or
FINISHED, Reset clears the run for another attempt. Position the car in its next start zone.

```bash
ros2 service call /mission/stop std_srvs/srv/Trigger
ros2 service call /mission/reset std_srvs/srv/Trigger
```

After the last run, collect the practice CSV before resetting. With the car stopped,
use Ctrl+C in the test terminals. End the remapped test driver before using the normal
car launch again.
