# car_control

The car's driver. It turns gamepad input (`joy`) and Navigation's `cmd_vel` into one packed `Int32` on `micro_ros_arduino_subscriber`, which the Arduino reads through the micro-ROS agent. The value is steering × 1000 + throttle, so `97100` is steering 97 with throttle 100: the stop command.

Imported from `~/ros2_ws/src/car_control` on the car's Jetson. `car_control.launch.py` starts `joy_node` and `car_control_test`.

## Who drives

The Mission Controller decides, through `mission/manual_control` (`std_msgs/Bool`), which it publishes at 2 Hz.

| Mission Controller | Driver |
| --- | --- |
| PREMAPPING, sending `true` | The gamepad drives. `cmd_vel` is ignored. |
| Any other state, sending `false` | `cmd_vel` drives. The gamepad is ignored. |
| No message for 1 s (controller stopped or crashed) | Same as `false`. |

- Button 1 (○) no longer switches modes.
- On every switch, both commands reset to `97100`, so neither mode resumes with a command from before the switch.
- In gamepad mode, the car stops if `joy` is silent for 0.5 s, for example when the controller disconnects.
- In `cmd_vel` mode, the car stops when `cmd_vel` goes quiet. Gamepad messages no longer reset that timeout. Before this change, the gamepad's 20 Hz repeat kept a stale `cmd_vel` command alive.

The rules void a run on any remote control, so the gamepad is limited to premapping.

## Controls in gamepad mode

| Input | Effect |
| --- | --- |
| Left stick, up and down (axis 1) | Throttle, 100 ± 15 |
| Right stick, left and right (axis 3) | Steering, 97 ± 30 |
| Right trigger fully pulled (axis 5 = −1) | Throttle 150, labelled "emergency brake" in the code |

**Check the "emergency brake" before relying on it.** In the Sunny firmware sketches on the Jetson (`~/Arduino/carControlROSNodevSunny*`), throttle 100 is stop and 150 is maximum forward, capped at 105. The source of the firmware currently flashed is not on the Jetson. Test the trigger on the bench with the wheels off the ground. The trigger has no effect in `cmd_vel` mode.

## Run

```bash
# Terminal 1: the micro-ROS agent for the Arduino
unset ROS_DOMAIN_ID
ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyACM0

# Terminal 2: gamepad and driver
ros2 launch car_control car_control.launch.py
```

The driver subscribes to `mission/manual_control` in its own namespace. Run it in the Mission Controller's namespace, or remap the topic.

### When joy_node gets no input

joy_node reads `/dev/input/event*`. Only the user logged in on the Jetson's desktop can read those, or `gdm` when the desktop is at the login screen. Without that access joy_node starts but publishes nothing. `scripts/js_joy_bridge.py` publishes the same `joy` messages from `/dev/input/js0`, which any user can read. It uses joy_node's axis signs, 0.05 deadzone and 20 Hz repeat, so the driver works unchanged. It stops publishing when the controller disconnects, so the driver's 0.5 s timeout stops the car.

```bash
python3 car_control/scripts/js_joy_bridge.py   # instead of joy_node
ros2 run car_control car_control_test
```

`car_control` (from `car_control.cpp`) is an older gamepad-only driver with no gate. Do not run it during scored runs.
