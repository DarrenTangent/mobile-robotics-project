# Operator controls for the mission

The Mission Controller owns the run lifecycle. A separate joystick adapter turns button presses into explicit Start, Stop, and Reset requests. The car driver owns the emergency-stop behavior.

The reference `object_detection_car` demo publishes `cmd_vel` directly. Its comments say that the `O` button toggles the car driver's autonomy mode and that the driver can hold the last velocity command. The archive contains the demo and describes that behavior. The driver and button mappings need to be checked on the car before assigning buttons.

## ROS interfaces

| Interface | Type | Behavior |
| --- | --- | --- |
| Joystick input | `sensor_msgs/msg/Joy` | The adapter consumes the driver's joystick topic. If the existing joystick interface runs inside the car driver, put the button adapter at that boundary. Map configured button indices to commands on the press edge. Ignore buttons already held on startup or reconnect until they are released. |
| `mission/start` | `std_srvs/srv/Trigger` | Start the autonomous run from READY when localization, Navigation, and the run configuration are ready. Duplicate requests during RUNNING leave the current run in progress. Start the scoring clock at first movement. |
| `mission/stop` | `std_srvs/srv/Trigger` | Stop dispatching goals, abandon outstanding cost requests, and request cancellation of the active navigation goal. Preserve the current reports. A successful response acknowledges the request. Mission state reports when stopping is complete. |
| `mission/reset` | `std_srvs/srv/Trigger` | Accept only after the previous run is terminal and the car is stopped. Clear the clock, reports, exit clue, and inspection history. Require a fresh pose in the assigned start zone before the next start. Reset leaves the car READY. |
| `mission/status` | `first_responder_interfaces/msg/MissionStatus` | Publish READY, RUNNING, STOPPING, STOPPED, or FINISHED with the current run identifier. Use reliable, transient-local delivery with depth 1 so a newly connected operator can see the current state. |

The controller implements the three services and the status topic. It also publishes `mission/manual_control` (`std_msgs/Bool`) at 2 Hz: `true` only in PREMAPPING. The [car driver](../car_control/README.md) lets the gamepad drive only while that stays fresh and true, so manual driving is limited to premapping. The driver's button 1 no longer switches modes. The [mission dashboard](dashboard-design.md) is the first operator client. The joystick adapter is not built yet.

The operator service names are relative to the robot namespace. Keep calls asynchronous. The status topic reports current state, while the services acknowledge operator requests. Keep explicit Start and Stop commands so a repeated or misread button event cannot toggle the mission back into motion.

## Stop and restart behavior

- A stop request takes precedence while a goal is awaiting acceptance. If the goal is accepted after stopping began, request cancellation and keep the controller in STOPPING.
- Transition to STOPPED once the outstanding goal has terminated and the drive layer confirms the car is stopped. Repeated Stop requests are harmless.
- The emergency stop must inhibit motion at the driver or hardware layer even if the Mission Controller is blocked or ROS communication fails. After releasing the emergency stop, require an explicit start of a new run. Verify the driver's stale-command behavior on the bench.
- Ignore delayed detections and service or action results from earlier runs. Keep the run identifier with pending operations and use image capture timestamps at the start boundary.
- The Mission Controller now sets the driver mode through `mission/manual_control`. The driver owner should still verify the gamepad "emergency brake" (throttle 150) on the bench, because the flashed firmware source is not on the Jetson.

Use the gamepad bindings in mock or practice runs. For scored runs, the course prohibits human commands during the run except emergency stop and the permitted manual intervention. Use the judge-approved launch and restart procedure. Confirm whether a gamepad Start or Reset is allowed between scored attempts. [Scoring sheet, sections 4.1–4.3](../docs/scoring-transcription.txt)

## Mock acceptance checks

- Holding Start sends one request. Reconnecting with Start held sends none until it is released and pressed again.
- Start before required inputs are ready leaves the controller in READY. A duplicate Start during RUNNING keeps the same run.
- Stop during goal acceptance prevents further goals, cancels any late-accepted goal, and preserves reports.
- Reset while stopping is rejected. A reset after stopping clears run state without sending a navigation goal.
- A delayed clue from the previous attempt cannot select the next run's exit.
