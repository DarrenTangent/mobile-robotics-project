# Mission dashboard

**Status:** Built on the `feat/mission-control` branch. The arena view is planned.

A web page that shows the Mission Controller's state and sends Start, Stop, and Reset. Open it from any laptop or phone on the team's Tailscale network.

## Decisions

| Question | Decision |
| --- | --- |
| Which computer runs it | The car's Jetson: ROS 2 Foxy, Python 3.8. The packages also keep working on Humble. |
| Network | Tailscale, over HTTPS at `https://<jetson>.<tailnet>.ts.net/`. The dashboard listens only on `127.0.0.1:8080`, and `tailscale serve` forwards tailnet requests to it, so the venue Wi-Fi cannot reach it. |
| Commands | The page sends Start, Stop, and Reset. |
| Owner | The Mission Controller owners build and maintain it. |
| Arena view | Planned. Rendered in the browser from raw data the server streams. |

## Non-goals

- **Not an emergency stop.** The emergency stop stays at the driver or hardware layer, as in [operator controls](operator-controls.md). A browser button depends on Tailscale, Wi-Fi, the dashboard node, and the controller. It cannot be trusted to stop the car, and the page says so next to the buttons.
- No teleoperation. The gamepad and `car_control` own manual driving.

## Architecture

```text
MissionController ──mission/status──▶ mission_dashboard ──HTTP + SSE over Tailscale──▶ browser
        ▲          (MissionStatus)          │   ▲
        │                                   │   ├── /rosout (controller log lines)
        │                                   │   └── joy, micro_ros_arduino_subscriber (gamepad debugging)
        └──── mission/start|stop|reset ◀────┘
                 (std_srvs/Trigger)
```

1. **MissionController** publishes `first_responder_interfaces/msg/MissionStatus` on `mission/status` and serves the three Trigger services described in [operator controls](operator-controls.md).
2. **`mission_dashboard`** subscribes to `mission/status` and `/rosout`, and for debugging to the gamepad (`joy`) and to `car_control`'s output (`micro_ros_arduino_subscriber`). It serves one static page and a Server-Sent Events (SSE) stream, and turns POST requests into service calls.
3. **The browser** opens `http://<jetson-tailscale-name>:8080`. It holds no mission logic and renders whatever the stream sends.

The node needs only rclpy and the Python standard library. Nothing new is installed on the Jetson, and the page loads nothing from the internet. rosbridge and Foxglove were rejected because they expose the whole ROS graph without authentication. Foxglove remains useful for map and costmap debugging alongside the dashboard.

## Run lifecycle

The controller no longer starts on its own when a pose arrives in a start zone. A run starts only on `mission/start`.

| State | Meaning | Start | Stop | Reset |
| --- | --- | --- | --- | --- |
| READY | Waiting. The start zone follows the car's pose. | Starts the run if the inputs are ready | No-op | Refused |
| RUNNING | Searching or driving to the exit. The start zone is fixed for the run. | No-op | Cancels estimates and the goal | Refused |
| STOPPING | A navigation goal is still being cancelled. | Refused | No-op | Refused |
| STOPPED | Stopped by the operator. Reports and the clock are kept. | Refused | No-op | New run |
| FINISHED | Exit reached, exit failed, or deadline reached. | Refused | No-op | New run once no goal is outstanding |
| PREMAPPING | Mapping records the prior map while the car is driven by hand. | Refused | No-op | Refused |

**Premapping.** `mission/premap_start` is accepted only in READY and calls `mapping/premap_start`. The phase shows `Premapping(starting)` until mapping confirms, then `Premapping(recording)`. `mission/premap_stop` calls `mapping/premap_stop` and shows `Premapping(stopping)` until mapping confirms the save, then returns to READY. If mapping refuses or does not answer the start within 5 s, the controller returns to READY. If mapping refuses or does not answer the stop within 30 s, the controller keeps recording so the operator can retry. The [contracts README](../first_responder_interfaces/README.md) describes what mapping must do. The page has a Pre-mapping section with Start mapping and Stop mapping and shows whether the mapping services are available.

- **Start needs:** zone bounds configured, a pose in `map` received within `pose_timeout_seconds` (default 1 s), the car inside exactly one zone, the `navigate_to_pose` server, and the travel-time service. A refusal names the missing input.
- **Stop** cancels pending travel estimates and the active goal. A goal still awaiting acceptance is cancelled when it is accepted. The controller reports STOPPED once the goal has terminated. It does not yet get confirmation from the drive layer that the car is stationary.
- **Reset** increments `run_id`. It clears the clock, the start zone, observed clues, the exit, attempted viewpoints, and the latest detection. Clues and detections captured before the reset are ignored. The retained viewpoint snapshot is kept.
- **Clock.** Starts at the first navigation goal and stops when the run leaves RUNNING.

## Status message

[`MissionStatus.msg`](../first_responder_interfaces/msg/MissionStatus.msg) carries the state, run ID, a display-only phase string, the outcome, elapsed and deadline durations, start zone, exit color and observed clues (ExitClue color constants), viewpoint counts, the four start inputs, and whether a navigation goal is outstanding.

- **Delivery:** reliable, transient local, keep last 1, so a late subscriber gets the current state immediately.
- **Rate:** published on every change and as a 2 Hz heartbeat. The heartbeat lets the page tell a dead controller from a quiet one.

## Page

- **Header:** the state in a color per state, the phase or outcome, the run ID, and a live or offline badge.
- **Clock:** elapsed against the deadline, with a progress bar. The page counts up locally between messages.
- **Cards:** start zone, exit clue and the clues seen, viewpoints attempted. Zones are shown with their color and name.
- **Ready to start:** the four start inputs.
- **Run:** Start, Stop, and Reset, each enabled only in the states where it can act. Reset asks for confirmation. The controller's reply is shown beside the buttons.
- **Gamepad:** for debugging manual driving. Shows whether gamepad messages are arriving, whether manual driving is allowed (PREMAPPING), and whether the driver is sending; the sticks and the R2 trigger; held buttons with PS4 names; raw axes; the last ten presses and releases; and the command the driver sends to the Arduino, unpacked into steering and throttle. Read only: the page cannot drive the car.
- **Controller log:** the controller's `/rosout` lines at INFO and above, newest first, with a divider at each new run.
- **Stale data:** a grey overlay when the stream drops (the server pings every second), and an amber banner when the stream is up but the controller has been silent for 2 s.

## HTTP interface

| Method and path | Response |
| --- | --- |
| `GET /` | The page. One HTML file with inline CSS and JavaScript. |
| `GET /events` | SSE stream: `config` once, then `status`, `log`, `gamepad`, `gamepad_event`, `drive`, and `ping` events with JSON bodies. `status`, `gamepad` and `drive` carry the latest value; a slow client skips intermediate ones. `log` and `gamepad_event` are kept in order, the last 50 and 20. |
| `GET /status` | `{"status": ..., "gamepad": ..., "drive": ..., "commands": bool}`, for scripts and checks. `null` for anything not yet received. |
| `POST /mission/start`, `/stop`, `/reset`, `/premap_start`, `/premap_stop` | `{"success": bool, "message": str}`. Requires the header `X-Mission-Dashboard: 1`. `403` without it or when commands are disabled, `503` when the controller is not running, `504` after 3 s without an answer. |

The custom header makes browsers send a CORS preflight, which the server never approves. A page from another site therefore cannot press Start through a teammate's browser.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `host` | `127.0.0.1` | The bind address. The default is reached through `tailscale serve`. `tailscale` instead resolves `tailscale ip -4` and binds to that, for plain HTTP on port 8080 without `tailscale serve`. With `tailscale`, the node refuses to start if Tailscale has no address, rather than falling back to all interfaces. |
| `port` | `8080` | `0` picks a free port (used by the tests). |
| `allow_commands` | `true` | `false` hides the buttons and refuses POST requests. |
| `controller_name` | `mission_controller` | Whose `/rosout` lines to show, in the dashboard's namespace. |
| `joy_topic` | `joy` | The gamepad topic. |
| `drive_topic` | `micro_ros_arduino_subscriber` | `car_control`'s packed command to the Arduino (steering × 1000 + throttle). |

Everyone on the tailnet can open the page and press its buttons. Use Tailscale ACLs if that is too wide.

### HTTPS through Tailscale

One-time setup:

1. In the Tailscale admin console, under DNS, enable MagicDNS and HTTPS Certificates.
2. On the Jetson, run `sudo tailscale serve --bg 8080`. Tailscale then forwards `https://<jetson>.<tailnet>.ts.net/` to `http://127.0.0.1:8080` with a certificate it manages. The setting survives reboots. `tailscale serve status` shows it, and `sudo tailscale serve reset` removes it.

The page shows an error until the dashboard node is running. The first HTTPS request after setup can take a few seconds while Tailscale gets the certificate.

## Implementation notes

- The HTTP server runs on its own threads (`ThreadingHTTPServer`). Updates reach the HTTP threads through one hub guarded by a condition variable, ordered by a single sequence number.
- HTTP threads never call rclpy. A POST queues a request and triggers a guard condition. The executor thread makes the service call and hands back the reply.
- Foxy differences handled in code: no `rclpy.try_shutdown`, no `domain_id` argument to `rclpy.init`, `Log.INFO` is a `bytes` constant, and one logging call site cannot log at two severities.

## Arena view (planned)

A top-down view of the arena, drawn in the browser on a `<canvas>`. The server sends raw data only.

| Data | Source | Sent as |
| --- | --- | --- |
| Zone bounds and exit poses | The controller's parameters, read once over its `get_parameters` service, so there is one source of truth | `arena` event on connect |
| Robot pose | `localization/pose`, throttled to 5 Hz | `pose` events |
| Viewpoints and which were attempted | `exploration/viewpoints`, plus the attempted count in the status | `viewpoints` event on each snapshot |
| Standee detections | `perception/standee_detections` | `detection` events, kept per run on the page |
| Occupancy grid | `/map`, optional, if the team wants walls | Downsampled cells on change |

The page draws in the `map` frame with x right and y up, scaled to fit the arena. It clears per-run layers when `run_id` changes.

## Tests

- `test/test_controller_flow.py`: the start conditions, stop in each phase, reset rules, ignoring clues from before a reset, and the status contents through a run.
- `test/test_dashboard.py`: status JSON, Tailscale address resolution and refusal, the hub, and the HTTP server against stand-in ROS nodes (page, snapshot, SSE stream, log filtering, commands, the header check, disabled commands, and a missing controller).
- `test/test_mock_mission.py`: a full mock run started through the real `mission/start` service.
- `first_responder_interfaces`: a late subscriber receives only the current `MissionStatus`.

## Open questions

1. Should Stop wait for the drive layer to confirm that the car is stationary? That needs an odometry or driver signal.
2. Is the gamepad adapter still wanted alongside the page? It would call the same services.
3. Can a laptop on Tailscale view the page during scored runs? The buttons stay unused then, because the rules forbid human commands during a run except the emergency stop.
