#!/usr/bin/env bash
# Bring-up of the full stack on the car.
#   bash start_robot.sh run      the real run: every part, motors live; logs + PIDs in run_logs/<time>_run/
#   bash start_robot.sh bench    everything EXCEPT the Arduino link and the driver: the car cannot move
#                                (no Arduino needed); logs in run_logs/<time>_bench/
#   bash start_robot.sh up       same as run
#   bash start_robot.sh status   which parts are still alive
#   bash start_robot.sh down     zero cmd_vel, then stop every part this script started (by PID)
#
# TF tree (one publisher per link, as navigation's robot_test.sh does it):
#   map -(localization, tf_mode map_to_odom)-> odom -(ZED)-> zed_camera_link -(static)-> base_link
# CAMERA_X / CAMERA_Z: camera position ahead of / above base_link, in metres (measured, see below).
set -u
WS=/home/nvidia/rc_prod_ws
RUNS=$WS/run_logs
WEIGHTS="${WEIGHTS:-/home/nvidia/perception_ws/models/v2_synth_best.engine}"
# Starting map for live_map: the hard-coded arena map (no premapping in the real run).
PRIOR_MAP="${PRIOR_MAP:-/home/nvidia/map/arena_map.yaml}"
# Zones for mission_control and navigation: the repo's arena_zones.yaml (red-corner frame since PR #12).
ZONES="${ZONES:-$WS/install/first_responder_navigation/share/first_responder_navigation/config/arena_zones.yaml}"
# Camera (measured 2026-12-11): lens centre 13 cm above the floor, camera at the front of the car.
# zed_camera_link is the camera's bottom (ZED 2i URDF: lens centre = link + 1.5 cm), so it is
# 11.5 cm above the floor (base_link plane). Forward: the car front is 0.285 m ahead of base_link
# (robot.yaml footprint); the camera body is ~3 cm deep, so its link is ~0.27 m ahead.
CAMERA_X="${CAMERA_X:-0.27}"; CAMERA_Z="${CAMERA_Z:-0.115}"
HERE="$(cd "$(dirname "$0")" && pwd)"   # bench_sample.sh and bench_zed_override.yaml live here
SERIAL_DEV="${SERIAL_DEV:-/dev/ttyACM0}"

env_setup() {
  set +u
  source /opt/ros/foxy/setup.bash
  source /home/nvidia/ros2_ws/install/local_setup.bash        # zed_wrapper (and an older car_control)
  source /home/nvidia/microros_ws/install/local_setup.bash    # micro_ros_agent
  source "$WS/install/local_setup.bash"                       # this repo, overlays car_control
  set -u
  unset ROS_DOMAIN_ID ROS_LOCALHOST_ONLY                      # the car's domain is 0
  # ~/.local has numpy 1.24.4 (installed with pyzed/onnx/torch). It breaks the system scipy 1.3.3
  # (localization, live_map) and TensorRT 8.5's Python bindings (np.bool). The system numpy 1.17.4
  # works with all of them, so ignore the user site-packages for the whole stack.
  export PYTHONNOUSERSITE=1
  # numpy uses OpenBLAS (pthread build). Its idle worker threads spin in sched_yield: live_map ran
  # at ~210-260 % CPU while its own work took ~20 ms a frame. One BLAS thread per process stops that.
  export OPENBLAS_NUM_THREADS=1
}

start() {  # name cmd...   own process group, so "down" stops launch files and their children
  local name=$1; shift
  setsid nohup "$@" >"$LOG/$name.log" 2>&1 < /dev/null &
  echo "$name $!" >> "$LOG/pids"
  printf '  %-12s pid %s\n' "$name" "$!"
}

wait_topic() {  # topic seconds
  local end=$((SECONDS + $2))
  while [ $SECONDS -lt $end ]; do
    ros2 topic list 2>/dev/null | grep -qx "$1" && return 0
    sleep 2
  done
  return 1
}

up() {  # mode: run | bench
  local mode=$1
  if [ -e "$RUNS/latest/pids" ] && status >/dev/null 2>&1; then
    echo "A stack from $(readlink "$RUNS/latest") is still running: bash $0 down first."; exit 1
  fi
  LOG=$RUNS/$(date +%Y%m%d_%H%M%S)_$mode; mkdir -p "$LOG"; ln -sfn "$LOG" "$RUNS/latest"
  env_setup
  if [ "$mode" = run ]; then
    [ -e "$SERIAL_DEV" ] || { echo "No Arduino at $SERIAL_DEV"; exit 1; }
  fi
  [ -r "$WEIGHTS" ] || { echo "No weights at $WEIGHTS"; exit 1; }
  # A pull without a rebuild runs the old code (2026-12-11: the car still had the old steering).
  local newer
  newer=$(find "$WS/src" \( -name '*.cpp' -o -name '*.py' -o -name '*.yaml' -o -name '*.xml' \) \
          -newer "$WS/install/car_control/lib/car_control/car_control_test" 2>/dev/null | head -3)
  [ -z "$newer" ] || echo "WARNING: sources newer than the build (cd $WS && colcon build), e.g.:"$'\n'"$newer"
  # Copy the map into the run folder. If its yaml names an image that is not there (~/map's
  # arena_map.yaml says arena_map_noisy.pgm, the file is arena_map.pgm), use the .pgm next to it.
  mkdir -p "$LOG/prior_map"
  local src_dir img
  src_dir=$(dirname "$PRIOR_MAP")
  img=$(sed -n 's/^image: *//p' "$PRIOR_MAP")
  [ -r "$src_dir/$img" ] || img=$(basename "${PRIOR_MAP%.yaml}.pgm")
  [ -r "$src_dir/$img" ] || { echo "No map image for $PRIOR_MAP"; exit 1; }
  cp "$src_dir/$img" "$LOG/prior_map/map.pgm"
  sed 's/^image: .*/image: map.pgm/' "$PRIOR_MAP" > "$LOG/prior_map/map.yaml"
  PRIOR_MAP="$LOG/prior_map/map.yaml"
  if [ "$mode" = run ]; then echo "MODE: RUN - motors live, the car will drive on Start"
  else echo "MODE: BENCH - no Arduino link or driver, the car cannot move"; fi
  echo "Logs: $LOG"
  echo "Map:  $PRIOR_MAP (from $src_dir/$img)"
  start tegrastats tegrastats --interval 1000 --logfile "$LOG/tegrastats.log"
  start sampler    bash "$HERE/bench_sample.sh" "$LOG/processes.csv"   # per-process CPU/RAM every 5 s
  echo "Hardware:"
  if [ "$mode" = run ]; then
    start agent      ros2 run micro_ros_agent micro_ros_agent serial --dev "$SERIAL_DEV"
    # The driver alone: car_control.launch.py also starts joy_node, which the live run does not use
    # (Mission Control grants manual mode through mission/manual_control; no gamepad = stop).
    start car_control ros2 run car_control car_control_test --ros-args -r __node:=car_control_node
  else
    echo "  (bench: no micro_ros_agent, no car_control - cmd_vel reaches nothing)"
  fi
  start zed        ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2i publish_map_tf:=false \
                   ros_params_override_path:="$HERE/bench_zed_override.yaml"   # ZED object detection off
  start base_tf    ros2 run tf2_ros static_transform_publisher "-$CAMERA_X" 0 "-$CAMERA_Z" 0 0 0 zed_camera_link base_link
  echo "Waiting for ZED odometry (up to 180 s)..."
  if ! wait_topic /zed/zed_node/odom 180; then echo "ZED did not start: see $LOG/zed.log"; fi
  # The flashed firmware connects only at boot (2026-12-11: no session after an agent restart,
  # so cmd_vel reached the driver but never the servos). Resetting the Arduino reconnects it.
  if [ "$mode" = run ] && ! grep -q "session established" "$LOG/agent.log" 2>/dev/null; then
    echo "WARNING: the Arduino has not connected to the micro-ROS agent: the car will NOT move."
    echo "         Press the Arduino's RESET button now, then check: grep 'session established' $LOG/agent.log"
  fi
  echo "Autonomy:"
  # No start pose here: declare the start zone and heading on the dashboard. Mission Control sends
  # it on initialpose (localization re-initialises from it) and refuses Start until it is declared.
  start localization ros2 launch car_localization localization.launch.py
  start mapping    ros2 launch mapping_package live_map.launch.py map:="$PRIOR_MAP" output_dir:="$LOG/live_map"
  start navigation ros2 launch first_responder_navigation navigation.launch.py distro:=foxy arena_zones:="$ZONES"
  start perception ros2 launch yolo_perception perception.launch.py weights:="$WEIGHTS"
  start mission    ros2 run mission_control mission_controller --ros-args --params-file "$ZONES"
  start dashboard  ros2 launch mission_control dashboard.launch.py host:=tailscale   # reachable from the laptop
  echo "Up. Status: bash $0 status    Stop: bash $0 down"
  echo "Next: open http://$(tailscale ip -4 2>/dev/null | head -1):8080, DECLARE the start zone and heading"
  echo "      (the car must stand in that zone), then press Start. Start is refused until declared."
}

status() {
  local f=$RUNS/latest/pids alive=0
  [ -e "$f" ] || { echo "Nothing started"; return 1; }
  while read -r name pid; do
    if kill -0 "$pid" 2>/dev/null; then printf '  %-12s alive  (pid %s)\n' "$name" "$pid"; alive=1
    else printf '  %-12s DEAD   (pid %s, see %s.log)\n' "$name" "$pid" "$name"; fi
  done < "$f"
  [ $alive = 1 ]
}

down() {
  local f=$RUNS/latest/pids
  [ -e "$f" ] || { echo "Nothing started"; return 0; }
  env_setup
  echo "Zero cmd_vel..."
  timeout 5 ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist '{}' >/dev/null 2>&1
  tac "$f" | while read -r name pid; do
    kill -INT -- "-$pid" 2>/dev/null && printf '  %-12s stopping\n' "$name"
  done
  sleep 5
  tac "$f" | while read -r name pid; do
    kill -0 -- "-$pid" 2>/dev/null && { kill -KILL -- "-$pid"; printf '  %-12s killed\n' "$name"; }
  done
  mv "$f" "$f.stopped"
  echo "Stopped. Logs stay in $(readlink "$RUNS/latest")"
}

case "${1:-}" in
  up|run) up run ;;
  bench) up bench ;;
  status) status ;;
  down) down ;;
  *) echo "usage: bash $0 run|bench|status|down   (up = run)"; exit 2 ;;
esac
