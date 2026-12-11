#!/usr/bin/env bash
# Navigation test on the REAL car, on an open, flat floor. THE CAR MOVES.
# The car drives navigation's plans through a SIMULATED course: the obstacles exist
# only in the map (virtual), so the floor stays empty and nothing can be hit. Watch
# the plan and the car in Foxglove (topics below) and check the car follows the plan.
# Localisation and Mapping are replaced by odom_localisation (ZED odometry + the
# virtual map), so the pose drifts: real position is checked with tape on the floor.
#
# It starts whatever of the car's own software is not running yet, and leaves
# running what already is: the micro-ROS agent (Arduino), car_control (driver) and
# the ZED. Mission control must NOT run (mock_mission sends the goals). It uses the
# car's ROS domain, which car_control's launch sets: ROS_DOMAIN_ID unset (0).
#
#   bash robot_test.sh check      # no motor: odometry, camera, TF, driver listening; then push the car by hand
#   bash robot_test.sh wheels     # car ON BLOCKS: wheels and steering go the right way?
#   bash robot_test.sh            # car at the start mark: the course's drills, one at a time
#   bash robot_test.sh drill left # one drill from the start mark (list: bash robot_test.sh drills)
#
# Courses (COURSE=...), the car always starts at (0, 0) facing +x:
#   open    (default) no virtual obstacles; a loop of quarter turns back to the start.
#           Needs TRACK (default 6 x 4.2 m).
#   detour  one virtual box 2 m ahead: drive past it, then come back round it to the start.
#           Needs about 6.5 x 4.5 m.
#   arena   the simulator's arena (SEED=1..) at full size, 6.38 x 9.72 m, from the shared zone
#           file: obstacles and standees are virtual, the start is the START_ZONE centre.
#           Drills: viewpoints like mission control (MAX_GOALS, default 3), then the exit.
#
# Foxglove (rosbridge on the car's domain), 3D panel, fixed frame "map":
#   /map (the virtual course)  /virtual_obstacles  /plan  /lookahead_point  /nav_markers
#   /localization/pose  /local_costmap/costmap ; after each goal the terminal prints how
#   far the car was from the plan ("plan follow: ...").
#   bash robot_test.sh stop       # stop navigation and send zero velocity (car software stays up)
#   bash robot_test.sh down       # also stop car_control and the micro-ROS agent (the ZED stays:
#                                 # Perception may use it; STOP_ZED=1 to stop it too)
#
# Ctrl+C at any time is the stop button: it cancels the goal, stops navigation
# and sends zero velocity. Still keep a hand near the car.
#
# Settings (environment):
#   TRACK="-2,-1,4,3.2"   free floor around the start mark, x_min,y_min,x_max,y_max (m):
#                         +x = the way the car faces at the start, +y = its left.
#                         Navigation never plans outside it.
#   MIRROR=1              open/detour: everything to the RIGHT instead of the left
#   SEED=1 MAX_GOALS=3    arena course
#   START_ZONE=red        the zone the car starts in (red, yellow, green, blue): (0, 0) is its
#                         centre; uses config/arena_zones_<colour>.yaml
#   ODOM_TOPIC=/zed/zed_node/odom  CLOUD_TOPIC=/zed/zed_node/point_cloud/cloud_registered  CMD_TOPIC=cmd_vel
#   DRILL_TIMEOUT=90      s before a drill is cancelled
#   CAR_DOMAIN=           ROS_DOMAIN_ID of the car (default: unset = 0, as car_control's launch)
#   CAR_WS=~/ros2_ws      workspace with car_control, zed_wrapper, micro_ros_agent (also /root/ros2_ws, /home/*/ros2_ws)
#   SERIAL_DEV=/dev/ttyACM0  ZED_MODEL=zed2i  ZED_WAIT=180 (s for the ZED to start)
#   ALLOW_NO_ZED=1        accept stand-in odometry/cloud topics without a ZED (wheels test on blocks only)
#   ZED_ARGS="..."        extra zed_camera.launch.py arguments (see: ros2 launch zed_wrapper zed_camera.launch.py --show-args)
#   CAMERA_X=0.30 CAMERA_Z=0.10   where the ZED sits from base_link (rear axle centre), m: ahead, up.
#                         Used only if nothing links the ZED's frame to base_link (MEASURE them).
#   PLANNING_WS=/opt/team/planning_test_ws   the workspace to use (as planning_test.sh)
# Results: ~/robot_test_results/<date-time>/

WS="${PLANNING_WS:-$HOME/planning_test_ws}"
COURSE="${COURSE:-open}"
TRACK_SET="${TRACK:-}"
MIRROR="${MIRROR:-0}"
SEED="${SEED:-1}"
START_ZONE="${START_ZONE:-red}"
MAX_GOALS="${MAX_GOALS:-3}"
OBSTACLES=""
ODOM_TOPIC="${ODOM_TOPIC:-/zed/zed_node/odom}"
CLOUD_TOPIC="${CLOUD_TOPIC:-/zed/zed_node/point_cloud/cloud_registered}"
CMD_TOPIC="${CMD_TOPIC:-cmd_vel}"
DRILL_TIMEOUT="${DRILL_TIMEOUT:-90}"
SERIAL_DEV="${SERIAL_DEV:-/dev/ttyACM0}"
ZED_MODEL="${ZED_MODEL:-zed2i}"   # the car has a ZED 2i
CAMERA_X="${CAMERA_X:-0.27}"; CAMERA_Z="${CAMERA_Z:-0.115}"   # measured 2026-12-11 (see scripts/start_robot.sh)
ZED_WAIT="${ZED_WAIT:-180}"   # s for the ZED to publish odometry (object detection makes it slow)
ZED_ARGS="${ZED_ARGS:-}"      # extra launch arguments for the ZED, e.g. a config file without object detection
POSE_SOURCE=odom   # "tf" when the ZED publishes map -> odom itself

# The car's domain: car_control.launch.py clears ROS_DOMAIN_ID, so everything must use 0.
# (Undo ~/rtest.sh / the planning test's isolated domain 42.)
if [ -n "${CAR_DOMAIN:-}" ]; then export ROS_DOMAIN_ID="$CAR_DOMAIN"; else unset ROS_DOMAIN_ID; fi
unset ROS_LOCALHOST_ONLY
# Ignore pip --user packages (~/.local): a newer numpy there breaks the system scipy
# (np.typeDict) that our nodes use. Only affects what this script starts.
export PYTHONNOUSERSITE=1
OUT="$HOME/robot_test_results/$(date +%Y%m%d-%H%M%S)"
CAR_MARGIN=0.35   # m: half the car's diagonal plus a little; goals keep this far inside TRACK

DISTRO="$(ls /opt/ros | head -n1)"
# shellcheck disable=SC1090
source "/opt/ros/$DISTRO/setup.bash"
for d in "${CAR_WS:-}" "$HOME/ros2_ws" /root/ros2_ws /home/*/ros2_ws; do   # car_control, zed_wrapper, micro_ros_agent
    # shellcheck disable=SC1090
    [ -n "$d" ] && [ -r "$d/install/setup.bash" ] && { source "$d/install/setup.bash"; CAR_WS="$d"; break; }
done

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
pass() { printf '  \033[32mPASS\033[0m %s\n' "$*"; echo "PASS,$*" >> "$OUT/summary.csv"; }
fail() { printf '  \033[31mFAIL\033[0m %s\n' "$*"; echo "FAIL,$*" >> "$OUT/summary.csv"; FAILS=$((FAILS + 1)); }
note() { printf '  note: %s\n' "$*"; echo "NOTE,$*" >> "$OUT/summary.csv"; }
ask()  { local r; read -r -p "  $1 " r < /dev/tty; echo "$r"; }
FAILS=0

# ---------------------------------------------------------------------- drills
# name  x  y  yaw(deg)  what to watch. Absolute, in the map frame: (0, 0, 0) is the start
# mark. The open loop is a rounded rectangle of left turns, radius 1.2 m (planning radius
# 1.08 m), that ends back on the start mark, so you can measure the drift there.
drill_def() {
    case "$1" in
        straight) echo "2.0 0.0 0    straight 2 m: no weaving, stops inside 0.30 m of the goal" ;;
        left)     echo "3.2 1.2 90   quarter turn left: one smooth arc, no stop-start" ;;
        uturn)    echo "2.0 2.4 180  second quarter turn: now facing back towards the start" ;;
        back)     echo "0.0 2.4 180  straight 2 m back" ;;
        down)     echo "-1.2 1.2 -90 third quarter turn" ;;
        home)     echo "0.0 0.0 0    last quarter turn onto the start mark: MEASURE THE DRIFT here" ;;
        detour)   echo "4.6 0.0 0    past the virtual box at x 2.0-2.4: swerve round it, back on the line" ;;
        return)   echo "0.0 0.0 180  turn round and come back past the box to the start mark (facing back)" ;;
        obstacle) echo "3.0 0.0 0    REAL box ~1.5 m ahead on the line: it should drive round it or stop" ;;
        mission)  echo "-   -   -    arena viewpoints, quickest first, like mission control (MAX_GOALS)" ;;
        exit)     echo "-   -   -    the arena's exit: exit clue sent, then into the exit zone" ;;
        *) return 1 ;;
    esac
}

setup_course() {
    case "$COURSE" in
        open)   DRILLS="straight left uturn back down home"; TRACK="${TRACK_SET:--2,-1,4,3.2}" ;;
        detour) DRILLS="detour return"; TRACK="${TRACK_SET:--1,-2,5.5,2.5}"
                OBSTACLES="2.0,-0.25,2.4,0.25" ;;
        arena)  DRILLS="mission exit"; arena_course || exit 1 ;;
        *)      echo "unknown COURSE '$COURSE' (open, detour, arena)"; exit 2 ;;
    esac
    if [ "$MIRROR" = 1 ] && [ "$COURSE" != arena ]; then
        TRACK="$(echo "$TRACK" | awk -F, '{print $1 "," (-$4) "," $3 "," (-$2)}')"
        OBSTACLES="$(echo "$OBSTACLES" | awk -F, 'NF==4 {print $1 "," (-$4) "," $3 "," (-$2)}')"
    fi
}

arena_course() {  # the simulator's arena SEED as virtual boxes, its viewpoints and exit
    local zones="$ZONES_FILE"
    python3 - "$zones" "$SEED" "$START_ZONE" > "$OUT/arena.txt" <<'PY' || { echo "arena generation failed:"; cat "$OUT/arena.txt"; return 1; }
import math, sys, yaml
from navigation_sim.sim_core import Vehicle, generate_arena, viewpoints
d = yaml.safe_load(open(sys.argv[1]))["/**"]["ros__parameters"]
zones = {k[:-len("_zone_bounds")]: tuple(v) for k, v in d.items() if k.endswith("_zone_bounds")}
a = generate_arena(zones, sys.argv[3], seed=int(sys.argv[2]))
x0, y0, x1, y1 = a.court
t = 0.2   # virtual walls just outside the court
walls = [(x0 - t, y0 - t, x1 + t, y0), (x0 - t, y1, x1 + t, y1 + t), (x0 - t, y0, x0, y1), (x1, y0, x1 + t, y1)]
f = lambda r: ",".join("%.3f" % v for v in r)
print("TRACK " + f((x0 - t, y0 - t, x1 + t, y1 + t)))
print("BOXES " + "; ".join(f(r) for r in a.solid + walls))
print("GOALS " + " ".join("%.3f,%.3f,%.4f" % p for p in viewpoints(a, Vehicle())))
e = d["%s_exit_pose" % a.exit_colour]
print("EXIT %s %.3f %.3f %.1f" % (a.exit_colour, e[0], e[1], math.degrees(e[2])))
print("INFO %d obstacles, %d standees, exit %s" % (len(a.obstacles), len(a.standees), a.exit_colour))
PY
    TRACK="$(grep '^TRACK ' "$OUT/arena.txt" | cut -d' ' -f2)"
    OBSTACLES="$(grep '^BOXES ' "$OUT/arena.txt" | cut -d' ' -f2-)"
    ARENA_GOALS="$(grep '^GOALS ' "$OUT/arena.txt" | cut -d' ' -f2-)"
    read -r _ EXIT_COLOUR EXIT_X EXIT_Y EXIT_YAW < <(grep '^EXIT ' "$OUT/arena.txt")
    echo "  arena seed $SEED: $(grep '^INFO ' "$OUT/arena.txt" | cut -d' ' -f2-), court $TRACK"
}

goal_of() {  # goal_of <name> -> "x y yaw" (mirrored if MIRROR=1)
    set -- $(drill_def "$1")
    if [ "$MIRROR" = 1 ]; then echo "$1 $(awk "BEGIN{print -($2)}") $(awk "BEGIN{print -($3)}")"
    else echo "$1 $2 $3"; fi
}

inside_track() {  # inside_track x y
    awk -v x="$1" -v y="$2" -v m="$CAR_MARGIN" -v t="$TRACK" 'BEGIN{
        split(t, b, ","); exit !(x - m >= b[1] && y - m >= b[2] && x + m <= b[3] && y + m <= b[4]) }'
}

# ---------------------------------------------------------------------- processes
LOC=""; NAV=""; BASE_TF=""; LOC_ARGS=()
OURS="first_responder_navigation/lib/first_responder_navigation/odom_localisation|launch first_responder_navigation navigation.launch.py"

zero_cmd() {  # send zero velocity for ~3 s (car_control keeps the last command otherwise)
    timeout 4 ros2 topic pub -r 20 "$CMD_TOPIC" geometry_msgs/msg/Twist "{}" >/dev/null 2>&1 &
    local z=$!
    sleep 3; kill "$z" 2>/dev/null; wait "$z" 2>/dev/null
}

stop_group() {  # stop_group <pid>: INT, then TERM, then KILL the whole process group
    [ -n "$1" ] || return 0
    kill -INT -- -"$1" 2>/dev/null
    for _ in $(seq 15); do kill -0 "$1" 2>/dev/null || break; sleep 1; done
    kill -TERM -- -"$1" 2>/dev/null; sleep 2
    kill -KILL -- -"$1" 2>/dev/null
    wait "$1" 2>/dev/null
}

stop_all() {
    [ -z "$NAV$LOC$BASE_TF" ] && return 0
    echo "  stopping: zero velocity, navigation, localisation ..."
    zero_cmd &
    local z=$!
    stop_group "$NAV"; NAV=""
    stop_group "$LOC"; LOC=""
    stop_group "$BASE_TF"; BASE_TF=""
    wait "$z" 2>/dev/null
    zero_cmd
    echo "  stopped (logs: $OUT)"
}

on_interrupt() { echo; echo "  STOP"; stop_all; summary; exit 130; }
trap on_interrupt INT TERM
trap stop_all EXIT

wait_for() {  # wait_for <regex> <logfile> <seconds>
    local end=$((SECONDS + $3))
    while [ $SECONDS -lt $end ]; do
        grep -qE "$1" "$2" 2>/dev/null && return 0
        grep -qE "Aborting bringup|process has died|ParamError|break CLAUDE.md rules|Traceback" "$2" 2>/dev/null && return 2
        sleep 1
    done
    return 1
}

# ---------------------------------------------------------------------- steps
preflight_env() {
    mkdir -p "$OUT"
    [ -f "$WS/install/setup.bash" ] || { echo "no build in $WS: run planning_test.sh build first"; exit 1; }
    # shellcheck disable=SC1091
    source "$WS/install/setup.bash"
    say "Real-car test (ROS $DISTRO, ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}, ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-0})"
    echo "  results: $OUT"
    if pgrep -f "navigation_sim|sim_world" >/dev/null; then
        fail "a simulator is running on this machine: stop it first (planning_test.sh clean)"; exit 1
    fi
    if pgrep -f "$OURS" >/dev/null; then
        fail "navigation or odom_localisation from an earlier run is still running: bash $0 stop"; exit 1
    fi
    if pgrep -f "mission_control/mission_controller" >/dev/null; then
        fail "mission_controller is running: stop it (it would send goals and set manual_control)"; exit 1
    fi
    ensure_car || exit 1
    ZONES_FILE="$WS/install/first_responder_navigation/share/first_responder_navigation/config/arena_zones_$START_ZONE.yaml"
    [ -f "$ZONES_FILE" ] || { echo "no zone file for START_ZONE=$START_ZONE: $ZONES_FILE (red, yellow, green, blue)"; exit 1; }
    write_config
}

# ---------------------------------------------------------------------- the car's own software
# Started only if not running; left running afterwards (the driver stops the car when
# cmd_vel goes quiet). "bash robot_test.sh down" stops them.
CAR_PROCS="micro_ros_agent|car_control.launch.py|car_control_test|joy_node"
ZED_PROCS="zed_camera.launch.py|zed_wrapper"   # stopped by "down" only with STOP_ZED=1

have_pkg() { ros2 pkg prefix "$1" >/dev/null 2>&1; }
# The daemon caches topics; one left from another domain or ROS_LOCALHOST_ONLY run shows a stale
# list, so ask the daemon first and ROS directly (no daemon) if it does not know the topic.
has_topic() {  # someone PUBLISHES <topic> (the topic list also shows topics with only subscribers)
    { timeout 10 ros2 topic list 2>/dev/null | grep -qx "$1" ||
        timeout 15 ros2 topic list --no-daemon 2>/dev/null | grep -qx "$1"; } || return 1
    timeout 10 ros2 topic info "$1" 2>/dev/null | grep -qE "Publisher count: [1-9]"
}
wait_topic() {  # wait_topic <topic> <seconds>
    local end=$((SECONDS + $2))
    while [ $SECONDS -lt $end ]; do has_topic "$1" && return 0; sleep 2; done
    return 1
}
start_car_part() {  # start_car_part <name> <command...>: own process group, log in $OUT
    local name=$1; shift
    setsid "$@" > "$OUT/$name.log" 2>&1 &
    echo "  started $name (log: $OUT/$name.log)"
}

odom_child_frame() {  # child_frame_id of one odometry message (the ZED's base frame)
    timeout 20 python3 - "$ODOM_TOPIC" <<'PY'
import sys, rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
rclpy.init()
n = rclpy.create_node("robot_test_frame_probe")
got = []
n.create_subscription(Odometry, sys.argv[1], got.append, qos_profile_sensor_data)
while not got:
    rclpy.spin_once(n, timeout_sec=0.5)
print(got[0].child_frame_id)
PY
}

tf_exists() {  # tf_exists <parent> <child>
    timeout 10 ros2 run tf2_ros tf2_echo "$1" "$2" 2>/dev/null | grep -q "Translation"   # ros2 run is slow on the Jetson
}

ensure_base_link() {  # navigation needs odom -> base_link; the ZED's frame is zed_camera_link
    # The ZED advertises its topics before tracking runs: wait for real odometry first.
    local cam="" end=$((SECONDS + ZED_WAIT))
    echo "  waiting for odometry messages on $ODOM_TOPIC (up to $ZED_WAIT s) ..."
    while [ -z "$cam" ] && [ $SECONDS -lt $end ]; do cam="$(odom_child_frame)"; done
    [ -n "$cam" ] || { fail "no message on $ODOM_TOPIC after $ZED_WAIT s: ZED tracking not running (check: ros2 topic hz $ODOM_TOPIC)"; return 1; }
    pass "odometry is arriving (ZED frame: $cam)"
    if tf_exists odom base_link; then pass "TF odom -> base_link"; return 0; fi
    [ "$cam" = base_link ] || LOC_ARGS+=(-p "camera_x:=$CAMERA_X")   # pose of the axle, not the camera
    if [ "$cam" != base_link ] && tf_exists odom "$cam"; then
        # The ZED publishes its TF: hang base_link CAMERA_X behind and CAMERA_Z below the camera.
        start_static "-$CAMERA_X" "-$CAMERA_Z" "$cam" base_link || return 1
        local end2=$((SECONDS + 20)) ok=1   # ros2 run starts slowly on the Jetson
        while [ $SECONDS -lt $end2 ]; do tf_exists odom base_link && { ok=0; break; }; sleep 1; done
        [ $ok = 0 ] || { fail "could not link $cam to base_link (log: $OUT/base_link_tf.log)"; return 1; }
        note "linked the ZED's $cam to base_link: camera ${CAMERA_X} m ahead, ${CAMERA_Z} m up (CAMERA_X/CAMERA_Z: measure them)"
    else
        # The ZED publishes no TF (e.g. Perception's launch: publish_tf:=false). odom_localisation
        # publishes odom -> base_link from the odometry, and base_link -> camera is static, so the
        # camera's frames (point cloud) hang under base_link.
        LOC_ARGS+=(-p publish_odom_tf:=true)
        if [ "$cam" != base_link ]; then
            start_static "$CAMERA_X" "$CAMERA_Z" base_link "$cam" || return 1
        fi
        note "the ZED publishes no TF: odom_localisation publishes odom -> base_link (camera ${CAMERA_X} m ahead, ${CAMERA_Z} m up: measure them)"
    fi
}

start_static() {  # start_static <x> <z> <parent> <child>: static transform for this run
    setsid ros2 run tf2_ros static_transform_publisher "$1" 0 "$2" 0 0 0 "$3" "$4" > "$OUT/base_link_tf.log" 2>&1 &
    BASE_TF=$!
    sleep 2
    kill -0 "$BASE_TF" 2>/dev/null || { fail "static transform $3 -> $4 exited (log: $OUT/base_link_tf.log)"; return 1; }
}

ensure_car() {
    say "The car's software (ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}, car workspace: ${CAR_WS:-none found})"
    ros2 daemon stop >/dev/null 2>&1; ros2 daemon start >/dev/null 2>&1   # fresh topic cache on this domain
    # 1. micro-ROS agent: the link to the Arduino
    if pgrep -f micro_ros_agent >/dev/null; then pass "micro-ROS agent already running"
    elif ! have_pkg micro_ros_agent; then fail "micro_ros_agent not found: start it yourself or set CAR_WS"; return 1
    elif [ ! -e "$SERIAL_DEV" ]; then fail "$SERIAL_DEV not found: is the Arduino plugged in? (SERIAL_DEV=...)"; return 1
    else
        start_car_part micro_ros_agent ros2 run micro_ros_agent micro_ros_agent serial --dev "$SERIAL_DEV"
        sleep 4
        pgrep -f micro_ros_agent >/dev/null && pass "micro-ROS agent started" \
            || { fail "micro-ROS agent exited:"; tail -5 "$OUT/micro_ros_agent.log"; return 1; }
    fi
    # 2. car_control: cmd_vel -> Arduino
    if pgrep -f "car_control_test" >/dev/null; then pass "car_control already running"
    elif ! have_pkg car_control; then fail "car_control not found: start it yourself or set CAR_WS"; return 1
    else
        start_car_part car_control ros2 launch car_control car_control.launch.py
        sleep 5
        pgrep -f "car_control_test" >/dev/null && pass "car_control started" \
            || { fail "car_control exited:"; tail -5 "$OUT/car_control.log"; return 1; }
    fi
    # 3. ZED: odometry, point cloud, TF
    if has_topic "$ODOM_TOPIC" && ! pgrep -f "zed_wrapper" >/dev/null; then
        # A stand-in (ros2 topic pub) or a stale topic, not the camera: navigation needs the real ZED.
        note "$ODOM_TOPIC exists but no zed_wrapper runs (stand-in left over? pkill -f 'ros2 topic pub')"
        if [ "${ALLOW_NO_ZED:-0}" = 1 ]; then pass "ALLOW_NO_ZED=1: using the stand-in topics (car on blocks only)"
        else fail "no real ZED: stop the stand-ins, or ALLOW_NO_ZED=1 for the wheels test on blocks"; return 1; fi
    elif has_topic "$ODOM_TOPIC"; then pass "ZED already running ($ODOM_TOPIC)"
    elif pgrep -f "zed_wrapper|zed_camera.launch.py" >/dev/null; then
        # Started earlier and still starting (object detection is slow): wait, don't start a second one.
        echo "  the ZED is running but $ODOM_TOPIC is not there yet: waiting up to $ZED_WAIT s ..."
        wait_topic "$ODOM_TOPIC" "$ZED_WAIT" && pass "ZED up" \
            || { fail "ZED running but no $ODOM_TOPIC after $ZED_WAIT s (other name? ODOM_TOPIC=...; or STOP_ZED=1 bash $0 down and retry)"; return 1; }
        sleep 5
    elif ! have_pkg zed_wrapper; then fail "zed_wrapper not found: start the ZED yourself or set CAR_WS"; return 1
    else
        # No map -> odom from the ZED: its map origin is not the start mark (it came out metres away),
        # so odom_localisation fixes the start itself.
        start_car_part zed ros2 launch zed_wrapper zed_camera.launch.py camera_model:="$ZED_MODEL" publish_map_tf:=false $ZED_ARGS
        echo "  waiting up to $ZED_WAIT s for the ZED (object detection makes the start slow) ..."
        wait_topic "$ODOM_TOPIC" "$ZED_WAIT" && pass "ZED started" \
            || { fail "no $ODOM_TOPIC after $ZED_WAIT s (the ZED is left running: run again to keep waiting):"; tail -8 "$OUT/zed.log"; return 1; }
        sleep 5   # let the first point clouds and TF arrive
    fi
    if wait_topic "$CLOUD_TOPIC" 30; then pass "point cloud $CLOUD_TOPIC"
    else
        fail "no $CLOUD_TOPIC after 30 s (CLOUD_TOPIC=...). The ZED's cloud topics:"
        timeout 15 ros2 topic list --no-daemon 2>/dev/null | grep -i cloud | sed 's/^/    /'
        return 1
    fi
    has_topic /mission/manual_control && note "/mission/manual_control exists: someone publishes it; car_control ignores cmd_vel while it is true"
    ensure_base_link || return 1
    # 4. Who owns map -> odom? The ZED wrapper publishes it by default (publish_map_tf).
    if timeout 6 ros2 run tf2_ros tf2_echo map odom 2>/dev/null | grep -q "Translation"; then
        POSE_SOURCE=tf
        note "the ZED publishes map -> odom: using its pose; resetting its tracking so the start mark is (0, 0)"
    else
        POSE_SOURCE=odom
        pass "nothing publishes map -> odom: odom_localisation will"
    fi
}

reset_zed_start() {  # POSE_SOURCE=tf: make the car's current pose the ZED map origin
    [ "$POSE_SOURCE" = tf ] || return 0
    if timeout 15 ros2 service call /zed/zed_node/reset_pos_tracking std_srvs/srv/Trigger 2>/dev/null | grep -q "success=True"; then
        sleep 2; pass "ZED tracking reset: the start mark is (0, 0)"
    else
        note "could not reset the ZED's tracking: (0, 0) is where the ZED started, not the start mark"
    fi
}

write_config() {
    # The installed robot.yaml with the car's topics; frames.odom stays "odom".
    local src="$WS/install/first_responder_navigation/share/first_responder_navigation/config/robot.yaml"
    CONFIG="$OUT/robot_track.yaml"
    awk -v odom="$ODOM_TOPIC" -v cloud="$CLOUD_TOPIC" -v cmd="$CMD_TOPIC" '
        /^[a-z_]+:/ { section = $1 }
        section == "topics:" && $1 == "odom:"        { print "  odom: " odom; next }
        section == "topics:" && $1 == "pointcloud:"  { print "  pointcloud: " cloud; next }
        section == "topics:" && $1 == "cmd_vel_out:" { print "  cmd_vel_out: " cmd; next }
        { print }' "$src" > "$CONFIG"
}

start_localisation() {
    # ROS parameters: map_bounds must be all floats; obstacles only when there are any.
    local bounds extra=()
    bounds="$(echo "$TRACK" | awk -F, '{printf "[%.3f, %.3f, %.3f, %.3f]", $1, $2, $3, $4}')"
    [ -n "$OBSTACLES" ] && extra=(-p "obstacles:='$OBSTACLES'")
    reset_zed_start
    setsid ros2 run first_responder_navigation odom_localisation --ros-args -p pose_source:="$POSE_SOURCE" \
        -p odom_topic:="$ODOM_TOPIC" -p map_bounds:="$bounds" "${extra[@]}" "${LOC_ARGS[@]}" \
        > "$OUT/localisation.log" 2>&1 &
    LOC=$!
    wait_for "start fixed|odometry origin" "$OUT/localisation.log" 30
    case $? in
        0) pass "stand-in localisation: the car's current position is the start (0, 0, facing +x)" ;;
        *) fail "odom_localisation did not start:"; tail -5 "$OUT/localisation.log"; return 1 ;;
    esac
    check_start_pose
}

check_start_pose() {  # the car must be near (0, 0) now: the ZED's own map frame can be far off
    local line="" end=$((SECONDS + 12))
    while [ -z "$line" ] && [ $SECONDS -lt $end ]; do
        line="$(grep -oE 'pose \(-?[0-9.]+, -?[0-9.]+' "$OUT/localisation.log" | tail -1)"; sleep 1
    done
    [ -n "$line" ] || { note "no pose report yet to check the start position"; return 0; }
    local x y; read -r x y <<< "$(echo "$line" | tr -d 'pose(,')"
    if awk -v x="$x" -v y="$y" 'BEGIN{ exit !(x * x + y * y > 0.25) }'; then
        fail "the car is at ($x, $y), not at the start (0, 0): the ZED's map frame is off."
        echo "    Restart the ZED without its map frame, then run again:"
        echo "      pkill -INT -f zed_camera.launch.py   (only if it is not Perception's ZED)"
        echo "      ros2 launch zed_wrapper zed_camera.launch.py camera_model:=$ZED_MODEL publish_map_tf:=false"
        return 1
    fi
    pass "pose at the start: ($x, $y)"
}

check_robot() {
    sleep 2
    ros2 run first_responder_navigation check_robot --robot-config "$CONFIG" | tee "$OUT/check_robot.txt"
    # "[FAIL]" lines, or a summary other than "0 FAIL, ..." (the summary itself contains "FAIL").
    if grep -qF "[FAIL" "$OUT/check_robot.txt" || ! grep -q "^0 FAIL" "$OUT/check_robot.txt"; then
        fail "check_robot found problems (above)"; return 1
    fi
    pass "check_robot: no FAIL"
}

start_navigation() {
    setsid ros2 launch first_responder_navigation navigation.launch.py \
        robot_config:="$CONFIG" arena_zones:="$ZONES_FILE" start_zone:="$START_ZONE" > "$OUT/navigation.log" 2>&1 &
    NAV=$!
    echo "  navigation starting (log: $OUT/navigation.log) ..."
    wait_for "Managed nodes are active" "$OUT/navigation.log" 120
    case $? in
        0) pass "navigation is up" ;;
        2) fail "navigation failed to start:"; grep -E "Aborting|died|ParamError|rules|ERROR" "$OUT/navigation.log" | head -8; return 1 ;;
        *) fail "navigation not up after 120 s"; tail -15 "$OUT/navigation.log"; return 1 ;;
    esac
    wait_for "localisation and camera healthy" "$OUT/navigation.log" 30
    case $? in
        0) pass "watchdog passes commands" ;;
        2) fail "a navigation node died:"; grep -E "process has died|Error:|Exception" "$OUT/navigation.log" | head -4 | cut -c1-200
           return 1 ;;
        *) fail "watchdog still blocking: $(grep 'stopping the car' "$OUT/navigation.log" | tail -1)"; return 1 ;;
    esac
}

bring_up() { start_localisation && check_robot && start_navigation; }

run_goal() {  # run_goal <label> <x> <y> <yawdeg> <timeout> [cancel_after]: 0 if SUCCEEDED
    # cancel_after counts from when navigation accepts the goal; the timeout also covers the
    # Python start, which takes many seconds on a busy Jetson.
    echo "  -> $1: goal ($2, $3, $4 deg)"
    local extra=(); [ -n "${6:-}" ] && extra=(--cancel-after "$6")
    timeout -s INT "$5" ros2 run first_responder_navigation mock_mission go "$2" "$3" "$4" --deg \
        --log "$OUT/drives.csv" "${extra[@]}" 2>&1 | tee -a "$OUT/drills.log"
    grep -q "SUCCEEDED" <(tail -3 "$OUT/drills.log")
}

run_special() {  # mission / exit drills of the arena course
    case "$1" in
        mission)
            [ -n "$ARENA_GOALS" ] || { fail "arena has no viewpoints"; return; }
            timeout -s INT $((DRILL_TIMEOUT * MAX_GOALS)) ros2 run first_responder_navigation mock_mission run \
                --goals "$ARENA_GOALS" --max-goals "$MAX_GOALS" --log "$OUT/drives.csv" 2>&1 | tee -a "$OUT/drills.log"
            local ok; ok=$(grep -c "SUCCEEDED" <(tail -$((MAX_GOALS * 12)) "$OUT/drills.log"))
            [ "$ok" -ge "$MAX_GOALS" ] && pass "mission: $ok/$MAX_GOALS viewpoints reached" \
                || fail "mission: $ok/$MAX_GOALS viewpoints reached" ;;
        exit)
            local n; n=$(case "$EXIT_COLOUR" in red) echo 1;; blue) echo 2;; green) echo 3;; yellow) echo 4;; esac)
            echo "  sending exit clue: $EXIT_COLOUR (lifts that zone's keep-out)"
            timeout 4 ros2 topic pub -r 2 perception/exit_clue first_responder_interfaces/msg/ExitClue "{color: $n}" >/dev/null 2>&1
            run_goal "exit" "$EXIT_X" "$EXIT_Y" "$EXIT_YAW" "$DRILL_TIMEOUT" \
                && pass "exit: navigation reached the $EXIT_COLOUR exit" || fail "exit: did not reach the $EXIT_COLOUR exit" ;;
    esac
}

run_drill() {  # run_drill <name>
    local spec; spec="$(drill_def "$1")" || { echo "unknown drill '$1' (bash $0 drills)"; return 1; }
    if [ "$1" = mission ] || [ "$1" = exit ]; then
        say "Drill: $1   ($(echo "$spec" | cut -c14-))"
        [ "$COURSE" = arena ] || { note "skipped $1: only for COURSE=arena"; return 0; }
        local r; r="$(ask "floor clear and someone near the car? [Enter] go, s skip, q quit:")"
        case "$r" in s*) note "skipped $1"; return 0 ;; q*) return 2 ;; esac
        run_special "$1"
        r="$(ask "did the car follow the plan in Foxglove (smooth, sensible)? [y/n + comment]:")"
        case "$r" in n*|N*) fail "$1 looked wrong: $r" ;; *) pass "$1 looked right${r:+: $r}" ;; esac
        return 0
    fi
    set -- "$1" $(goal_of "$1")
    local name=$1 x=$2 y=$3 yaw=$4 what
    what="$(drill_def "$name" | cut -d' ' -f4- | sed 's/^ *//')"
    say "Drill: $name   ($what)"
    if ! inside_track "$x" "$y"; then
        note "skipped $name: goal ($x, $y) is not $CAR_MARGIN m inside TRACK=$TRACK"; return 0
    fi
    local r; r="$(ask "path clear and someone near the car? [Enter] go, s skip, q quit:")"
    case "$r" in s*) note "skipped $name"; return 0 ;; q*) return 2 ;; esac
    zero_cmd >/dev/null 2>&1 &   # nothing: just makes sure the driver has a fresh zero before the goal
    wait $! 2>/dev/null
    if run_goal "$name" "$x" "$y" "$yaw" "$DRILL_TIMEOUT"; then pass "$name: navigation reached the goal"
    else fail "$name: navigation did not reach the goal (see $OUT/drills.log)"; fi
    r="$(ask "did the car follow the plan in Foxglove (smooth, sensible path)? [y/n + comment]:")"
    case "$r" in n*|N*) fail "$name looked wrong: $r" ;; *) pass "$name looked right${r:+: $r}" ;; esac
}

estimate_course() {
    say "Estimates for the course (no motion): Cost Service on the car"
    local goals="" g
    if [ "$COURSE" = arena ]; then goals="$ARENA_GOALS"; fi
    for d in $DRILLS; do
        [ "$d" = mission ] || [ "$d" = exit ] && continue
        set -- $(goal_of "$d")
        g="$1,$2,$(awk "BEGIN{printf \"%.4f\", $3 * 3.14159265 / 180}")"
        goals="$goals $g"
    done
    timeout 60 ros2 run first_responder_navigation mock_mission tour --goals "${goals# }" 2>&1 | tee "$OUT/estimate.txt"
    grep -q "total" "$OUT/estimate.txt" && pass "Cost Service answered for the course" \
        || fail "no estimate for the course (Cost Service?)"
}

summary() {
    [ -f "$OUT/summary.csv" ] || return 0
    say "Summary: $FAILS FAIL   (results: $OUT)"
    echo "  car_control, the ZED and the micro-ROS agent stay running (bash $0 down stops car_control and the agent)"
    grep -E "^(FAIL|NOTE)" "$OUT/summary.csv" | sed 's/^/  /'
    [ -f "$OUT/drives.csv" ] && echo "  drives (time, goal x, y, yaw, estimate s, actual s, ok): $OUT/drives.csv"
}

odom_pose() {  # one odometry message -> "x y yaw" (Foxy's "ros2 topic echo" has no --once)
    timeout 20 python3 - "$ODOM_TOPIC" <<'PY'
import math, sys, rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
rclpy.init()
n = rclpy.create_node("robot_test_odom_probe")
got = []
n.create_subscription(Odometry, sys.argv[1], got.append, qos_profile_sensor_data)
while not got:
    rclpy.spin_once(n, timeout_sec=0.5)
p, q = got[0].pose.pose.position, got[0].pose.pose.orientation
print("%.3f %.3f %.4f" % (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))))
PY
}

push_test() {  # odometry moves the right way when the car is pushed forward by hand
    say "Push test: odometry direction (optional, the motor is not used)"
    [ "$(ask "push the car by hand now? [y/N]:")" = y ] || { note "push test skipped"; return 0; }
    local a b
    a="$(odom_pose)" || { fail "push test: no message on $ODOM_TOPIC"; return 1; }
    ask "push the car about 50 cm STRAIGHT FORWARD (camera first), then press Enter:" >/dev/null
    b="$(odom_pose)" || { fail "push test: no message on $ODOM_TOPIC"; return 1; }
    local res; res="$(awk -v a="$a" -v b="$b" 'BEGIN{ split(a, p); split(b, q)
        dx = q[1] - p[1]; dy = q[2] - p[2]; c = cos(p[3]); s = sin(p[3])
        fwd = dx * c + dy * s; side = -dx * s + dy * c
        printf "%.2f %.2f", fwd, side }')"
    local fwd side; read -r fwd side <<< "$res"
    echo "  odometry moved ${fwd} m forward, ${side} m sideways (left +)"
    if awk -v f="$fwd" -v s="$side" 'BEGIN{ exit !(f > 0.25 && f < 0.9 && s < 0.15 && s > -0.15) }'; then
        pass "push test: odometry follows the car forward (${fwd} m)"
    else
        fail "push test: expected about +0.5 m forward and ~0 sideways, got ${fwd} m forward, ${side} m sideways (axes or base frame wrong?)"
    fi
}

cmd_check() {
    preflight_env
    setup_course
    start_localisation && check_robot && push_test
    stop_all
}

cmd_wheels() {
    preflight_env
    COURSE=open; setup_course
    TRACK="-3,-3,4,3"   # room for the left and right goals: on blocks the car never gets there
    say "Wheels-up test: the car must be ON BLOCKS, wheels clear of the ground"
    [ "$(ask "car on blocks? [y/N]:")" = y ] || { echo "  not on blocks: stopping"; exit 1; }
    bring_up || return 1
    # Odometry does not move on blocks, so navigation keeps asking; each goal is cancelled 6 s
    # after navigation accepted it (60 s limit for the whole step, Python starts slowly).
    run_goal "forward" 2.0 0.0 0 60 6
    local r; r="$(ask "did the wheels turn FORWARD (car would drive towards its camera)? [y/n]:")"
    [ "${r:0:1}" = y ] && pass "forward is forward" || fail "wheels: forward command did not drive forward: $r"
    run_goal "left" 1.2 1.2 90 60 6
    r="$(ask "did the front wheels steer LEFT? [y/n]:")"
    [ "${r:0:1}" = y ] && pass "left is left" || fail "steering: left command did not steer left: $r"
    run_goal "right" 1.2 -1.2 -90 60 6
    r="$(ask "did the front wheels steer RIGHT? [y/n]:")"
    [ "${r:0:1}" = y ] && pass "right is right" || fail "steering: right command did not steer right: $r"
    r="$(ask "did the wheels STOP within ~1 s after each goal was cancelled? [y/n]:")"
    [ "${r:0:1}" = y ] && pass "car stops when commands stop" || fail "car kept going after the goal was cancelled: $r"
}

cmd_track() {
    preflight_env
    setup_course
    say "Course '$COURSE': floor $TRACK (m around the start mark)${OBSTACLES:+, virtual obstacles}"
    echo "  Mark the floor under the car's rear axle (base_link) and its heading: that is (0, 0, 0)."
    echo "  Open Foxglove now (topics at the top of this script) to watch the plan."
    [ "$(ask "car on the start mark, facing +x, floor clear? [y/N]:")" = y ] || exit 1
    bring_up || return 1
    estimate_course
    for d in $DRILLS; do
        run_drill "$d"; [ $? = 2 ] && return 0
    done
    [ "$COURSE" = arena ] && return 0
    say "Drift at the start mark"
    local r; r="$(ask "distance from the rear axle to the start mark, cm (Enter to skip):")"
    [ -n "$r" ] && note "drift after the loop: $r cm (pose said the car was on the mark)"
    r="$(ask "heading error at the start mark, deg (Enter to skip):")"
    [ -n "$r" ] && note "heading drift after the loop: $r deg"
    echo "  For the obstacle drill, put the car back on the start mark: the pose is not reset."
    r="$(ask "run the obstacle drill? [y/N]:")"
    [ "${r:0:1}" = y ] && run_drill obstacle
}

cmd_drill() {
    drill_def "$1" >/dev/null || { echo "unknown drill '$1'"; cmd_list; exit 2; }
    preflight_env
    setup_course
    [ "$(ask "car on the start mark, facing +x, track clear? [y/N]:")" = y ] || exit 1
    bring_up || return 1
    run_drill "$1"
}

cmd_list() {
    echo "drills (goal x y yaw-deg from the start mark; MIRROR=1 flips y and yaw):"
    for d in straight left uturn back down home detour return obstacle mission exit; do printf '  %-9s %s\n' "$d" "$(drill_def "$d")"; done
}

case "${1:-track}" in
    check)  cmd_check ;;
    wheels) cmd_wheels ;;
    track)  cmd_track ;;
    drill)  cmd_drill "$2" ;;
    drills) cmd_list; exit 0 ;;
    stop)   mkdir -p "$OUT"; pkill -INT -f "$OURS"; zero_cmd; sleep 2; pkill -KILL -f "$OURS"
            pkill -INT -f "controller_server|planner_server|bt_navigator|recoveries_server|lifecycle_manager|localisation_watchdog|keepout_mask|cost_service" 2>/dev/null
            zero_cmd; echo "stopped and sent zero velocity on $CMD_TOPIC"; trap - EXIT; exit 0 ;;
    down)   mkdir -p "$OUT"; pkill -INT -f "$OURS"; zero_cmd; sleep 2; pkill -KILL -f "$OURS"
            pkill -INT -f "controller_server|planner_server|bt_navigator|recoveries_server|lifecycle_manager|localisation_watchdog|keepout_mask|cost_service" 2>/dev/null
            zero_cmd; sleep 1
            procs="$CAR_PROCS"; [ "${STOP_ZED:-0}" = 1 ] && procs="$CAR_PROCS|$ZED_PROCS"
            pkill -INT -f "$procs"; sleep 5; pkill -KILL -f "$procs"
            if [ "${STOP_ZED:-0}" = 1 ]; then echo "stopped navigation, car_control, the micro-ROS agent and the ZED"
            else echo "stopped navigation, car_control and the micro-ROS agent; the ZED keeps running (STOP_ZED=1 to stop it)"; fi
            trap - EXIT; exit 0 ;;
    *)      sed -n '2,50p' "$0"; exit 2 ;;
esac
stop_all
trap - EXIT
summary
exit $((FAILS > 0))
