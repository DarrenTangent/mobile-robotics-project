#!/usr/bin/env bash
# Planning test on the car's Jetson, all in one terminal. The car does not move:
# navigation_sim stands in for the camera, map, localisation and car.
#
#   bash planning_test.sh build      # first time: clone + build into ~/planning_test_ws
#   bash planning_test.sh            # run test 1 (mission control) and test 2 (benchmark)
#   bash planning_test.sh bench      # only test 2
#   bash planning_test.sh mission    # only test 1
#   SEED=3 bash planning_test.sh     # another simulated arena
#   START_ZONE=blue bash planning_test.sh   # start in another zone (red, yellow, green, blue)
#   bash planning_test.sh sweep      # mission test from all 4 start zones x seeds 1 2 (~1 h)
#   SWEEP_ZONES="red blue" SWEEP_SEEDS="1 2 3" bash planning_test.sh sweep
#   PLANNING_WS=/opt/team/planning_test_ws bash planning_test.sh ...   # use the shared workspace
#   bash planning_test.sh clean      # stop simulators / Nav2 left over from an interrupted run
#
# Everything runs on ROS_DOMAIN_ID 42 with ROS_LOCALHOST_ONLY=1, so nothing here can
# reach the real car's driver. Logs and results go to ~/planning_test_results/.

WS="${PLANNING_WS:-$HOME/planning_test_ws}"   # shared copy: PLANNING_WS=/opt/team/planning_test_ws
OUT="$HOME/planning_test_results"
REPO="https://github.com/DarrenTangent/mobile-robotics-project.git"
SEED="${SEED:-1}"
START_ZONE="${START_ZONE:-red}"
MISSION_TIMEOUT="${MISSION_TIMEOUT:-420}"   # s to wait for the simulated run to end
export ROS_LOCALHOST_ONLY=1
# Ignore pip --user packages (~/.local): a newer numpy there breaks the system scipy
# (np.typeDict) that our nodes use. Only affects what this script starts.
export PYTHONNOUSERSITE=1
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"

DISTRO="$(ls /opt/ros | head -n1)"
# shellcheck disable=SC1090
source "/opt/ros/$DISTRO/setup.bash"
mkdir -p "$OUT"

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
pass() { printf '  \033[32mPASS\033[0m %s\n' "$*"; }
fail() { printf '  \033[31mFAIL\033[0m %s\n' "$*"; FAILS=$((FAILS + 1)); }
FAILS=0

build() {
    say "Building into $WS (ROS $DISTRO)"
    mkdir -p "$WS/src"
    cd "$WS/src" || exit 1
    # Both from main by default: everything is merged there and it is what the car runs.
    # MISSION_BRANCH=... NAV_BRANCH=... to test other branches.
    for pair in "mission ${MISSION_BRANCH:-main}" "nav ${NAV_BRANCH:-main}"; do
        set -- $pair
        if [ -d "$1" ]; then
            git -C "$1" fetch -q origin && git -C "$1" checkout -q "$2" && git -C "$1" pull -q --ff-only
        else
            git clone -b "$2" "$REPO" "$1"
        fi || { echo "could not update $1 to $2 (local changes there? git -C $WS/src/$1 status)"; exit 1; }
        echo "  $1: $(git -C "$1" log -1 --format='%h %s' | cut -c1-70)"
    done
    cd "$WS" || exit 1
    colcon build --base-paths src/mission/first_responder_interfaces src/mission/mission_control \
        src/mission/mapping_package \
        src/nav/navigation_stack/first_responder_navigation src/nav/navigation_stack/navigation_sim \
        src/nav/navigation_stack/vehicle_calibration || exit 1
    say "Build done"
}

wait_for() {  # wait_for <regex> <logfile> <seconds>
    local end=$((SECONDS + $3))
    while [ $SECONDS -lt $end ]; do
        grep -qE "$1" "$2" 2>/dev/null && return 0
        grep -qE "Aborting bringup|process has died|ParamError|break CLAUDE.md rules" "$2" 2>/dev/null && return 2
        sleep 2
    done
    return 1
}

start_sim() {  # start_sim <with_mission true|false> <logfile>
    if leftovers; then
        fail "a simulator from an earlier run is still running: bash $0 clean"
        pgrep -af "$TEST_PROCS" | head -5 | sed 's/^/         /'
        return 1
    fi
    # Own process group (setsid), so stop_sim can stop the launch and every node it started.
    # The run's zone file: Mapping's court frame ((0,0) = red corner) with the real sheets (0.76 x 1.07).
    local zones="$WS/install/first_responder_navigation/share/first_responder_navigation/config/arena_zones.yaml"
    [ -f "$zones" ] || { fail "no zone file: $zones"; return 1; }
    setsid ros2 launch navigation_sim sim.launch.py seed:="$SEED" with_mission:="$1" arena_zones:="$zones" \
        start_zone:="$START_ZONE" > "$2" 2>&1 &
    SIM=$!
    echo "  simulator + navigation starting (log: $2) ..."
    wait_for "Managed nodes are active" "$2" 120
    case $? in
        0) pass "navigation is up" ;;
        2) fail "navigation failed to start:"; grep -E "Aborting|died|ParamError|rules|ERROR" "$2" | head -8; return 1 ;;
        *) fail "navigation not up after 120 s"; tail -15 "$2"; return 1 ;;
    esac
    wait_for "localisation and camera healthy" "$2" 30 && pass "watchdog passes commands" \
        || fail "watchdog still blocking: $(grep 'stopping the car' "$2" | tail -1)"
    wait_for "keep-out zones" "$2" 30 && pass "keep-out mask published: $(grep -o 'keep-out zones: .*' "$2" | tail -1)" \
        || fail "no keep-out mask"
}

stop_sim() {
    # Background jobs in a script ignore SIGINT, so a plain "kill -INT" + "wait" could hang
    # forever. Stop the whole group, wait up to 20 s, then force it.
    [ -n "${SIM:-}" ] || return 0
    kill -INT -- -"$SIM" 2>/dev/null
    for _ in $(seq 20); do kill -0 "$SIM" 2>/dev/null || break; sleep 1; done
    kill -TERM -- -"$SIM" 2>/dev/null; sleep 2
    kill -KILL -- -"$SIM" 2>/dev/null
    wait "$SIM" 2>/dev/null
    SIM=""
    clean_nodes
}

# Only what the simulator launch starts: the launch itself, the simulator, our navigation nodes
# and the mission controller. Never the dashboard, rosbridge, or the car's own nodes.
TEST_PROCS="launch navigation_sim|$WS/install/navigation_sim/|$WS/install/first_responder_navigation/lib/|$WS/install/mission_control/lib/mission_control/mission_controller"   # only ours, not other workspaces
leftovers() { pgrep -f "$TEST_PROCS" >/dev/null; }
clean_nodes() {
    pkill -INT -f "$TEST_PROCS" 2>/dev/null; sleep 3
    pkill -KILL -f "$TEST_PROCS" 2>/dev/null
    # Nav2 servers run from /opt/ros; stop the ones on this test's domain only via their launch group above.
    sleep 1
}

test_bench() {
    say "Test 2: how much planning the Jetson can do (seed $SEED)"
    local log="$OUT/bench_sim.log"
    start_sim false "$log" || { stop_sim; return; }
    ros2 run first_responder_navigation check_robot | tee "$OUT/check_robot.txt" | grep -E "FAIL|WARN" | head -10
    ros2 run first_responder_navigation bench_planning --sizes 1 5 10 20 50 --csv "$OUT/bench.csv" \
        | tee "$OUT/bench.txt"
    stop_sim
    say "Test 2 verdict"
    awk -F, '$1=="exit_round" && $6=="NO" {print $2}' "$OUT/bench.csv" | while read -r n; do
        echo "  FAIL-RISK: mission control's exit round with $n viewpoints took over 1 s"; done
    awk -F, '$1=="estimates" && $3=="new start" && $6=="NO" {print $2}' "$OUT/bench.csv" | while read -r n; do
        echo "  note: $n estimates from a new start took over 1 s"; done
    local t10
    t10=$(awk -F, '$1=="tour_table" && $2==10 {print $4}' "$OUT/bench.csv")
    if [ -n "$t10" ]; then
        awk "BEGIN{exit !($t10 <= 1.0)}" && pass "best-order table for 10 goals: ${t10} s (fits mission control's 1 s)" \
            || echo "  note: best-order table for 10 goals: ${t10} s (> 1 s: only matters if mission control plans full routes)"
    fi
    local med
    med=$(awk -F, '$1=="plan" && $3=="ok" {print $4}' "$OUT/bench.csv" | sort -n \
          | awk '{a[NR]=$1} END{if (NR) print a[int((NR+1)/2)]}')
    if [ -n "$med" ]; then
        awk "BEGIN{exit !($med <= 1.0)}" && pass "median route plan ${med} s (< 1 s replanning)" \
            || fail "median route plan ${med} s (> 1 s: the planner falls behind)"
    else
        fail "no route planned successfully"
    fi
}

test_mission() {
    say "Test 1: mission control instructions (seed $SEED)"
    local log="$OUT/mission_sim.log"
    start_sim true "$log" || { stop_sim; return; }
    if ! grep -q "mission_controller" "$log" && grep -q "mission_control is not built" "$log"; then
        fail "mission_control is not built: run 'bash planning_test.sh build'"; stop_sim; return
    fi
    sleep 5
    ros2 service call /mission/start std_srvs/srv/Trigger | tee "$OUT/mission_start.txt" | grep -q "success=True" \
        && pass "mission/start accepted" || { fail "mission/start refused: $(grep -o "message='[^']*'" "$OUT/mission_start.txt")"; }
    echo "  waiting up to $MISSION_TIMEOUT s for the run to end ..."
    wait_for "RUN ENDS|Navigation outcome|Deadline reached" "$log" "$MISSION_TIMEOUT"
    # The simulator's referee can call the run as soon as the car is still inside a zone,
    # before Nav2 reports the goal and mission control logs its outcome: give it time.
    wait_for "Navigation outcome|Deadline reached" "$log" 60
    sleep 2
    stop_sim
    say "Test 1 verdict (log: $log)"
    grep -q "Sending search viewpoint goal" "$log" && pass "mission control sent viewpoint goals" \
        || fail "no viewpoint goal sent"
    grep -q "Exit clue:" "$log" && pass "exit clue found: $(grep -o 'Exit clue: [a-z]*' "$log" | head -1)" \
        || fail "exit clue never found"
    grep -q "CORRECT exit" "$log" && pass "$(grep -o 'RUN ENDS.*' "$log" | head -1)" \
        || fail "run did not end in the correct exit: $(grep -o 'RUN ENDS.*' "$log" | head -1)"
    grep -q "exit_goal_reached" "$log" && pass "Navigation outcome: exit_goal_reached" \
        || fail "outcome: $(grep -o 'Navigation outcome: [a-z_]*' "$log" | head -1)"
    local n
    n=$(grep -c "Estimates timed out" "$log"); [ "$n" -eq 0 ] && pass "no estimate round timed out" \
        || fail "$n estimate rounds timed out (Cost Service too slow)"
    n=$(grep -c "BUMP #" "$log"); [ "$n" -eq 0 ] && pass "no bumps" || fail "$n bumps"
    n=$(grep -c "controller asked for a" "$log")
    [ "$n" -eq 0 ] && pass "steering never asked for more than the car has"         || echo "  note: $n warnings that the controller asked for a tighter turn than the car can do (it runs wide)"
    n=$(grep -c "obstacle in the stop box" "$log")
    [ "$n" -eq 0 ] || echo "  note: stop box stopped the car $n times"
    n=$(grep -c "Search viewpoint failed" "$log"); [ "$n" -eq 0 ] && pass "no failed viewpoints" \
        || echo "  note: $n viewpoint goals failed (some are expected near walls)"
    grep -q "WRONG exit" "$log" && fail "finished in the WRONG exit: $(grep -o 'RUN ENDS.*' "$log" | head -1)"
    grep -q "NOT wholly" "$log" && fail "mission control finished with part of the car outside the exit"
}

# Ctrl+C on this script does not reach the simulator (own process group), so stop it here,
# or it keeps running and confuses the next run and Foxglove.
on_interrupt() { echo; echo "  interrupted: stopping the simulator ..."; stop_sim; exit 130; }
trap on_interrupt INT TERM
trap 'stop_sim' EXIT

sweep() {  # the mission test from every start zone over several arenas; a table at the end
    local zones="${SWEEP_ZONES:-red yellow green blue}" seeds="${SWEEP_SEEDS:-1 2}" rows="" before z s verdict
    for z in $zones; do
        for s in $seeds; do
            START_ZONE=$z; SEED=$s; before=$FAILS
            test_mission
            cp "$OUT/mission_sim.log" "$OUT/mission_${z}_seed${s}.log" 2>/dev/null
            if [ $FAILS -eq $before ]; then verdict="PASS"; else verdict="FAIL ($((FAILS - before)))"; fi
            rows="$rows$(printf '  %-7s seed %-3s %-10s %s' "$z" "$s" "$verdict" \
                "$(grep -o 'RUN ENDS.*' "$OUT/mission_sim.log" 2>/dev/null | head -1 | cut -c1-60)")\n"
        done
    done
    say "Sweep: start zone x arena (logs: $OUT/mission_<zone>_seed<n>.log)"
    printf "$rows"
}
case "${1:-all}" in
    build)   build ;;
    sweep)   [ -f "$WS/install/setup.bash" ] || build; source "$WS/install/setup.bash"; sweep ;;
    clean)   clean_nodes; pkill -KILL -f "nav2_|smac_planner|controller_server|planner_server|recoveries_server|bt_navigator|lifecycle_manager" 2>/dev/null
             echo "stopped leftover test processes"; exit 0 ;;
    bench)   [ -f "$WS/install/setup.bash" ] || build; source "$WS/install/setup.bash"; test_bench ;;
    mission) [ -f "$WS/install/setup.bash" ] || build; source "$WS/install/setup.bash"; test_mission ;;
    all)     [ -f "$WS/install/setup.bash" ] || build; source "$WS/install/setup.bash"; test_bench; test_mission ;;
    *)       sed -n '2,15p' "$0"; exit 2 ;;
esac
[ "${1:-all}" = build ] && exit 0
say "Done: $FAILS FAIL. Results and logs in $OUT"
exit $((FAILS > 0))
