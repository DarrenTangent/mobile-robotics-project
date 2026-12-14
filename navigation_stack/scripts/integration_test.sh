#!/usr/bin/env bash
# Integration test on the Jetson: Mapping -> Mission Control -> Navigation, the car SIMULATED.
# No battery needed, the car never moves: everything runs on ROS_DOMAIN_ID 43, localhost only.
#
#   bash integration_test.sh build       # same workspace as planning_test.sh (now with mapping_package)
#   bash integration_test.sh offline     # no ROS: Mapping's planner -> Navigation's Cost Service core
#   bash integration_test.sh             # contracts, then the full mission
#   bash integration_test.sh contracts   # map, viewpoints, zones, estimates, one drive (no mission control)
#   bash integration_test.sh mission     # mission control runs the whole mission on Mapping's map
#   bash integration_test.sh sweep       # the mission from all 4 start zones
#   bash integration_test.sh clean       # stop leftovers from an interrupted run
#
# Settings (environment):
#   MAP=~/premap/arena1/prior_map.yaml   Kiran's real prior map (default: a test map from SEED)
#   START_ZONE=red  SEED=1               start zone; SEED makes the test map
#   STANDEES=random                      standee layout, star and exit: new every run (default), or a
#                                        number to repeat a run (each run prints the number it used)
#   ZONES=square                         1.5 m squares instead of the real sheets (0.76 x 1.07, default)
#   MISSION_TIMEOUT=660                  s for the simulated run (mission control's deadline is
#                                        600 s: it keeps searching until it must leave)
#
# Real nodes: Mapping (map_server + live_map relay + viewpoint_node), Mission Control
# (mission_controller), Navigation (whole stack). Simulated: car, localisation, ZED cloud,
# Perception, in the world the map describes. Map frame: Mapping's court frame,
# (0,0) = the red zone's corner. Results: ~/integration_test_results/<date-time>/

WS="${PLANNING_WS:-$HOME/planning_test_ws}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HOME/integration_test_results/$(date +%Y%m%d-%H%M%S)"
SEED="${SEED:-1}"
STANDEES="${STANDEES:-random}"   # standees are put out fresh for each real run
START_ZONE="${START_ZONE:-red}"
MISSION_TIMEOUT="${MISSION_TIMEOUT:-660}"
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID="${ITEST_DOMAIN:-43}"
export PYTHONNOUSERSITE=1          # ~/.local numpy breaks the system scipy (Mapping and the Cost Service use it)

DISTRO="$(ls /opt/ros | head -n1)"
# shellcheck disable=SC1090
source "/opt/ros/$DISTRO/setup.bash"
mkdir -p "$OUT"

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
pass() { printf '  \033[32mPASS\033[0m %s\n' "$*"; echo "PASS,$*" >> "$OUT/summary.csv"; }
fail() { printf '  \033[31mFAIL\033[0m %s\n' "$*"; echo "FAIL,$*" >> "$OUT/summary.csv"; FAILS=$((FAILS + 1)); }
note() { printf '  note: %s\n' "$*"; echo "NOTE,$*" >> "$OUT/summary.csv"; }
FAILS=0

wait_for() {  # wait_for <regex> <logfile> <seconds> [respawn_ok]: 0 found, 2 a node died, 1 timeout
    # respawn_ok: a dying node is not fatal (Foxy servers are respawned and nav_guardian
    # reactivates them); only a failed bringup is.
    local end=$((SECONDS + $3)) fatal="Aborting bringup|process has died|ParamError|break CLAUDE.md rules"
    [ -n "${4:-}" ] && fatal="Aborting bringup|ParamError|break CLAUDE.md rules"
    while [ $SECONDS -lt $end ]; do
        grep -qE "$1" "$2" 2>/dev/null && return 0
        grep -qE "$fatal" "$2" 2>/dev/null && return 2
        sleep 2
    done
    return 1
}

# ---------------------------------------------------------------------- setup
need_build() {
    [ -f "$WS/install/setup.bash" ] && [ -d "$WS/install/mapping_package" ] && [ -d "$WS/install/mission_control" ] \
        || { echo "workspace not built with mapping_package: bash $0 build"; exit 1; }
    # shellcheck disable=SC1091
    source "$WS/install/setup.bash"
}

prepare() {  # zone file and map for this run
    local share="$WS/install/first_responder_navigation/share/first_responder_navigation"
    local arena="$WS/install/mapping_package/share/mapping_package/config/arena.yaml"
    ZONES_FILE="$OUT/arena_zones_court.yaml"
    local square=(); [ "${ZONES:-}" = square ] && square=(--square)
    ros2 run first_responder_navigation make_arena_zones --mapping-arena "$arena" "${square[@]}" -o "$ZONES_FILE" >/dev/null \
        || { fail "could not make the court-frame zone file from $arena"; exit 1; }
    if [ -n "${MAP:-}" ]; then
        MAP_FILE="$(eval echo "$MAP")"
        [ -f "$MAP_FILE" ] || { fail "MAP=$MAP not found"; exit 1; }
        note "map: $MAP_FILE (real premap)"
    else
        ros2 run navigation_sim make_test_map --zones "$ZONES_FILE" --seed "$SEED" -o "$OUT/map_seed$SEED" \
            | tee -a "$OUT/setup.log" | sed 's/^/  /'
        MAP_FILE="$OUT/map_seed$SEED/prior_map.yaml"
    fi
    note "zones: $ZONES_FILE ($(grep -o 'zones [0-9.]* x [0-9.]* m' "$ZONES_FILE"))"
}

TEST_PROCS="launch navigation_sim integration|$WS/install/navigation_sim/|$WS/install/first_responder_navigation/lib/|$WS/install/mapping_package/lib/|$WS/install/mission_control/lib/mission_control/mission_controller"   # only ours, not other workspaces
leftovers() { pgrep -f "$TEST_PROCS" >/dev/null; }
clean_nodes() { pkill -INT -f "$TEST_PROCS" 2>/dev/null; sleep 3; pkill -KILL -f "$TEST_PROCS" 2>/dev/null; sleep 1; }

start_stack() {  # start_stack <with_mission true|false> <log>
    if leftovers; then fail "an earlier test is still running: bash $0 clean"; return 1; fi
    STANDEE_SEED="$STANDEES"; [ "$STANDEES" = random ] && STANDEE_SEED=$((RANDOM % 10000))
    note "standee layout: STANDEES=$STANDEE_SEED (not in /map: seen only by the camera and simulated YOLO)"
    setsid ros2 launch navigation_sim integration.launch.py map:="$MAP_FILE" arena_zones:="$ZONES_FILE" \
        start_zone:="$START_ZONE" seed:="$STANDEE_SEED" with_mission:="$1" > "$2" 2>&1 &
    STACK=$!
    echo "  Mapping + navigation + simulator starting (log: $2) ..."
    # Navigation's own lifecycle manager: mapping's (lifecycle_manager_map) prints the same line.
    wait_for "lifecycle_manager_navigation.*Managed nodes are active|bringup completed by nav_guardian" "$2" 150
    case $? in
        0) pass "navigation is up on Mapping's map"
           grep -q "bringup completed by nav_guardian" "$2" && note "navigation's bringup stalled; nav_guardian completed it" ;;
        2) fail "a node failed at startup:"; grep -E "Aborting|died|ParamError|rules|ERROR|Error" "$2" | head -8 | cut -c1-200
           return 1 ;;
        *) fail "navigation not up after 150 s"; tail -15 "$2"; return 1 ;;
    esac
    wait_for "localisation and camera healthy" "$2" 40 && pass "watchdog passes commands" \
        || fail "watchdog still blocking: $(grep 'stopping the car' "$2" | tail -1)"
    grep -q "live_map" "$2" && pass "Mapping's live_map started" || fail "Mapping's live_map did not start (is mapping_package built?)"
}

stop_stack() {
    [ -n "${STACK:-}" ] || return 0
    kill -INT -- -"$STACK" 2>/dev/null
    for _ in $(seq 20); do kill -0 "$STACK" 2>/dev/null || break; sleep 1; done
    kill -TERM -- -"$STACK" 2>/dev/null; sleep 2; kill -KILL -- -"$STACK" 2>/dev/null
    wait "$STACK" 2>/dev/null; STACK=""
    clean_nodes
}
trap 'echo; echo "  interrupted"; stop_stack; exit 130' INT TERM

# ---------------------------------------------------------------------- tests
test_offline() {
    say "Offline: Mapping's viewpoint planner -> Navigation's Cost Service core (no ROS)"
    local src="$WS/src/nav/navigation_stack/navigation_sim"
    [ -d "$src" ] || src="$HERE/../navigation_sim"
    local args=(--test-map-seed "$SEED"); [ -n "${MAP:-}" ] && args=(--map "$(eval echo "$MAP")")
    (cd "$src" && python3 -m navigation_sim.offline_integration "${args[@]}" --start all) | tee "$OUT/offline.txt"
    [ "${PIPESTATUS[0]}" = 0 ] && pass "offline checks" || fail "offline checks (see above)"
}

test_contracts() {
    say "Contracts: Mapping's outputs as Navigation and Mission Control need them (start $START_ZONE)"
    local log="$OUT/contracts.log"
    start_stack false "$log" || { stop_stack; return; }
    ros2 run navigation_sim integration_probe --zones "$ZONES_FILE" --start "$START_ZONE" > "$OUT/probe.txt" 2>&1
    while read -r level text; do
        case "$level" in PASS) pass "$text" ;; FAIL) fail "$text" ;; NOTE) note "$text" ;; esac
    done < <(grep -E "^(PASS|FAIL|NOTE) " "$OUT/probe.txt")
    grep -qE "^(PASS|FAIL)" "$OUT/probe.txt" || { fail "probe gave no result:"; tail -5 "$OUT/probe.txt"; }

    say "Cost Service on Mapping's viewpoints (what mission control asks first)"
    timeout 90 ros2 run first_responder_navigation mock_mission estimate 2>&1 | tee "$OUT/estimates.txt" | sed 's/^/  /'
    local ok all
    ok=$(grep -cE "goal +[0-9]+ .* OK " "$OUT/estimates.txt"); all=$(grep -cE "goal +[0-9]+ " "$OUT/estimates.txt")
    if [ "$all" -eq 0 ]; then fail "no estimates (Cost Service or viewpoints missing)"
    elif [ "$ok" -eq 0 ]; then fail "0/$all viewpoints reachable"
    else pass "$ok/$all viewpoints reachable"; fi
    grep -q "LATE" "$OUT/estimates.txt" && note "some replies over mission control's 1 s"

    say "Drive to the quickest viewpoint (navigation on Mapping's map, simulated car)"
    timeout 150 ros2 run first_responder_navigation mock_mission run --max-goals 1 --log "$OUT/drives.csv" 2>&1 \
        | tee "$OUT/drive.txt" | sed 's/^/  /'
    grep -q "SUCCEEDED" "$OUT/drive.txt" && pass "reached a Mapping viewpoint" || fail "did not reach a viewpoint"
    local bumps; bumps=$(grep -c "BUMP #" "$log"); [ "$bumps" -eq 0 ] && pass "no bumps" || fail "$bumps bumps"
    stop_stack
}

test_mission() {
    say "Mission: Mapping -> Mission Control -> Navigation (start $START_ZONE, seed $SEED)"
    local log="$OUT/mission_${START_ZONE}_seed${SEED}.log"
    start_stack true "$log" || { stop_stack; return; }
    grep -q "mission_controller" "$log" || { wait_for "mission_controller" "$log" 20 || fail "mission_controller did not start"; }
    sleep 5
    ros2 service call /mission/start std_srvs/srv/Trigger | tee "$OUT/mission_start.txt" | grep -q "success=True" \
        && pass "mission/start accepted" || fail "mission/start refused: $(grep -o "message='[^']*'" "$OUT/mission_start.txt")"
    echo "  waiting up to $MISSION_TIMEOUT s for the run to end ..."
    wait_for "RUN ENDS|Navigation outcome|Deadline reached" "$log" "$MISSION_TIMEOUT" respawn_ok
    wait_for "Navigation outcome|Deadline reached" "$log" 60 respawn_ok
    sleep 2
    # Only what happened during the run: stopping the stack kills every node, and respawn
    # brings some back mid-shutdown, so deaths after this line are not crashes.
    local run_lines; run_lines=$(wc -l < "$log")
    grep -q "RUN ENDS\|Deadline reached" "$log" || fail "the run had not ended after $MISSION_TIMEOUT s; stopping it"
    stop_stack
    say "Mission verdict (log: $log)"
    grep -q "Sending search viewpoint goal" "$log" && pass "mission control drove to Mapping's viewpoints" \
        || fail "mission control sent no viewpoint goal (did it get exploration/viewpoints?)"
    grep -q "Exit clue:" "$log" && pass "exit clue found: $(grep -o 'Exit clue: [a-z]*' "$log" | head -1)" \
        || fail "exit clue never found"
    grep -q "CORRECT exit" "$log" && pass "$(grep -o 'RUN ENDS.*' "$log" | head -1)" \
        || fail "run did not end in the correct exit: $(grep -o 'RUN ENDS.*' "$log" | head -1)"
    grep -q "exit_goal_reached" "$log" && pass "navigation outcome: exit_goal_reached" \
        || fail "outcome: $(grep -o 'Navigation outcome: [a-z_]*' "$log" | head -1)"
    local n
    n=$(grep -c "Estimates timed out" "$log"); [ "$n" -eq 0 ] && pass "no estimate round timed out" || fail "$n estimate rounds timed out"
    n=$(grep -c "BUMP #" "$log"); [ "$n" -eq 0 ] && pass "no bumps" || fail "$n bumps"
    n=$(grep -c "Search viewpoint failed" "$log"); [ "$n" -eq 0 ] || note "$n viewpoint goals failed"
    local died recovered
    local run_log="$OUT/mission_run_only.log"; head -n "$run_lines" "$log" > "$run_log"
    died=$(grep -c "process has died" "$run_log"); recovered=$(grep -c "recovered: active again" "$run_log")
    if [ "$died" -gt 0 ]; then
        note "$died navigation process crash(es): $(grep -oE "\[[a-z_]+-[0-9]+\]: process has died \[pid [0-9]+, exit code -?[0-9]+" "$run_log" | sed 's/\]: process has died \[pid [0-9]*,/:/' | tr '\n' ' ')"
        [ "$recovered" -ge 1 ] && pass "nav_guardian brought $recovered crashed server(s) back" \
            || note "no lifecycle server needed reactivating (our own nodes respawn by themselves)"
    fi
    grep -q "WRONG exit" "$log" && fail "finished in the WRONG exit: $(grep -o 'RUN ENDS.*' "$log" | head -1)"
    grep -q "NOT wholly" "$log" && fail "mission control finished with part of the car outside the exit"
    grep -q "short of fitting inside the zone" "$log" \
        && note "navigation warns its goal tolerance cannot guarantee the whole car on the sheet: mission control must check containment"
}

sweep() {
    local rows="" z before
    for z in ${SWEEP_ZONES:-red yellow green blue}; do
        START_ZONE=$z; before=$FAILS
        test_mission
        rows="$rows$(printf '  %-7s %s' "$z" "$([ $FAILS -eq $before ] && echo PASS || echo "FAIL ($((FAILS - before)))")")\n"
    done
    say "Sweep (map: $MAP_FILE)"; printf "$rows"
}

summary() {
    say "Done: $FAILS FAIL   (results: $OUT)"
    grep -E "^(FAIL|NOTE)" "$OUT/summary.csv" 2>/dev/null | sed 's/^/  /'
}

case "${1:-all}" in
    build)     bash "$HERE/planning_test.sh" build; exit $? ;;
    clean)     clean_nodes; echo "stopped leftover integration test processes"; exit 0 ;;
    offline)   test_offline ;;
    contracts) need_build; prepare; test_contracts ;;
    mission)   need_build; prepare; test_mission ;;
    sweep)     need_build; prepare; sweep ;;
    all)       need_build; prepare; test_contracts; test_mission ;;
    *)         sed -n '2,24p' "$0"; exit 2 ;;
esac
summary
exit $((FAILS > 0))
