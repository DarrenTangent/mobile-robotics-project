#!/usr/bin/env bash
# Every 5 s, one CSV row per stack process: time, pid, %cpu (over the last 5 s), rss MB, threads, name.
# Usage: bash bench_sample.sh <out.csv>
OUT=$1; HZ=$(getconf CLK_TCK)
echo "time,pid,cpu_pct,rss_mb,threads,name" > "$OUT"
declare -A prev
while true; do
  now=$(date +%T)
  for d in /proc/[0-9]*; do
    pid=${d#/proc/}
    cmd=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null) || continue
    case "$cmd" in
      *rc_prod_ws/install*|*zed_wrapper*|*micro_ros_agent*|*car_control_test*|*/opt/ros/foxy/lib/nav2_*|*map_server*|*static_transform_publisher*) ;;
      *) continue ;;
    esac
    case "$cmd" in *"ros2 launch"*|*"ros2 run"*) continue ;; esac
    read -r -a st < "$d/stat" 2>/dev/null || continue
    t=$(( st[13] + st[14] ))
    name=$(echo "$cmd" | grep -o -E "__node:=[^ ]+" | head -1 | cut -d= -f2)
    [ -n "$name" ] || name=$(basename "$(echo "$cmd" | awk '{print ($1 ~ /python/ ? $2 : $1)}')")
    if [ -n "${prev[$pid]:-}" ]; then
      cpu=$(( (t - prev[$pid]) * 100 / (5 * HZ) ))
      rss=$(( $(awk '/VmRSS/{print $2}' "$d/status") / 1024 ))
      thr=$(awk '/Threads/{print $2}' "$d/status")
      echo "$now,$pid,$cpu,$rss,$thr,$name" >> "$OUT"
    fi
    prev[$pid]=$t
  done
  sleep 5
done
