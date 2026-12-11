#!/usr/bin/env bash
# Old name, kept so existing habits and notes still work: everything is in start_robot.sh.
exec bash "$(cd "$(dirname "$0")" && pwd)/start_robot.sh" "$@"
