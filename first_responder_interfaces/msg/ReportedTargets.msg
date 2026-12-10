# Snapshot timestamp and map frame.
std_msgs/Header header
# MissionStatus.run_id, or zero when running without Mission Control.
uint32 run_id
# Full list selected for the judges' file, in file order. Empty clears the report.
ReportedTarget[] targets
