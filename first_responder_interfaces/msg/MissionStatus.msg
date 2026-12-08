uint8 READY=0
uint8 RUNNING=1
uint8 STOPPING=2
uint8 STOPPED=3
uint8 FINISHED=4
# The car is driven by hand while mapping records the prior map. Runs cannot start.
uint8 PREMAPPING=5

# Publish time. Subscribers judge staleness by when they receive messages.
std_msgs/Header header
# Increments on each reset. Results from an earlier run never affect this one.
uint32 run_id
uint8 state
# Display only, for example "Navigating(exit)" or "Premapping(recording)". Do not branch on it.
string phase
# Set when FINISHED: exit_goal_reached, exit_goal_failed or deadline_reached.
string outcome
# Mission clock. Zero until the first navigation goal is sent.
builtin_interfaces/Duration elapsed
builtin_interfaces/Duration deadline
# ExitClue color constants. UNKNOWN until known.
uint8 start_zone
uint8 exit_color
uint8[] observed_clues
uint16 viewpoints_total
uint16 viewpoints_attempted
# Inputs required before mission/start is accepted.
bool zones_configured
bool pose_ready
bool navigation_ready
bool travel_time_ready
# True while a navigation goal may still be moving the car. Reset waits for it.
bool goal_outstanding
# mapping/premap_start and mapping/premap_stop are available.
bool mapping_ready
