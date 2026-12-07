uint8 UNKNOWN=0
uint8 SAFE=1
uint8 INJURED=2
uint8 HOSTAGE=3
uint8 THREAT=4

# Capture timestamp and map frame. x and y are ground-plane coordinates in metres.
std_msgs/Header header
float64 x
float64 y
uint8 target_class
