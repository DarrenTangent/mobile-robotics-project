# Colour numbering matches ExitClue.
uint8 UNKNOWN=0
uint8 RED=1
uint8 BLUE=2
uint8 GREEN=3
uint8 YELLOW=4

# Capture timestamp and the frame of x and y (odom by default: the map does not exist while premapping).
# x and y are the sheet centre on the ground plane in metres.
std_msgs/Header header
float64 x
float64 y
uint8 color
# Detector confidence of the floor sheet box, 0 to 1.
float32 confidence
