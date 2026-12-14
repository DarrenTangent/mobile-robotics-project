#include <cmath>
#include <memory>
#include <string>
#include <sstream>
#include <algorithm>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/int32.hpp"
#include "sensor_msgs/msg/joy.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"

using std::placeholders::_1;

// Steering 97, throttle 100: the stop command the Arduino also uses on disconnect.
constexpr int32_t kStopCommand = 97100;
// The Mission Controller repeats mission/manual_control at 2 Hz. Without a fresh
// "true", the gamepad cannot drive.
constexpr double kManualPermissionTimeout = 1.0;
// joy_node repeats at 20 Hz while the gamepad is connected. Stop if it goes quiet.
constexpr double kJoystickTimeout = 0.5;

class CarControlNode : public rclcpp::Node
{
public:
    CarControlNode()
    : Node("car_control"), joynavigation(kStopCommand),autonavigation(kStopCommand), flag(false), timeSinceLastMessage(0.0)
    {
        subscription_ = this->create_subscription<sensor_msgs::msg::Joy>(
            "joy", 10, std::bind(&CarControlNode::joystickCallback, this, _1));

        // The gamepad may drive only while the Mission Controller is premapping.
        manual_sub_ = this->create_subscription<std_msgs::msg::Bool>(
            "mission/manual_control", 10, std::bind(&CarControlNode::manualControlCallback, this, _1));

        cmd_sub_ = this->create_subscription<geometry_msgs::msg::Twist>(
            "cmd_vel", 10, std::bind(&CarControlNode::realNavigationCallback, this, _1));

        odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "camera/odom", 10, std::bind(&CarControlNode::calcSpeedCallback, this, _1));

        publisher_ = this->create_publisher<std_msgs::msg::Int32>("micro_ros_arduino_subscriber", 10);

        // Steering from the commanded curvature (see realNavigationCallback). Full lock
        // (+-full_lock_units around 97, as the gamepad uses) at the car's tightest turn.
        min_turning_radius_ = this->declare_parameter<double>("min_turning_radius", 0.45);
        full_lock_units_ = static_cast<int>(this->declare_parameter<int64_t>("full_lock_units", 30));

        //Timer to continously check flag  and publish data

        timer_ = this->create_wall_timer(std::chrono::milliseconds(100), std::bind(&CarControlNode::publishNavigationData, this));
        //timer_ = this->create_wall_timer(std::chrono::milliseconds(static_cast<int>(1000.0/run_frequency)), std::bind(&CarControlNode::publishNavigationData, this));
    }

private:
    void manualControlCallback(const std_msgs::msg::Bool::SharedPtr msg)
    {
        manualAllowed = msg->data;
        lastManualPermission = steadyClock.now();
    }

    void joystickCallback(const sensor_msgs::msg::Joy::SharedPtr msg)
    {
        // Button 1 no longer toggles the mode: the Mission Controller decides, through
        // mission/manual_control, and allows the gamepad only while premapping.
        lastJoystickMessage = steadyClock.now();

        // Store value here for manipulation (-1 for flipping between forward)
        double frontBackAx = msg->axes[1] * -1;  	
        int steeringJoystickPosition = 97 + (msg->axes[3] * 30);
        int throttleLeverPosition = 100 - (frontBackAx * 15);

        // Emergency brake
        if (msg->axes[5] == -1)
        {
            throttleLeverPosition = 150;
        }

        // For debugging purposes
        throttleLeverPositionGlobal = throttleLeverPosition;
        steeringJoystickPositionGlobal = steeringJoystickPosition;

        RCLCPP_DEBUG(this->get_logger(), "throttleLeverPositionGlobal: '%i'", throttleLeverPositionGlobal);
        RCLCPP_DEBUG(this->get_logger(), "steeringJoystickPositionGlobal: '%i'", steeringJoystickPositionGlobal);

        // First three digits steering, last three digits throttle
        joynavigation = (steeringJoystickPosition * 1000) + throttleLeverPosition;

        // For debugging purposes	
        // joynavigationGlobal = joynavigation;

        // auto message = std_msgs::msg::Int32();
        // message.data = joynavigation;

        // publisher_->publish(message);
        // timeSinceLastMessage tracks cmd_vel only. Resetting it here let the gamepad's
        // 20 Hz repeat keep a stale autonomous command alive.
    }

    void realNavigationCallback(const geometry_msgs::msg::Twist::SharedPtr msg)
    {
        

        if (!flag)
    {
        double angular_z = msg->angular.z;
        double linear_x = msg->linear.x;	
        angularZprintout = angular_z;
        linearXprintout = msg->linear.x;

        double steering_ratio = 0.0;

  
        
        // Steering from the curvature Navigation asks for: angular.z = speed x curvature, so
        // curvature = angular.z / linear.x. (Before: radius = 0.1 / angular.z whenever the
        // measured speed was unknown, and camera/odom has no publisher on the car, so at
        // 0.5 m/s the car steered ~5x too hard: jerky zig-zag.) Full lock at 1/min_turning_radius,
        // proportional in between; same sign as before (left, angular.z > 0, gives > 97).
        double curvature = (std::fabs(linear_x) > 1e-3) ? angular_z / linear_x : 0.0;
        double lock_fraction = std::clamp(curvature * min_turning_radius_, -1.0, 1.0);
        
        //throttle = 100 + (linear_x / 0.20) * 6;
         // Optimized throttle calculation
        // Reverse is 92/91/90, not 97/96/95 (2026-12-11): the firmware only runs the ESC's
        // brake -> reverse -> brake sequence for throttle <= 93; 95-99 sit in the ESC's neutral
        // band, so Navigation's back-ups (-0.15 m/s -> 97) never moved the car.
        if (linear_x == 0.0)
            throttle = 100;
        else if (fabs(linear_x) >= 0.1 && fabs(linear_x) <= 0.25)
            throttle = (linear_x > 0) ? 104 : 92;
        else if (fabs(linear_x) > 0.25 && fabs(linear_x) <= 0.5)
            throttle = (linear_x > 0) ? 104 : 91;
        else if (fabs(linear_x) > 0.5 && fabs(linear_x) <= 1.0)
            throttle = (linear_x > 0) ? 105 : 90;
        
        steering_ratio = lock_fraction;
        int steering_total = static_cast<int>(std::lround(lock_fraction * full_lock_units_));
        

        steering = 97 + steering_total;

        autonavigation = (steering*1000) + throttle;
        timeSinceLastMessage = 0.0; 
    }
}

 
  

    void calcSpeedCallback(const nav_msgs::msg::Odometry::SharedPtr odom)
    {
        // Update position array
        for (int row = 0; row < 4; ++row)
        {
            for (int col = 0; col < 5; ++col )
            {
                positionArray[row][col] = positionArray[row][col + 1];
            }
        }

        positionArray[0][5] = odom->pose.pose.position.x;
        positionArray[1][5] = odom->pose.pose.position.y;
        positionArray[2][5] = odom->pose.pose.position.z;

        // Calculate linear displacement
        xPosition = positionArray[0][5];
        yPosition = positionArray[1][5];
        zPosition = positionArray[2][5];
        pythagoreanDistance = sqrt(pow(xPosition, 2) + pow(yPosition, 2) + pow(zPosition, 2));
        positionArray[3][5] = pythagoreanDistance;

        deltaDistance = std::abs(pythagoreanDistance - positionArray[3][0]);

        // Update time array
        for (int row = 0; row < 2; ++row)
        {
            for (int col = 0; col < 5; ++col)
            {
                timeArray[row][col] = timeArray[row][col + 1];
            }
        }

        timeArray[0][5] = odom->header.stamp.sec;
        timeArray[1][5] = odom->header.stamp.nanosec;

        // Calculate time elapsed
        if (timeArray[0][5] == timeArray[0][0])
        {
            deltaNanoseconds = timeArray[1][5] - timeArray[1][0];
        }
        else
        {
            deltaNanoseconds = timeArray[1][5] + 1000000000 - timeArray[1][0];
        }

        deltaTime = deltaNanoseconds / 1e9; // Convert nanoseconds to seconds

        // Calculate linear velocity
        linearVelocity = deltaDistance / deltaTime;
    }


    double degreesToRadians(double angle_in_degree)
    {
        return angle_in_degree * M_PI / 180.0;
    }

    void stopCallback()
    {
        navigation.data = kStopCommand;
    }

    void publishNavigationData()
    {
        timeSinceLastMessage += 1.0 / run_frequency;
        const rclcpp::Time now = steadyClock.now();

        // flag true means the gamepad drives. It follows the Mission Controller.
        const bool manual =
            manualAllowed && (now - lastManualPermission).seconds() < kManualPermissionTimeout;
        if (manual != flag)
        {
            flag = manual;
            RCLCPP_INFO(this->get_logger(), flag
                ? "Manual control enabled: the gamepad drives while premapping"
                : "Manual control disabled: following cmd_vel");
            // Neither mode may resume with a command from before the switch.
            joynavigation = kStopCommand;
            autonavigation = kStopCommand;
            timeSinceLastMessage = noMessageThreshold;
        }

        if(flag)
        {
            if ((now - lastJoystickMessage).seconds() > kJoystickTimeout)
            {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                    "No gamepad message received for too long! Stopping.");
                navigation.data = kStopCommand;
            }
            else
            {
                navigation.data = joynavigation;
            }
        }
        else
        {
            navigation.data = autonavigation;
            if(timeSinceLastMessage > noMessageThreshold)
            {
                RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                    "No cmd_vel message received for too long! Stopping.");
                stopCallback();
            }
        }
        publisher_->publish(navigation);


        
        // RCLCPP_INFO(this->get_logger(), "Published Navigation Data");
        
    }

    


    rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr subscription_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr manual_sub_;
    rclcpp::Clock steadyClock{RCL_STEADY_TIME};
    bool manualAllowed = false;
    rclcpp::Time lastManualPermission{0, 0, RCL_STEADY_TIME};
    rclcpp::Time lastJoystickMessage{0, 0, RCL_STEADY_TIME};
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Publisher<std_msgs::msg::Int32>::SharedPtr publisher_;
    rclcpp::TimerBase::SharedPtr timer_;

    // Global variables
    bool flag = false;
    int throttleLeverPositionGlobal = 0;
    int steeringJoystickPositionGlobal = 0;
    int32_t joynavigationGlobal = 0;
    int32_t joynavigation = 97100;
    int32_t autonavigation = 97100; //
    std_msgs::msg::Int32 navigation;
    double steering_angle;
    double radius;
    double throttle = 100;
    double steering = 90;
    double maxVelocity = 0.5;
    double maxSteering = 0.005;
    double wheelbase = 0.5;              // unused by the curvature steering
    double min_turning_radius_ = 0.45;   // m, measured full-lock radius (0.90-1.30 m diameter)
    int full_lock_units_ = 30;           // steering units at full lock, around 97
    double angularZprintout = 0;
    double linearXprintout = 0;
    double positionArray[4][6] = {0};
    double xPosition, yPosition, zPosition, pythagoreanDistance, deltaDistance;
    uint32_t timeArray[2][6] = {0};
    uint32_t seconds, nanoseconds, deltaSeconds, deltaNanoseconds;
    const double run_frequency=60.0;
    double deltaTime;
    double linearVelocity = 0;
    const double noMessageThreshold = 0.15;
    double timeSinceLastMessage = noMessageThreshold; // Ticks since the last cmd_vel, counted at 1/run_frequency per 100 ms timer tick
};

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);

    rclcpp::spin(std::make_shared<CarControlNode>());

    rclcpp::shutdown();
    return 0;
}
