#include <cmath>
#include <memory>
#include <string>
#include <sstream>
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/u_int32.hpp"
#include "sensor_msgs/msg/joy.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"

class CarControlNode : public rclcpp::Node
{
public:
    CarControlNode()
    : Node("car_control"), joy_navigation(90100), auto_navigation(90100), flag(false), time_since_last_message(0.0)
    {
        // Publishers
        publisher_ = this->create_publisher<std_msgs::msg::UInt32>("cinnabar", 10);

        // Subscribers
        joy_subscriber_ = this->create_subscription<sensor_msgs::msg::Joy>(
            "joy", 10, std::bind(&CarControlNode::joystickCallback, this, std::placeholders::_1));

        cmd_vel_subscriber_ = this->create_subscription<geometry_msgs::msg::Twist>(
            "cmd_vel", 10, std::bind(&CarControlNode::realNavigationCallback, this, std::placeholders::_1));

        odom_subscriber_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "camera/odom", 10, std::bind(&CarControlNode::calcSpeedCallback, this, std::placeholders::_1));

        // Timer for the main loop
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(static_cast<int>(1000.0 / run_frequency)),
            std::bind(&CarControlNode::mainLoop, this));
    }

private:
    void joystickCallback(const sensor_msgs::msg::Joy::SharedPtr msg)
    {
        int button = msg->buttons[1];
        if (button == 1)
        {
            flag = !flag;
        }

        // Manipulate joystick values
        double front_back_axis = msg->axes[1] * -1;
        int steering_joystick_position = 97 + (msg->axes[3] * 30);
        int throttle_lever_position = 100 - (front_back_axis * 15);

        if (front_back_axis < -0.03)
        {
            throttle_lever_position = 100 - (front_back_axis * 25);
        }

        if (msg->axes[5] == -1)
        {
            throttle_lever_position = 150;
        }

        joy_navigation = (steering_joystick_position * 1000) + throttle_lever_position;
        time_since_last_message = 0.0;
    }

    void realNavigationCallback(const geometry_msgs::msg::Twist::SharedPtr msg)
    {
        if (!flag)
        {
            double angular_z = msg->angular.z;
            double linear_x = msg->linear.x;
            double steering_ratio = 0.0;

            if (angular_z != 0)
            {
                double radius = (linear_velocity > 0.1) ? (linear_velocity / angular_z) : (0.1 / angular_z);
                double steering_angle = atan(wheelbase / radius);
                throttle = 100 + ((linear_x) / 0.10) * 6;
                steering_ratio = steering_angle / degreesToRadians(30);

                steering_ratio = std::clamp(steering_ratio, -3.0, 3.0);
                steering = 97 + steering_ratio * 20;

                auto_navigation = (steering * 1000) + throttle;
                time_since_last_message = 0.0;
            }
        }
    }

    void calcSpeedCallback(const nav_msgs::msg::Odometry::SharedPtr msg)
    {
        // Update position and time arrays
        for (int row = 0; row < 4; ++row)
        {
            for (int col = 0; col < 5; ++col)
            {
                position_array[row][col] = position_array[row][col + 1];
            }
        }

        position_array[0][5] = msg->pose.pose.position.x;
        position_array[1][5] = msg->pose.pose.position.y;
        position_array[2][5] = msg->pose.pose.position.z;

        double x_position = position_array[0][5];
        double y_position = position_array[1][5];
        double z_position = position_array[2][5];

        double pythagorean_distance = sqrt(pow(x_position, 2) + pow(y_position, 2) + pow(z_position, 2));
        position_array[3][5] = pythagorean_distance;

        double delta_distance = std::abs(pythagorean_distance - position_array[3][0]);

        for (int row = 0; row < 2; ++row)
        {
            for (int col = 0; col < 5; ++col)
            {
                time_array[row][col] = time_array[row][col + 1];
            }
        }

        time_array[0][5] = msg->header.stamp.sec;
        time_array[1][5] = msg->header.stamp.nanosec;

        uint32_t seconds = time_array[0][5];
        uint32_t nanoseconds = time_array[1][5];

        uint32_t delta_nanoseconds = (seconds == time_array[0][0])
                                         ? (nanoseconds - time_array[1][0])
                                         : (nanoseconds + 1000000000 - time_array[1][0]);

        double delta_time = delta_nanoseconds / 1e9;
        linear_velocity = delta_distance / delta_time;
    }

    void stopCallback()
    {
        navigation.data = 97100;
    }

    void mainLoop()
    {
        time_since_last_message += 1.0 / run_frequency;

        if (flag)
        {
            navigation.data = joy_navigation;
        }
        else
        {
            navigation.data = auto_navigation;
            if (time_since_last_message > no_message_threshold)
            {
                stopCallback();
            }
        }

        publisher_->publish(navigation);
    }

    double degreesToRadians(double angle_in_degrees)
    {
        return angle_in_degrees * M_PI / 180.0;
    }

    // Publishers and Subscribers
    rclcpp::Publisher<std_msgs::msg::UInt32>::SharedPtr publisher_;
    rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr joy_subscriber_;
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_subscriber_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_subscriber_;

    rclcpp::TimerBase::SharedPtr timer_;

    // Variables
    uint32_t joy_navigation;
    uint32_t auto_navigation;
    bool flag;
    double time_since_last_message;
    const double run_frequency = 60.0;
    const double no_message_threshold = 0.15;

    double position_array[4][6] = {0};
    double time_array[2][6] = {0};
    double linear_velocity = 0.0;
    double wheelbase = 0.5;
    int throttle = 100;
    int steering = 90;

    std_msgs::msg::UInt32 navigation;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<CarControlNode>());
    rclcpp::shutdown();
    return 0;
}
