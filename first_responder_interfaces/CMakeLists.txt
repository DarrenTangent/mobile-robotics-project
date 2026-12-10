cmake_minimum_required(VERSION 3.8)
project(first_responder_interfaces)

find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/StandeeDetection.msg"
  "msg/ReportedTarget.msg"
  "msg/ReportedTargets.msg"
  "msg/ExitClue.msg"
  "msg/MissionStatus.msg"
  "msg/SheetDetection.msg"
  "srv/EstimateTravelTime.srv"
  DEPENDENCIES builtin_interfaces geometry_msgs std_msgs
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(ros_contracts test/test_ros_contracts.py
    ENV ROS_LOCALHOST_ONLY=1
    TIMEOUT 90
  )
endif()

ament_export_dependencies(rosidl_default_runtime)
ament_package()
