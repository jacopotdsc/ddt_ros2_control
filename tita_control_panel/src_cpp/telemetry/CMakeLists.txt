cmake_minimum_required(VERSION 3.8)
project(tita_panel_telemetry)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O2)
endif()
set(CMAKE_CXX_STANDARD 17)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(rcl_interfaces REQUIRED)

add_executable(tita_panel_telemetry src/telemetry_node.cpp)
ament_target_dependencies(tita_panel_telemetry
  rclcpp std_msgs geometry_msgs nav_msgs sensor_msgs rcl_interfaces)

install(TARGETS tita_panel_telemetry DESTINATION lib/${PROJECT_NAME})

ament_package()
