cmake_minimum_required(VERSION 3.8)
project(tita_panel_gui)

# TITA control panel (GUI). Built by colcon on the PC; on a machine without
# Qt5 / yaml-cpp development files (e.g. the robot) it is skipped, so `colcon build` still succeeds.

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O2)
endif()
set(CMAKE_CXX_STANDARD 17)

find_package(ament_cmake REQUIRED)
find_package(Qt5 QUIET COMPONENTS Widgets)
find_package(yaml-cpp QUIET)

if(Qt5_FOUND AND yaml-cpp_FOUND)
  set(CMAKE_AUTOMOC ON)
  # folder of panel.yaml, logs/, terminator.conf (two levels above this one)
  get_filename_component(PANEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." REALPATH)
  add_executable(tita_panel
    src/main.cpp src/common.cpp src/config.cpp src/ssh_connection.cpp src/task.cpp
    src/plots.cpp src/button_row.cpp src/hotspot.cpp src/panel.cpp)
  target_compile_definitions(tita_panel PRIVATE TITA_PANEL_DIR="${PANEL_DIR}")
  target_link_libraries(tita_panel Qt5::Widgets yaml-cpp)
  install(TARGETS tita_panel DESTINATION lib/${PROJECT_NAME})
  if(BUILD_TESTING)
    # checks of the panel (not installed): build/tita_panel_gui/tita_panel_test
    add_executable(tita_panel_test test/test_panel.cpp
      src/common.cpp src/config.cpp src/ssh_connection.cpp src/task.cpp src/plots.cpp src/button_row.cpp src/hotspot.cpp src/panel.cpp)
    target_include_directories(tita_panel_test PRIVATE src)
    target_compile_definitions(tita_panel_test PRIVATE TITA_PANEL_DIR="${PANEL_DIR}")
    target_link_libraries(tita_panel_test Qt5::Widgets yaml-cpp)
  endif()
else()
  message(WARNING "tita_panel_gui: Qt5 Widgets or yaml-cpp not found, the GUI is not built here")
endif()

ament_package()
