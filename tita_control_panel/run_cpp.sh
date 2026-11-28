#!/bin/bash
# TITA control panel: builds the packages (GUI + telemetry node) and starts the GUI.
#   src/tita_control_panel/run_cpp.sh [--config <panel.yaml>]
# Arguments are passed to the GUI. The workspace is found from this file (src/tita_control_panel/).
set -e
PANEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd "$PANEL_DIR/../.." && pwd)"
cd "$WS"

source /opt/ros/humble/setup.bash
echo "[run_cpp] colcon build --packages-select tita_panel_telemetry tita_panel_gui (in $WS)"
colcon build --packages-select tita_panel_telemetry tita_panel_gui
source install/setup.bash

GUI="$WS/install/tita_panel_gui/lib/tita_panel_gui/tita_panel"
if [ ! -x "$GUI" ]; then
  echo "[run_cpp] $GUI not built (Qt5 Widgets or yaml-cpp development files missing?)"
  exit 1
fi
echo "[run_cpp] starting $GUI $*"
exec "$GUI" "$@"
