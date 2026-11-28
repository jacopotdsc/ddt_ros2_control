// TITA telemetry for the control panel: read-only ROS node, one JSON line on stdout at <rate_hz>
// (argument, default 10).
//
// Run on the robot by the panel over SSH, or on this PC when the panel is not connected. It only
// subscribes, it never publishes. Single-threaded executor: callbacks and output never run together.

#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <regex>
#include <string>
#include <vector>

#include "geometry_msgs/msg/point_stamped.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rcl_interfaces/msg/log.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/battery_state.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/string.hpp"

namespace
{
// Topics (relative names = robot namespace, as in ros_utils/topic_names.hpp)
const char * TOPIC_FSM_STATE = "fsm_state";
const char * TOPIC_CMD_KEY = "command/cmd_key";
const char * TOPIC_CMD_TWIST = "command/cmd_twist";
const char * TOPIC_CMD_POSE = "command/cmd_pose";
const char * TOPIC_FILTERED_STATE = "filtered_state";
const char * TOPIC_MPX_COM = "mpx/estimate/com";
const char * TOPIC_JOINT_STATES = "joint_states";  // ros2_control loop (low-level controller) rate
const char * TOPIC_ROSOUT = "/rosout";
const std::vector<std::pair<std::string, std::string>> BATTERY_TOPICS = {
  {"battery_left", "/tita4267305/system/battery/left"},
  {"battery_right", "/tita4267305/system/battery/right"}};
// Logger names (node names) whose log lines are read
const char * TELEOP_NODE = "teleop_command";
const char * MPX_NODE = "controller";
const char * WBC_NODE = "wbc";
constexpr double DEFAULT_RATE_HZ = 10.0;
constexpr double RATE_WINDOW_S = 1.0;  // joint_states rate: messages counted over this window

// ---- JSON values (NaN / Infinity written as NaN / Infinity, non-ASCII as \uXXXX)
std::string json_number(double value)
{
  if (std::isnan(value)) {
    return "NaN";
  }
  if (std::isinf(value)) {
    return value > 0 ? "Infinity" : "-Infinity";
  }
  char text[40];
  for (int precision = 1; precision <= 17; ++precision) {  // shortest text that reads back equal
    std::snprintf(text, sizeof(text), "%.*g", precision, value);
    if (std::strtod(text, nullptr) == value) {
      break;
    }
  }
  std::string out(text);
  if (out.find_first_of(".e") == std::string::npos) {
    out += ".0";  // a float stays a float (25 -> 25.0)
  }
  return out;
}

std::string json_string(const std::string & value)
{
  std::string out = "\"";
  char escape[16];
  for (size_t i = 0; i < value.size(); ++i) {
    unsigned char c = value[i];
    if (c == '"') {
      out += "\\\"";
    } else if (c == '\\') {
      out += "\\\\";
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else if (c < 0x20) {
      std::snprintf(escape, sizeof(escape), "\\u%04x", c);
      out += escape;
    } else if (c < 0x80) {
      out += static_cast<char>(c);
    } else {  // UTF-8 -> \uXXXX (ensure_ascii), surrogate pairs above U+FFFF
      int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
      unsigned int code = c & (0x3F >> extra);
      for (int k = 0; k < extra && i + 1 < value.size(); ++k) {
        code = (code << 6) | (static_cast<unsigned char>(value[++i]) & 0x3F);
      }
      if (code >= 0x10000) {
        code -= 0x10000;
        std::snprintf(escape, sizeof(escape), "\\u%04x\\u%04x", 0xD800 + (code >> 10),
                      0xDC00 + (code & 0x3FF));
      } else {
        std::snprintf(escape, sizeof(escape), "\\u%04x", code);
      }
      out += escape;
    }
  }
  return out + "\"";
}

double round3(double value) { return std::round(value * 1000.0) / 1000.0; }

double degrees(double radians) { return radians * 180.0 / M_PI; }

double wall_time()
{
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}
}  // namespace

class Telemetry : public rclcpp::Node
{
public:
  explicit Telemetry(double rate_hz)
  : Node("tita_panel_telemetry")
  {
    auto latched = rclcpp::QoS(1).reliable().transient_local();
    auto key_qos = rclcpp::QoS(10).reliable().transient_local();
    auto best_effort = rclcpp::QoS(1).best_effort();
    auto reliable = rclcpp::QoS(50).reliable();

    subscriptions_.push_back(create_subscription<std_msgs::msg::String>(
      TOPIC_FSM_STATE, latched,
      [this](const std_msgs::msg::String & m) { values_["fsm_state"] = json_string(m.data); }));
    subscriptions_.push_back(create_subscription<std_msgs::msg::String>(
      TOPIC_CMD_KEY, key_qos,
      [this](const std_msgs::msg::String & m) { values_["cmd_key"] = json_string(m.data); }));
    subscriptions_.push_back(create_subscription<geometry_msgs::msg::Twist>(
      TOPIC_CMD_TWIST, 10, [this](const geometry_msgs::msg::Twist & m) {
        values_["vx_cmd"] = json_number(m.linear.x);
        values_["wz_cmd"] = json_number(m.angular.z);
      }));
    subscriptions_.push_back(create_subscription<geometry_msgs::msg::PoseStamped>(
      TOPIC_CMD_POSE, 10, [this](const geometry_msgs::msg::PoseStamped & m) {
        values_["com_z_cmd"] = json_number(m.pose.position.z);
      }));
    subscriptions_.push_back(create_subscription<nav_msgs::msg::Odometry>(
      TOPIC_FILTERED_STATE, best_effort,
      [this](const nav_msgs::msg::Odometry & m) { on_filtered_state(m); }));
    subscriptions_.push_back(create_subscription<geometry_msgs::msg::PointStamped>(
      TOPIC_MPX_COM, best_effort, [this](const geometry_msgs::msg::PointStamped & m) {
        values_["com_z_mpx"] = json_number(m.point.z);
      }));
    subscriptions_.push_back(create_subscription<sensor_msgs::msg::JointState>(
      TOPIC_JOINT_STATES, best_effort,
      [this](const sensor_msgs::msg::JointState &) { ++joint_states_count_; }));
    subscriptions_.push_back(create_subscription<rcl_interfaces::msg::Log>(
      TOPIC_ROSOUT, reliable, [this](const rcl_interfaces::msg::Log & m) { on_rosout(m); }));
    for (const auto & [key, topic] : BATTERY_TOPICS) {
      std::string k = key;
      subscriptions_.push_back(create_subscription<sensor_msgs::msg::BatteryState>(
        topic, 10, [this, k](const sensor_msgs::msg::BatteryState & m) { on_battery(k, m); }));
    }

    rate_window_start_ = wall_time();
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate_hz), [this]() { print_values(); });
  }

private:
  void on_filtered_state(const nav_msgs::msg::Odometry & m)
  {
    values_["vx_meas"] = json_number(m.twist.twist.linear.x);
    values_["wz_meas"] = json_number(m.twist.twist.angular.z);
    const auto & q = m.pose.pose.orientation;
    values_["roll_deg"] = json_number(
      degrees(std::atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))));
    values_["pitch_deg"] = json_number(
      degrees(std::asin(std::max(-1.0, std::min(1.0, 2 * (q.w * q.y - q.z * q.x))))));
    values_["yaw_deg"] = json_number(
      degrees(std::atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))));
  }

  void on_rosout(const rcl_interfaces::msg::Log & m)
  {
    std::string node = m.name.substr(m.name.rfind('.') == std::string::npos ? 0 : m.name.rfind('.') + 1);
    std::smatch match;
    if (node == TELEOP_NODE) {
      if (m.msg.find("FSM: armed") != std::string::npos) {
        values_["armed"] = "true";
      } else if (m.msg.find("not armed") != std::string::npos ||
                 m.msg.find("disarmed") != std::string::npos) {
        values_["armed"] = "false";
      }
    } else if (node == MPX_NODE) {
      if (std::regex_search(m.msg, match, mpc_rate_)) {
        values_["mpx_hz"] = json_number(std::stod(match[1].str()));
        values_["mpx_invalid"] = match[2].str();
      }
    } else if (node == WBC_NODE) {
      if (std::regex_search(m.msg, match, wbc_rate_)) {
        values_["wbc_hz"] = json_number(std::stod(match[1].str()));
        values_["wbc_invalid"] = match[2].str();
      }
    }
  }

  void on_battery(const std::string & key, const sensor_msgs::msg::BatteryState & m)
  {
    // numeric fields whose name contains volt / percent / soc / current, in message order
    values_[key] = "{\"voltage\": " + json_number(round3(m.voltage)) + ", \"current\": " +
                   json_number(round3(m.current)) + ", \"percentage\": " +
                   json_number(round3(m.percentage)) + "}";
  }

  void print_values()
  {
    double now = wall_time();
    if (now - rate_window_start_ >= RATE_WINDOW_S) {
      values_["llc_hz"] = json_number(joint_states_count_ / (now - rate_window_start_));
      joint_states_count_ = 0;
      rate_window_start_ = now;
    }
    values_["time"] = json_number(now);
    std::string line = "{";
    for (const auto & [key, value] : values_) {
      line += (line.size() > 1 ? ", " : "") + json_string(key) + ": " + value;
    }
    line += "}\n";
    if (std::fwrite(line.data(), 1, line.size(), stdout) != line.size() || std::fflush(stdout) != 0) {
      rclcpp::shutdown();  // the panel closed the pipe / SSH channel
    }
  }

  std::map<std::string, std::string> values_;  // key -> JSON value
  std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions_;
  rclcpp::TimerBase::SharedPtr timer_;
  long joint_states_count_ = 0;
  double rate_window_start_ = 0.0;
  const std::regex mpc_rate_{R"(MPC: ([0-9.]+) Hz.*invalid=(\d+))"};
  const std::regex wbc_rate_{R"(WBC: ([0-9.]+) Hz.*invalid=(\d+))"};
};

int main(int argc, char ** argv)
{
  double rate_hz = argc > 1 ? std::atof(argv[1]) : DEFAULT_RATE_HZ;
  if (!(rate_hz > 0)) {
    rate_hz = DEFAULT_RATE_HZ;
  }
  std::signal(SIGPIPE, SIG_IGN);  // closed pipe: fwrite fails and the node ends (no crash)
  char * no_args[] = {argv[0]};
  rclcpp::init(1, no_args);  // like rclpy.init(args=[]): no ROS arguments from the command line
  auto node = std::make_shared<Telemetry>(rate_hz);
  rclcpp::spin(node);
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return 0;
}
