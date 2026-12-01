// Copyright (c) 2023 Direct Drive Technology Co., Ltd. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "teleop_command/teleop_command_node.hpp"

#include <algorithm>
namespace teleop_command
{
TeleopCmdNode::TeleopCmdNode(const rclcpp::NodeOptions & options) : Node("teleop_command", options)
{
}
void TeleopCmdNode::init()
{
  try {
    param_listener_ = std::make_shared<ParamListener>(shared_from_this());
    params_ = param_listener_->get_params();
  } catch (const std::exception & e) {
    fprintf(stderr, "Exception thrown during init stage with message: %s \n", e.what());
    return;
  }
  rclcpp::QoS qos(rclcpp::QoSInitialization::from_rmw(rmw_qos_profile_default));
  qos.reliability(RMW_QOS_POLICY_RELIABILITY_RELIABLE);
  qos.durability(RMW_QOS_POLICY_DURABILITY_TRANSIENT_LOCAL);
  qos.history(RMW_QOS_POLICY_HISTORY_KEEP_LAST).keep_last(10);

  // publishers
  joy_publisher_ =
    this->create_publisher<sensor_msgs::msg::Joy>(ros_topic::joy, rclcpp::SystemDefaultsQoS());
  cmd_vel_publisher_ = this->create_publisher<geometry_msgs::msg::Twist>(
    ros_topic::manager_twist_command, rclcpp::SystemDefaultsQoS());
  posestamped_publisher_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
    ros_topic::manager_pose_command, rclcpp::SystemDefaultsQoS());
  fsm_goal_publisher_ =
    this->create_publisher<std_msgs::msg::String>(ros_topic::manager_key_command, qos);

  realtime_joy_publisher_ =
    std::make_shared<realtime_tools::RealtimePublisher<sensor_msgs::msg::Joy>>(joy_publisher_);
  realtime_cmd_vel_publisher_ =
    std::make_shared<realtime_tools::RealtimePublisher<geometry_msgs::msg::Twist>>(
      cmd_vel_publisher_);
  realtime_posestamped_publisher_ =
    std::make_shared<realtime_tools::RealtimePublisher<geometry_msgs::msg::PoseStamped>>(
      posestamped_publisher_);
  realtime_fsm_goal_publisher_ =
    std::make_shared<realtime_tools::RealtimePublisher<std_msgs::msg::String>>(fsm_goal_publisher_);
  realtime_joy_publisher_->msg_.header.frame_id = "joy";
  realtime_joy_publisher_->msg_.axes.resize(params_.joystick_axes_size, 0);
  realtime_joy_publisher_->msg_.buttons.resize(params_.joystick_buttons_size, 0);
  joy_msg_ = std::make_shared<sensor_msgs::msg::Joy>();
  *joy_msg_ = realtime_joy_publisher_->msg_;
  // fsm_goal_cb runs at every radio packet (crsf_dataread_cb), not on a timer.
  fsm_state_subscription_ = this->create_subscription<std_msgs::msg::String>(
    ros_topic::fsm_state, rclcpp::QoS(1).reliable().transient_local(),
    [this](const std_msgs::msg::String::SharedPtr msg) {
      std::lock_guard<std::mutex> lock(fsm_state_mutex_);
      fsm_state_ = msg->data;
    });

  // others
  this->crsf_transfer_data_.quadruped_mode = 0;
  this->crsf_transfer_data_.button_mode = 0;
  crsf_ = std::make_unique<CRSF>(params_.uart_interface);
  crsf_->onDataReceived(std::bind(&TeleopCmdNode::crsf_dataread_cb, this, std::placeholders::_1));
  crsf_->onModeReceived(std::bind(&TeleopCmdNode::crsf_moderead_cb, this, std::placeholders::_1));
  crsf_->begin();
}
void TeleopCmdNode::cmd_vel_cb()
{
  if (realtime_cmd_vel_publisher_ && realtime_cmd_vel_publisher_->trylock()) {
    auto & msg = realtime_cmd_vel_publisher_->msg_;
    int index = static_cast<int>(std::clamp(1 - joy_msg_->axes[7], 0.0f, 2.0f));
    auto speed_ratio = params_.speed_ratio[index];
    // stick clipped to [-1, 1]: the command never exceeds max_twist_linear / max_twist_angular
    // (the radio channels can go slightly past the calibrated ends)
    msg.linear.x = -std::clamp(joy_msg_->axes[2], -1.0f, 1.0f) * params_.max_twist_linear * speed_ratio;
    msg.angular.z = std::clamp(joy_msg_->axes[3], -1.0f, 1.0f) * params_.max_twist_angular * speed_ratio;
    // Right stick (ROLL, PITCH) is the safety (fsm_goal_cb) and ADJUST_HEIGHT selects the height:
    // no vy / vz from the radio.
    msg.linear.y = 0.0;
    msg.linear.z = 0.0;

    realtime_cmd_vel_publisher_->unlockAndPublish();
  }
}

void TeleopCmdNode::posestamped_cb()
{
  if (realtime_posestamped_publisher_ && realtime_posestamped_publisher_->trylock()) {
    auto & msg = realtime_posestamped_publisher_->msg_;
    if (msg.header.stamp.sec == 0 && msg.header.stamp.nanosec == 0) {
      msg.header.stamp = this->now();
    }
    // period_ = this->now() - rclcpp::Time(msg.header.stamp);
    // RCLCPP_INFO(this->get_logger(), "Duration is %f seconds", period_.seconds());
    msg.header.stamp = this->now();
    // double roll, pitch, yaw;
    // if (joy_msg_->axes[7] == 1) {  // 右switch低位
    //   roll_ = -joy_msg_->axes[0] * params_.orientation_ratio;
    //   pitch_ = -joy_msg_->axes[1] * params_.orientation_ratio;
    // } else if (joy_msg_->axes[7] == 0) {                // 右switch中位
    //   y_ = joy_msg_->axes[0] * params_.position_ratio;  // * params_.position_ratio;
    // if (joy_msg_->axes[5] == 0) {
    // z_ -= joy_msg_->axes[1] * period_.seconds() *
    //       params_.position_ratio;  //-joy_msg_->axes[1] * params_.position_ratio;
    // z_ = clamp<double>(z_, params_.position_z_limits[0], params_.position_z_limits[1]);
    // } else
    // Height from ADJUST_HEIGHT (CH6): low / medium / high = height_targets[0 / 1 / 2].
    // CROUCH: the lowest one, so MPX lowers the robot before handing off to transform_down.
    int height_index = static_cast<int>(std::clamp(1 - joy_msg_->axes[ADJUST_HEIGHT], 0.0f, 2.0f));
    if (joy_msg_->axes[STAND_AND_CROUCH] == CROUCH) height_index = 0;
    // No roll / pitch from the right stick: it is the safety (fsm_goal_cb).
    double roll{0}, pitch{0}, yaw{0}, x{0}, y{0}, z{params_.height_targets[height_index]};
    // } else {      // 右switch高位
    //   yaw_ = joy_msg_->axes[0] * params_.orientation_ratio;
    // }

    tf2::Quaternion q;
    q.setRPY(roll, pitch, yaw);
    msg.pose.orientation.x = q.getX();
    msg.pose.orientation.y = q.getY();
    msg.pose.orientation.z = q.getZ();
    msg.pose.orientation.w = q.getW();
    msg.pose.position.x = x;
    msg.pose.position.y = y;
    msg.pose.position.z = z;
    realtime_posestamped_publisher_->unlockAndPublish();
  }
}

void TeleopCmdNode::fsm_goal_cb()
{
  if (realtime_fsm_goal_publisher_ && realtime_fsm_goal_publisher_->trylock()) {
    // RCLCPP_WARN_THROTTLE(
    //   this->get_logger(), *this->get_clock(), 5000, "fsm goal in called");
    auto & msg = realtime_fsm_goal_publisher_->msg_;
    std::string key;  // switch that set msg.data, printed with the change below
    // Safety: JUMP pulled OR right stick moved (more than half way on ROLL or PITCH).
    const bool safety = joy_msg_->axes[JUMP] == JUMP_PULLED ||
                        std::abs(joy_msg_->axes[ROLL]) > 0.5 ||
                        std::abs(joy_msg_->axes[PITCH]) > 0.5;
    if (safety) {  // always, armed or not -> idle, disarmed
      if (armed_) RCLCPP_WARN(this->get_logger(), "FSM: safety (JUMP or right stick), disarmed");
      msg.data = "idle";
      key = joy_msg_->axes[JUMP] == JUMP_PULLED ? "JUMP pulled" : "right stick";
      armed_ = false;
    }

    // Armed only from no safety (JUMP released), both sticks centred, SPEED low, HEIGHT low and
    // CROUCH: it never stands up at once.
    if (!armed_ && arming_blockers(joy_msg_->axes).empty()) {
      armed_ = true;
      RCLCPP_WARN(this->get_logger(), "FSM: armed (JUMP released, sticks centred, SPEED low, HEIGHT low, CROUCH)");
    }

    std::string state;  // current rl_controller FSM state ("" until the first fsm_state)
    {
      std::lock_guard<std::mutex> lock(fsm_state_mutex_);
      state = fsm_state_;
    }
    const bool folded = state.empty() || state == "idle" || state == "transform_down";

    // Folded: every stick / switch must stay in the arming position (sticks centred, SPEED low,
    // HEIGHT low), except CH5 (STAND stands up), otherwise disarmed at once (not only at STAND)
    // and the arming hint below is printed. Standing, the sticks drive.
    if (armed_ && folded && joy_key_msg_.data != "transform_up") {
      auto blockers = arming_blockers(joy_msg_->axes);
      blockers.erase(std::remove(blockers.begin(), blockers.end(), STAND_AND_CROUCH), blockers.end());
      if (!blockers.empty()) {
        armed_ = false;
        RCLCPP_WARN(this->get_logger(),
                    "FSM: stick or switch out of the arming position while folded, disarmed");
      }
    }

    if (!armed_) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "FSM: not armed. Check JUMP released, both sticks centred, SPEED low, HEIGHT low, and CROUCH");
      if (joy_msg_->axes[STAND_AND_CROUCH] == STAND) {  // trying to stand up while not armed
        std::string wrong;
        if (joy_msg_->axes[JUMP] == JUMP_PULLED) wrong += " JUMP pulled (release it);";
        if (std::abs(joy_msg_->axes[ROLL]) > kStickCentred ||
            std::abs(joy_msg_->axes[PITCH]) > kStickCentred) {
          wrong += " right stick moved (centre it);";
        }
        if (std::abs(joy_msg_->axes[FORWARD]) > kStickCentred ||
            std::abs(joy_msg_->axes[YAW]) > kStickCentred) {
          wrong += " left stick moved (centre it);";
        }
        if (joy_msg_->axes[SPEED_REGULATION] != SPEED_LOW) wrong += " SPEED not low (put it low);";
        if (joy_msg_->axes[ADJUST_HEIGHT] != HEIGHT_LOW) wrong += " HEIGHT not low (put it low);";
        wrong += " STAND (put CROUCH, then STAND again)";
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 500,
                             "FSM: STAND ignored, not armed. Put the switches in the arming "
                             "position:%s",
                             wrong.c_str());
      }
    }
    else {
      if (joy_msg_->axes[STAND_AND_CROUCH] == CROUCH) {
        msg.data = "transform_down";
        key = "CROUCH";
      } else if (joy_msg_->axes[STAND_AND_CROUCH] == STAND) {
        // Controller chosen by SPEED: low none (stand up, no controller request), medium and high
        // mpc (high will select residual once its network exists).
        std::string target;
        key = "STAND, SPEED low";
        if (joy_msg_->axes[SPEED_REGULATION] == SPEED_MEDIUM) {
          target = "mpc";
          key = "STAND, SPEED medium";
        } else if (joy_msg_->axes[SPEED_REGULATION] == SPEED_HIGH) {
          target = "mpc";
          key = "STAND, SPEED high";
        }
        if (folded) {
          msg.data = "transform_up";  // stand up first: idle accepts only transform_up
        } else if (target.empty()) {
          msg.data = joy_key_msg_.data;  // SPEED low: nothing new requested
        } else {
          msg.data = target;
        }
      }
    }
    if (joy_key_msg_.data != msg.data) {
      RCLCPP_WARN(this->get_logger(), "FSM: %s -> %s (%s)", joy_key_msg_.data.c_str(), msg.data.c_str(), key.c_str());
      joy_key_msg_.data = msg.data;
      realtime_fsm_goal_publisher_->unlockAndPublish();  // only publish when data changed
    } else {
      realtime_fsm_goal_publisher_->unlock();
    }
  } else {
    RCLCPP_WARN(this->get_logger(), "Publish \"fsm_goal_cb\" lock failed");
  }
}

void TeleopCmdNode::crsf_moderead_cb(const uint8_t data[])
{
  switch (data[0]) {
    case CRSF_CUSTOMER_CMD_DISCONNECT:
      RCLCPP_INFO(this->get_logger(), "link disconnect");
      break;
    case CRSF_CUSTOMER_CMD_IS_BINGDING:
      RCLCPP_INFO(this->get_logger(), "elrs is in binding");
      break;
    case CRSF_CUSTOMER_CMD_UART_LINKED:
      RCLCPP_INFO(this->get_logger(), "elrs uart connect success");
      break;
    default:
      break;
  }
}

void TeleopCmdNode::crsf_dataread_cb(const uint16_t channels[])
{
  if (!params_.use_sdk) {
    if (realtime_joy_publisher_ && realtime_joy_publisher_->trylock()) {
      auto & msg = realtime_joy_publisher_->msg_;
      msg.header.stamp = this->now();
      auto normalize = [this](float input, float min, float range) -> float {
        return ((input - min) / range) * 2 - 1;
      };
      float normalized1 = -1.0 * normalize(channels[0], 172, 1638);
      float normalized2 = -1.0 * normalize(channels[1], 172, 1638);
      float normalized3 = -1.0 * normalize(channels[2], 172, 1638);
      float normalized4 = -1.0 * normalize(channels[3], 172, 1638);
      if (std::abs(normalized1) < params_.joystick_deadzone) normalized1 = 0.0;
      if (std::abs(normalized2) < params_.joystick_deadzone) normalized2 = 0.0;
      if (std::abs(normalized3) < params_.joystick_deadzone) normalized3 = 0.0;
      if (std::abs(normalized4) < params_.joystick_deadzone) normalized4 = 0.0;
      msg.axes[0] = (normalized1);
      msg.axes[1] = (normalized2);
      msg.axes[2] = (normalized3);
      msg.axes[3] = (normalized4);
      msg.axes[4] = (-(static_cast<int>(channels[4]) / 800 - 1));
      msg.axes[5] = (-(static_cast<int>(channels[5]) / 900 - 1));
      msg.axes[6] = (-(static_cast<int>(channels[6]) / 800 - 1));
      msg.axes[7] = (-(static_cast<int>(channels[7]) / 900 - 1));
      msg.buttons[0] = static_cast<int>(channels[8] - 988) / 4;  // debug, not use
      *joy_msg_ = msg;
      realtime_joy_publisher_->unlockAndPublish();
      fsm_goal_cb();
      cmd_vel_cb();
      posestamped_cb();
    }
  }
  // channels[8] process as button
  int axis_value = static_cast<int>(channels[8] - 988) / 4;
  // only master can use mode change when joined
  if (this->last_key == 0 && axis_value) {
    if (axis_value == USE_SDK) {
      if (!this->crsf_transfer_data_.use_sdk) {
        params_.use_sdk = true;
        this->crsf_transfer_data_.use_sdk = 1;
      } else {
        params_.use_sdk = false;
        this->crsf_transfer_data_.use_sdk = 0;
      }
    }
  }
  this->last_key = axis_value;

  crsf_->setTransferBackData(
    reinterpret_cast<uint8_t *>(&crsf_transfer_data_), 0, sizeof(crsf_transfer_data_));
}

}  // namespace teleop_command
