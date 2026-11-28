// panel.yaml: credentials, setup, terminals, telemetry and buttons.
#pragma once

#include <QString>
#include <vector>

namespace panel
{
struct InputSpec
{
  QString key, default_value, hint, type = "text", label;  // type: text | path | remote_path | flags | names
};

struct ButtonSpec
{
  QString name, command, kind = "process", where, group = "Other";
  bool sudo = false, confirm = false, setup_false = false, requires_connection = false, paste = false,
       password = false;
  std::vector<InputSpec> inputs;
};

struct Login
{
  QString name, host, user;
};

struct PanelConfig
{
  QString robot_host, robot_user, robot_setup = "true";
  QString local_setup = "true", embedded_terminal = "xterm", terminal = "gnome-terminal --";
  double window_s = 10, rate_hz = 10;
  std::vector<Login> logins;
  std::vector<ButtonSpec> buttons;
};

PanelConfig loadConfig(const QString & path);  // throws std::exception on a bad file
}  // namespace panel
