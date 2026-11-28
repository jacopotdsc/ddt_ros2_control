#include "config.hpp"

#include <yaml-cpp/yaml.h>

namespace panel
{
namespace
{
QString text(const YAML::Node & node, const char * key, const QString & fallback = "")
{
  if (!node || !node.IsMap() || !node[key] || node[key].IsNull()) {
    return fallback;
  }
  return QString::fromStdString(node[key].as<std::string>());
}

bool flag(const YAML::Node & node, const char * key)
{
  return node[key] && !node[key].IsNull() && node[key].as<bool>();
}

double number(const YAML::Node & node, const char * key, double fallback)
{
  return node && node[key] && !node[key].IsNull() ? node[key].as<double>() : fallback;
}

InputSpec input(const YAML::Node & n)
{
  InputSpec spec;
  spec.key = text(n, "key");
  spec.default_value = text(n, "default");
  spec.hint = text(n, "hint", spec.key);
  spec.type = text(n, "type", "text");
  spec.label = text(n, "label");
  return spec;
}
}  // namespace

PanelConfig loadConfig(const QString & path)
{
  YAML::Node root = YAML::LoadFile(path.toStdString());
  PanelConfig c;
  YAML::Node robot = root["robot"];
  c.robot_host = text(robot, "host");
  c.robot_user = text(robot, "user");
  c.robot_setup = text(robot, "setup", "true");
  YAML::Node local = root["local"];
  c.local_setup = text(local, "setup", "true");
  c.embedded_terminal = text(local, "embedded_terminal", "xterm");
  c.terminal = text(local, "terminal", "gnome-terminal --");
  YAML::Node telemetry = root["telemetry"];
  c.window_s = number(telemetry, "window_s", 10);
  c.rate_hz = number(telemetry, "rate_hz", 10);
  if (root["logins"] && root["logins"].IsSequence()) {
    for (const auto & l : root["logins"]) {
      c.logins.push_back({text(l, "name", text(l, "host", "?")), text(l, "host"), text(l, "user")});
    }
  }
  if (root["buttons"] && root["buttons"].IsSequence()) {
    for (const auto & b : root["buttons"]) {
      ButtonSpec s;
      s.name = text(b, "name");
      s.command = text(b, "command").trimmed();
      s.kind = text(b, "kind", "process");
      s.where = text(b, "where");
      s.group = text(b, "group", "Other");
      s.sudo = flag(b, "sudo");
      s.confirm = flag(b, "confirm");
      s.setup_false = b["setup"] && !b["setup"].IsNull() && !b["setup"].as<bool>();  // only an explicit false
      s.requires_connection = flag(b, "requires_connection");
      s.paste = flag(b, "paste");
      s.password = flag(b, "password");
      if (b["inputs"] && b["inputs"].IsSequence() && b["inputs"].size() > 0) {
        for (const auto & i : b["inputs"]) {
          s.inputs.push_back(input(i));
        }
      } else if (b["input"] && b["input"].IsMap()) {
        s.inputs.push_back(input(b["input"]));
      }
      c.buttons.push_back(s);
    }
  }
  return c;
}
}  // namespace panel
