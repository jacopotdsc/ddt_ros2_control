// One button (row): status dot, name, text boxes, where chip, Start/Stop, command and last output lines.
#pragma once

#include <map>
#include <memory>
#include <utility>
#include <vector>

#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QWidget>

#include "config.hpp"
#include "task.hpp"

namespace panel
{
class ButtonRow : public QWidget
{
public:
  ButtonRow(const ButtonSpec & button, QWidget * parent = nullptr);
  void refresh(bool target_robot, bool can_start);
  // small screen: narrower text boxes (no horizontal scroll); heights unchanged
  void setCompact(bool compact);

  ButtonSpec button;
  std::unique_ptr<Task> task;
  QLabel *dot, *name, *chip, *state, *command, *console;
  QPushButton *start, *stop, *paste = nullptr;
  std::vector<std::pair<InputSpec, QLineEdit *>> inputs;
  bool embedded = false;
  QWidget * embed = nullptr;  // kind: embedded: native child window the xterm is drawn into

private:
  bool has_console_ = true;
  QString last_;
};
}  // namespace panel
