#include "button_row.hpp"

#include <QFontMetrics>
#include <QHBoxLayout>
#include <QVBoxLayout>

#include "common.hpp"

namespace panel
{
ButtonRow::ButtonRow(const ButtonSpec & b, QWidget * parent)
: QWidget(parent), button(b), task(std::make_unique<Task>(b.name))
{
  const QString kind = button.kind;
  dot = new QLabel("●");
  name = new QLabel("<b>" + button.name + "</b>");  // rich text, not escaped
  chip = new QLabel();
  state = new QLabel();
  state->setObjectName("command");
  std::map<QString, QLabel *> input_labels;  // optional fixed text shown before a box ("label")
  for (const auto & spec : button.inputs) {
    if (!spec.label.isEmpty()) {
      auto * label = new QLabel(spec.label);
      label->setObjectName("mono");
      input_labels[spec.key] = label;
    }
    auto * box = new QLineEdit(spec.default_value);
    box->setPlaceholderText(spec.hint);
    QString where = spec.type == "remote_path" ? "of the robot" : "of the machine that runs it";
    QString key = "{" + spec.key + "}";
    if (spec.type == "path" || spec.type == "remote_path") {
      box->setToolTip(key + " in the command: path relative to the home folder " + where +
                      ", or ~/… or /… (letters, digits, _ - . /)");
    } else if (spec.type == "flags") {
      box->setToolTip(key + " in the command: short options like -r -C");
    } else if (spec.type == "names") {
      box->setToolTip(key + " in the command: names separated by spaces, may be empty");
    } else {
      box->setToolTip(key + " in the command (letters, digits, _ - .)");
    }
    box->setFixedWidth(spec.type == "flags" ? 60 : 170);
    inputs.emplace_back(spec, box);
  }
  start = new QPushButton(kind == "terminal" || kind == "embedded" ? "▶ Open" : "▶ Start");
  start->setObjectName("start");
  stop = new QPushButton("■ Stop");
  stop->setObjectName("stop");
  stop->setVisible(kind == "process" || kind == "embedded" || kind == "terminal");
  // embedded + paste: the command is not run, this button types it in the terminal prompt
  if (kind == "embedded" && button.paste) {
    paste = new QPushButton("⎘ Paste command");
    paste->setToolTip("type the command in the terminal prompt (it runs when you press Enter)");
  }
  QString command_text = button.command.isEmpty() ? "(interactive shell)" : button.command;
  command = new QLabel(command_text.section('\n', 0, 0) + (command_text.contains('\n') ? " …" : ""));
  command->setObjectName("mono");
  command->setToolTip(command_text);
  command->setTextInteractionFlags(Qt::TextSelectableByMouse);
  // long commands wrap (at spaces) within ~75% of the row width, so they never run under Start / Stop
  // (full command in the tooltip)
  command->setWordWrap(true);
  QSizePolicy command_policy(QSizePolicy::Ignored, QSizePolicy::Preferred);
  command_policy.setHeightForWidth(true);
  command->setSizePolicy(command_policy);
  console = new QLabel("");
  console->setObjectName("console");
  int line = QFontMetrics(QFont(MONO_FAMILY, MONO_PT)).lineSpacing();
  console->setFixedHeight(line * LOG_LINES + 10);  // 3 lines + padding
  console->setAlignment(Qt::AlignTop | Qt::AlignLeft);
  console->setTextInteractionFlags(Qt::TextSelectableByMouse);
  console->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
  console->setVisible(false);  // shown after the first Start
  has_console_ = kind != "terminal" && kind != "embedded";
  embedded = kind == "embedded";
  if (embedded) {
    embed = new QWidget();
    embed->setAttribute(Qt::WA_NativeWindow);
    embed->setFixedHeight(EMBED_HEIGHT);
    embed->setStyleSheet("background: #111214;");
    embed->setVisible(false);
    task->embed = embed;
  }
  if (embedded || kind == "terminal") {
    task->stop_signal = SIGTERM;  // the terminal closes; what runs in it gets the hangup
  }

  auto * top = new QHBoxLayout();
  top->addWidget(dot);
  top->addWidget(name);
  for (const auto & [spec, box] : inputs) {
    if (input_labels.count(spec.key)) {
      top->addWidget(input_labels[spec.key]);
    }
    top->addWidget(box);
  }
  top->addWidget(chip);
  if (paste != nullptr) {
    top->addWidget(paste);
  }
  top->addWidget(state);
  top->addStretch(1);
  top->addWidget(start);
  top->addWidget(stop);
  auto * layout = new QVBoxLayout(this);
  layout->setContentsMargins(4, 4, 4, 6);
  layout->setSpacing(3);
  layout->addLayout(top);
  auto * command_row = new QHBoxLayout();
  command_row->addWidget(command, 3);
  command_row->addStretch(1);
  layout->addLayout(command_row);
  layout->addWidget(console);
  if (embed != nullptr) {
    layout->addWidget(embed);
  }
}

void ButtonRow::setCompact(bool compact)
{
  // only widths: the vertical spacing stays as on a large screen
  for (auto & [spec, box] : inputs) {
    box->setFixedWidth(spec.type == "flags" ? (compact ? 30 : 60) : (compact ? 85 : 170));
  }
}

void ButtonRow::refresh(bool target_robot, bool can_start)
{
  Snapshot s = task->snapshot();
  bool running = s.state == "running";
  // embedded terminal: a local xterm whose shell is on the robot (ssh) or here
  // terminals (embedded or window): a local program whose shell is on the robot (ssh) or here
  bool where_robot = embedded || button.kind == "terminal" ? target_robot : (running ? s.on_robot : target_robot);
  QString colour, text;
  if (running) {
    colour = GREEN;
    text = "running";
  } else if (s.state == "done") {
    colour = s.exit_code == 0 ? MUTED : RED;
    text = QString(s.exit_code == 0 ? "done (%1)" : "error (%1)").arg(s.exit_code);
  } else {
    colour = "#55595f";
  }
  QString key = QStringList{colour, text, where_robot ? "1" : "0", running ? "1" : "0", can_start ? "1" : "0",
                            s.lines.join('\n')}.join('\x1f');
  if (key == last_) {
    return;
  }
  last_ = key;
  dot->setStyleSheet(QString("color: %1; font-size: 14pt;").arg(colour));
  state->setText(text);
  chip->setText(where_robot ? "robot" : "PC");
  chip->setStyleSheet(chipStyle(where_robot ? "#1f5f99" : "#4a4d52"));
  start->setEnabled(!running && can_start);
  stop->setEnabled(running);
  for (auto & [spec, box] : inputs) {
    box->setEnabled(!running);
  }
  console->setText(s.lines.join('\n'));
  console->setVisible(has_console_ && s.state != "off");
  if (embed != nullptr) {
    embed->setVisible(running);
    if (!running) {
      task->killTmux();  // terminal closed: no tmux server left behind
    }
  }
  if (paste != nullptr) {
    paste->setEnabled(running);
  }
}
}  // namespace panel
