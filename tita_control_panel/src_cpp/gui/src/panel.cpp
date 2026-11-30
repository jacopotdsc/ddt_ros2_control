#include "panel.hpp"

#include <unistd.h>

#include <csignal>
#include <cmath>

#include <QApplication>
#include <QFileInfo>
#include <QFontMetrics>
#include <QFrame>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QJsonDocument>
#include <QMessageBox>
#include <QRegularExpression>
#include <QScreen>
#include <QScrollArea>
#include <QWindow>
#include <QSplitter>
#include <QVBoxLayout>

#include "common.hpp"
#include "hotspot.hpp"

namespace panel
{
volatile std::sig_atomic_t close_requested = 0;  // set by SIGINT / SIGTERM / SIGHUP (main.cpp)

Panel::Panel(const QString & config_path)
: telemetry("telemetry", [this](const QString & line) { onTelemetryLine(line); })
{
  config_ = loadConfig(config_path);
  embedded_terminal_ = shellSplit(config_.embedded_terminal);
  QString terminal = config_.terminal;
  terminal_ = shellSplit(terminal.replace("{panel_dir}", PANEL_DIR));

  setWindowTitle(QString("TITA control panel (%1)").arg(QFileInfo(config_path).fileName()));
  auto * central = new QWidget();
  auto * layout = new QVBoxLayout(central);
  layout->setContentsMargins(10, 8, 10, 10);
  layout->addLayout(topBar());
  auto * splitter = new QSplitter(Qt::Horizontal);
  splitter->addWidget(buttonsSide());
  splitter->addWidget(telemetrySide());
  splitter->setSizes({780, 720});
  layout->addWidget(splitter, 1);
  setCentralWidget(central);
  // the empty background keeps the Qt focus, so no text box is focused (and selected) by itself
  central->setFocusPolicy(Qt::ClickFocus);
  central->setFocus();
  // buttons never take the keyboard focus: when a clicked button gets disabled (Open, Stop),
  // Qt would move the focus to the next text box and select its text
  for (auto * button : findChildren<QPushButton *>()) {
    button->setFocusPolicy(Qt::NoFocus);
  }
  resize(1500, 950);

  connect(&timer_, &QTimer::timeout, this, [this]() { refresh(); });
  timer_.start(REFRESH_MS);
  connect(&plot_timer_, &QTimer::timeout, this, [this]() { refreshPlots(); });
  plot_timer_.start(PLOT_MS);
  connect(&link_timer_, &QTimer::timeout, this, [this]() {
    if (link_host_.isEmpty()) {
      return;
    }
    if (!ssh.connected()) {
      link_host_.clear();
      link_ms_.reset();
      link_timer_.stop();
      return;
    }
    if (link_ping_ != nullptr) {
      return;  // previous ping still waiting (1 s timeout)
    }
    link_ping_ = new QProcess(this);
    QString host = link_host_;
    connect(link_ping_, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this, host](int, QProcess::ExitStatus) {
              QString out = QString::fromUtf8(link_ping_->readAllStandardOutput());
              auto match = QRegularExpression("time=([0-9.]+) ms").match(out);
              if (link_host_ == host) {
                if (match.hasMatch()) {
                  link_ms_ = match.captured(1).toDouble();
                } else {
                  link_ms_.reset();
                }
              }
              link_ping_->deleteLater();
              link_ping_ = nullptr;
            });
    link_ping_->start("ping", {"-n", "-c", "1", "-W", "1", host});
  });
}

// ---- widgets
QLayout * Panel::topBar()
{
  // first line: title (left), Wi-Fi hotspot of the PC (right); second line: SSH connection
  auto * bar = new QVBoxLayout();
  auto * head = new QHBoxLayout();
  auto * row = new QHBoxLayout();
  bar->addLayout(head);
  bar->addLayout(row);
  auto * title = new QLabel("TITA control panel");
  title->setObjectName("title");
  user_edit = new QLineEdit(config_.robot_user);
  host_edit = new QLineEdit(config_.robot_host);
  password_edit = new QLineEdit();  // typed every time, never read from panel.yaml
  password_edit->setEchoMode(QLineEdit::Password);
  password_edit->setPlaceholderText("password");
  user_edit->setFixedWidth(90);
  host_edit->setFixedWidth(130);
  password_edit->setFixedWidth(130);
  auto * connect_button = new QPushButton("Connect");
  connect_button->setObjectName("start");
  connect(connect_button, &QPushButton::clicked, this, [this]() { connectClicked(); });
  auto * disconnect_button = new QPushButton("Disconnect");
  connect(disconnect_button, &QPushButton::clicked, this, [this]() { disconnectClicked(); });
  connection_chip = new QLabel();
  connection_label = new QLabel();
  connection_label->setObjectName("command");
  // long status texts are cut at the window width (the window must fit small screens too)
  connection_label->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
  head->addWidget(title);
  head->addStretch(1);
  head->addWidget(new Hotspot([this](const QString & what, const QString & text) { showError(what, text); }));
  row->addWidget(user_edit);
  row->addWidget(new QLabel("@"));
  row->addWidget(host_edit);
  row->addWidget(password_edit);
  row->addWidget(connect_button);
  row->addWidget(disconnect_button);
  // Login presets ("logins" in panel.yaml): a click fills the fields above, then Connect
  for (const auto & login : config_.logins) {
    auto * button = new QPushButton(login.name);
    button->setToolTip(login.user + "@" + login.host);
    connect(button, &QPushButton::clicked, this, [this, login]() { loginClicked(login); });
    row->addWidget(button);
  }
  row->addSpacing(10);
  row->addWidget(connection_chip);
  row->addWidget(connection_label, 1);

  setConnectionText(nullptr);
  return bar;
}

QWidget * Panel::buttonsSide()
{
  auto * content = new QWidget();
  buttons_content_ = content;
  auto * column = new QVBoxLayout(content);
  column->setContentsMargins(0, 0, 6, 0);
  std::map<QString, QGroupBox *> groups;
  for (const auto & button : config_.buttons) {
    if (!groups.count(button.group)) {
      auto * box = new QGroupBox(button.group);
      auto * box_layout = new QVBoxLayout(box);
      box_layout->setSpacing(2);
      groups[button.group] = box;
      column->addWidget(box);
    }
    auto * row = new ButtonRow(button);
    connect(row->start, &QPushButton::clicked, this, [this, row]() { startClicked(row); });
    connect(row->stop, &QPushButton::clicked, this, [row]() { row->task->stop(); });
    if (row->paste != nullptr) {
      connect(row->paste, &QPushButton::clicked, this, [this, row]() { pasteClicked(row); });
    }
    groups[button.group]->layout()->addWidget(row);
    rows.push_back(row);
  }
  column->addStretch(1);
  auto * scroll = new QScrollArea();
  buttons_scroll_ = scroll;
  scroll->setWidgetResizable(true);
  // narrow window (small screen): horizontal scroll bar instead of cutting the Start / Stop buttons
  scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
  scroll->setWidget(content);
  auto * stop_all = new QPushButton("■  Stop all");
  stop_all->setObjectName("danger");
  connect(stop_all, &QPushButton::clicked, this, [this]() { stopAllClicked(); });
  auto * side = new QWidget();
  auto * layout = new QVBoxLayout(side);
  layout->setContentsMargins(0, 0, 0, 0);
  layout->addWidget(scroll, 1);
  layout->addWidget(stop_all);
  return side;
}

QWidget * Panel::telemetrySide()
{
  auto * box = new QGroupBox("Telemetry");
  auto * layout = new QVBoxLayout(box);
  auto * header = new QHBoxLayout();
  telemetry_start = new QPushButton("▶ Start");
  telemetry_start->setObjectName("start");
  connect(telemetry_start, &QPushButton::clicked, this, [this]() { telemetryStartClicked(); });
  telemetry_stop = new QPushButton("■ Stop");
  telemetry_stop->setObjectName("stop");
  connect(telemetry_stop, &QPushButton::clicked, this, [this]() { telemetry.stop(); });
  telemetry_chip = new QLabel();
  telemetry_age = new QLabel();
  telemetry_age->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
  telemetry_age->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
  header->addWidget(telemetry_start);
  header->addWidget(telemetry_stop);
  header->addWidget(telemetry_chip);
  header->addStretch(1);
  header->addWidget(telemetry_age);
  layout->addLayout(header);

  auto * grid = new QGridLayout();
  const std::vector<std::pair<QString, QString>> names = {
    {"fsm", "FSM state"}, {"key", "Requested"}, {"armed", "Radio"}, {"mpx", "MPC"}, {"wbc", "WBC"},
    {"llc", "Low-level loop"}, {"battery", "Batteries L · R"}, {"link", "SSH link (ping)"}};
  for (size_t i = 0; i < names.size(); ++i) {
    auto * tile = new QFrame();
    tile->setStyleSheet(QString("QFrame { background: %1; border-radius: 6px; }QLabel { background: %1; }").arg(BG));
    auto * tile_layout = new QVBoxLayout(tile);
    tile_layout->setContentsMargins(8, 4, 8, 4);
    auto * caption = new QLabel(names[i].second);
    caption->setObjectName("tile_title");
    auto * value = new QLabel("-");
    value->setObjectName("tile_value");
    tile_layout->addWidget(caption);
    tile_layout->addWidget(value);
    grid->addWidget(tile, static_cast<int>(i / 3), static_cast<int>(i % 3));
    tiles[names[i].first] = value;
    tile_frames_.push_back(tile);
  }
  tile_grid_ = grid;
  layout->addLayout(grid);
  plots_ = new Plots(config_.window_s);
  layout->addWidget(plots_, 1);
  return box;
}

// ---- where a command runs
bool Panel::runsOnRobot(const ButtonSpec & button) const
{
  if (button.where == "ssh") {
    return true;
  }
  if (button.where == "local") {
    return false;
  }
  return ssh.connected();
}

std::optional<QString> Panel::inputValue(const InputSpec & spec, const QString & typed)
{
  // path: relative and ~/ paths -> $HOME/... of the machine that runs the command; /... as is.
  // remote_path (scp user@host:<path>): relative and ~/ paths -> relative = robot home; /... as is.
  QString value = typed;
  if (spec.type == "flags") {
    return INPUT_FLAGS_OK.match(value).hasMatch() ? std::optional<QString>(value) : std::nullopt;
  }
  if (spec.type == "names") {
    value = value.simplified();
    return INPUT_NAMES_OK.match(value).hasMatch() ? std::optional<QString>(value) : std::nullopt;
  }
  if (spec.type == "path" || spec.type == "remote_path") {
    if (!INPUT_PATH_OK.match(value).hasMatch()) {
      return std::nullopt;
    }
    while (value.endsWith('/')) {
      value.chop(1);  // "ddt_ros2_ws/" = "ddt_ros2_ws" (commands add their own /)
    }
    if (value.startsWith('/')) {
      return value;
    }
    QString relative = value.startsWith("~/") ? value.mid(2) : value;
    return spec.type == "remote_path" ? relative : "$HOME/" + relative;
  }
  return INPUT_OK.match(value).hasMatch() ? std::optional<QString>(value) : std::nullopt;
}

QString Panel::commandText(const ButtonSpec & button, const std::map<QString, QString> & values) const
{
  // {key} of the text boxes, then {host} / {user}: those of the active SSH connection for
  // requires_connection buttons, otherwise those of the fields at the top
  QString text = button.command;
  for (const auto & [key, value] : values) {
    text.replace("{" + key + "}", value);
  }
  QString host = host_edit->text().trimmed(), user = user_edit->text().trimmed();
  if (button.requires_connection && ssh.connected()) {
    host = ssh.host;
    user = ssh.user;
  }
  return text.replace("{host}", host).replace("{user}", user);
}

void Panel::setConnectionText(const QString * text)
{
  bool connected = ssh.connected();
  connection_chip->setText(connected ? "● robot" : "○ local");
  connection_chip->setStyleSheet(chipStyle(connected ? "#1f5f99" : "#4a4d52"));
  connection_label->setText(text != nullptr ? *text
                            : connected ? QString("connected to %1@%2: commands without 'where' run on the robot")
                                            .arg(ssh.user, ssh.host)
                                        : QString("not connected: commands without 'where' run on this PC"));
}

// ---- actions
void Panel::connectClicked()
{
  QString host = host_edit->text().trimmed(), user = user_edit->text().trimmed();
  QString text = QString("connecting to %1@%2...").arg(user, host);
  setConnectionText(&text);
  QApplication::processEvents();
  QString error;
  if (!ssh.connect(host, user, password_edit->text(), &error)) {
    text = "connection failed: " + error;
    setConnectionText(&text);
    return;
  }
  setConnectionText(nullptr);
  startLinkPing(host);
}

void Panel::startLinkPing(const QString & host)
{
  // SSH link tile: one ping per second to the connected host while the connection is up
  link_host_ = host;
  link_ms_.reset();
  link_timer_.start(static_cast<int>(LINK_PERIOD_S * 1000));
}

std::pair<QString, QString> Panel::linkText() const
{
  if (link_host_.isEmpty() || !ssh.connected()) {
    return {"-", TEXT};
  }
  if (!link_ms_) {
    return {"no reply", RED};
  }
  return {fixed(*link_ms_, 0) + " ms", *link_ms_ > 50 ? YELLOW : GREEN};
}

void Panel::loginClicked(const Login & login)
{
  // Fill user and host from a login preset (the password is typed in the field)
  user_edit->setText(login.user);
  host_edit->setText(login.host);
  QString text = QString("login '%1': %2@%3, press Connect").arg(login.name, login.user, login.host);
  setConnectionText(&text);
}

QStringList Panel::runningOverSsh() const
{
  // what runs over SSH now: robot commands, robot telemetry, embedded robot terminals
  QStringList names;
  for (auto * r : rows) {
    if (r->task->running() &&
        (r->task->onRobot() || ((r->embedded || r->button.kind == "terminal") && runsOnRobot(r->button)) ||
         r->button.requires_connection)) {
      names << r->button.name;
    }
  }
  if (telemetry.running() && telemetry.onRobot()) {
    names << "Telemetry";
  }
  return names;
}

void Panel::disconnectClicked()
{
  // Not allowed while something runs over SSH: stop it first (Stop buttons)
  QStringList running = runningOverSsh();
  if (!running.isEmpty()) {
    showError("Disconnect", "stop first what runs over SSH: " + running.join(", "));
    return;
  }
  ssh.close();
  link_host_.clear();
  link_ms_.reset();
  link_timer_.stop();
  setConnectionText(nullptr);
}

void Panel::startClicked(ButtonRow * row)
{
  const ButtonSpec & button = row->button;
  Task & task = *row->task;
  if (task.running()) {
    return;
  }
  std::map<QString, QString> values;  // text box values, converted for the shell
  for (const auto & [spec, box] : row->inputs) {
    QString typed = box->text().trimmed();
    auto value = inputValue(spec, typed);
    if (!value) {
      QString allowed = spec.type == "path" || spec.type == "remote_path" ? "letters, digits, _ - . /"
                        : spec.type == "flags"                           ? "short options like -r -C"
                        : spec.type == "names" ? "names (letters, digits, _ - .) separated by spaces"
                                               : "letters, digits, _ - .";
      showError(button.name, QString("invalid value '%1': only %2").arg(typed, allowed));
      return;
    }
    values[spec.key] = *value;
  }
  std::optional<QProcessEnvironment> env;
  if (button.requires_connection && !ssh.connected()) {
    showError(button.name, "only while connected over SSH (press Connect)");
    return;
  }
  if (button.password) {  // sshpass -e reads SSHPASS, never on the command line
    QString password = button.requires_connection ? ssh.password : password_edit->text();
    if (password.isEmpty()) {
      showError(button.name, "the robot password is needed (field at the top)");
      return;
    }
    env = QProcessEnvironment::systemEnvironment();
    env->insert("SSHPASS", password);
  }
  bool on_robot = runsOnRobot(button);
  if (on_robot && !ssh.connected()) {
    showError(button.name, "not connected to the robot");
    return;
  }
  if (button.confirm &&
      !confirm(QString("Start '%1' on the %2?").arg(button.name, on_robot ? "robot" : "PC"))) {
    return;
  }
  QString command = commandText(button, values);
  if (button.kind == "terminal") {
    openTerminal(row, command, on_robot);
  } else if (button.kind == "embedded") {
    openEmbedded(row, command, on_robot);
  } else if (on_robot) {
    QByteArray stdin_text = (ssh.password + "\n").toUtf8();
    // once: no pty (sudo -S does not echo the password); process: pty for Ctrl+C
    task.startRobot(ssh, withSetup(button, command, true), button.kind == "process",
                    button.sudo ? &stdin_text : nullptr);
  } else {
    task.startLocal(withSetup(button, command, false), env ? &*env : nullptr);
  }
}

QString Panel::withSetup(const ButtonSpec & button, const QString & command, bool on_robot) const
{
  // command preceded by robot.setup / local.setup, unless the button has setup: false
  if (button.setup_false) {
    return command;
  }
  return (on_robot ? config_.robot_setup : config_.local_setup) + " && " + command;
}

std::pair<QStringList, QProcessEnvironment> Panel::terminalArgv(const ButtonSpec & button,
                                                                const QString & command, bool on_robot) const
{
  // argv and environment of the terminal window for a kind: terminal button
  QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
  QString inner;
  if (on_robot) {  // own ssh session: it asks for the password in the terminal
    QString remote;
    if (!command.isEmpty()) {
      remote = " " + shellQuote("bash -ic " + shellQuote(withSetup(button, command, true)));
    }
    inner = QString("ssh -t %1@%2%3").arg(ssh.user, ssh.host, remote);
  } else {
    inner = withSetup(button, command, false);
  }
  inner += "; echo; read -p 'Press Enter to close' _";
  QStringList command_argv{"bash", "-c", inner};
  if (!terminal_.isEmpty() && (terminal_.last() == "-e" || terminal_.last() == "--command")) {
    // terminator -e: one command string, parsed again by a shell -> pass it quoted
    return {terminal_ + QStringList{shellJoin(command_argv)}, env};
  }
  return {terminal_ + command_argv, env};  // e.g. gnome-terminal --: separate arguments
}

std::pair<QStringList, QProcessEnvironment> Panel::embeddedArgv(const ButtonSpec & button,
                                                                const QString & command, bool on_robot,
                                                                qulonglong window_id, int cols, int rows_,
                                                                const QString & socket,
                                                                const QString & session) const
{
  // xterm drawn inside the panel (xterm -into the window of the row); inside, a private tmux
  // session (socket) running the shell: ssh to the robot, or a local shell. paste: plain shell,
  // the command is typed later by the Paste button (tmux send-keys)
  QString script = button.paste ? "" : command;
  QString body = script.isEmpty() ? "exec bash -i" : script + "; exec bash -i";
  QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
  QString shell;
  if (on_robot) {  // own ssh session: it asks for the password in the terminal
    shell = QString("ssh -t %1@%2").arg(ssh.user, ssh.host);
    if (!script.isEmpty() || !button.setup_false) {
      shell += " " + shellQuote("bash -ic " + shellQuote(withSetup(button, body, true)));
    }
  } else {
    shell = "bash -ic " + shellQuote(withSetup(button, body, false));
  }
  QStringList tmux_argv{"tmux", "-L", socket, "-f", "/dev/null", "new-session", "-s", session, shell,
                        ";", "set", "-g", "status", "off", ";", "set", "-g", "mouse", "on"};
  return {embedded_terminal_ + QStringList{"-into", QString::number(window_id), "-geometry",
                                            QString("%1x%2").arg(cols).arg(rows_), "-e"} + tmux_argv,
          env};
}

void Panel::pasteClicked(ButtonRow * row)
{
  // type the button command in the embedded terminal prompt (not run: Enter is up to you)
  Task & task = *row->task;
  if (!task.running() || task.tmux_socket.isEmpty()) {
    return;
  }
  RunResult result = tmux(task.tmux_socket, {"send-keys", "-t", task.tmux_session, "-l",
                                             commandText(row->button, {})});
  if (result.code != 0) {
    showError(row->button.name, "paste failed: " + result.err.trimmed());
  }
}

void Panel::openEmbedded(ButtonRow * row, const QString & command, bool on_robot)
{
  Task & task = *row->task;
  task.embed->setVisible(true);
  QApplication::processEvents();  // the row has its final width before measuring
  QFontMetrics metrics(QFont(EMBED_FONT_FAMILY, EMBED_FONT_PT));
  int cols = std::max(40, task.embed->width() / std::max(1, metrics.horizontalAdvance('M')));
  int rows_ = std::max(5, task.embed->height() / std::max(1, metrics.height()));
  task.tmux_socket = QString("tita_panel_%1_%2").arg(::getpid()).arg(reinterpret_cast<quintptr>(&task));
  task.tmux_session = "panel";
  auto [argv, env] = embeddedArgv(row->button, command, on_robot, task.embed->winId(), cols, rows_,
                                  task.tmux_socket, task.tmux_session);
  task.startArgv(argv, &env);
}

void Panel::openTerminal(ButtonRow * row, const QString & command, bool on_robot)
{
  // a task of the panel (Stop / Stop all close the window; what it runs gets the hangup)
  auto [argv, env] = terminalArgv(row->button, command, on_robot);
  row->task->startArgv(argv, &env);
}

void Panel::telemetryStartClicked()
{
  if (telemetry.running()) {
    return;
  }
  telemetry_data_ = QJsonObject();
  telemetry_time_ = 0;
  history_.clear();
  QString rate = QString::number(config_.rate_hz, 'g', 6);
  // telemetry node, built by colcon in ~/ddt_ros2_ws of the machine that runs it
  QString node = QString("if [ -x %1 ]; then exec %1 %2; else echo "
                         "'telemetry not built here: colcon build --packages-select tita_panel_telemetry'; "
                         "exit 1; fi").arg(TELEMETRY_CPP, rate);
  if (ssh.connected()) {
    // with a remote terminal, as the robot processes: Stop (Ctrl+C) reaches the node at once
    telemetry.startRobot(ssh, config_.robot_setup + " && " + node, true);
  } else {
    telemetry.startLocal(config_.local_setup + " && " + node);
  }
}

void Panel::onTelemetryLine(const QString & line)
{
  // NaN / Infinity (written by the telemetry node) are not JSON for Qt: null
  static const QRegularExpression not_json("\\bNaN\\b|-?\\bInfinity\\b");
  QString text = line;
  text.replace(not_json, "null");
  QJsonParseError error;
  QJsonDocument doc = QJsonDocument::fromJson(text.toUtf8(), &error);
  if (error.error != QJsonParseError::NoError || !doc.isObject()) {
    return;  // not a telemetry line (warnings of the shell or of ROS)
  }
  double t = now();
  telemetry_data_ = doc.object();
  telemetry_time_ = t;
  history_.emplace_back(t, telemetry_data_);
  while (!history_.empty() && t - history_.front().first > config_.window_s) {
    history_.pop_front();
  }
}

void Panel::stopAllClicked()
{
  if (!runningTasks().empty() && confirm("Stop all the processes started by the panel?")) {
    for (auto * task : runningTasks()) {
      task->stop();
    }
  }
}

std::vector<Task *> Panel::runningTasks()
{
  std::vector<Task *> tasks;
  for (auto * r : rows) {
    if (r->task->running()) {
      tasks.push_back(r->task.get());
    }
  }
  if (telemetry.running()) {
    tasks.push_back(&telemetry);
  }
  return tasks;
}

// ---- refresh (GUI thread)
void Panel::refresh()
{
  if (close_requested) {  // Ctrl+C / SIGTERM / SIGHUP: normal close (refused like the window button)
    close_requested = 0;
    close();
  }
  bool connected = ssh.connected();
  if (ssh.isOpen() && !connected) {
    ssh.close();
    QString text = "connection lost";
    setConnectionText(&text);
  }
  for (auto * row : rows) {
    row->refresh(runsOnRobot(row->button),
                 connected || (row->button.where != "ssh" && !row->button.requires_connection));
  }
  refreshTelemetry();
}

void Panel::refreshTelemetry()
{
  bool running = telemetry.running();
  telemetry_start->setEnabled(!running);
  telemetry_stop->setEnabled(running);
  bool on_robot = running ? telemetry.onRobot() : ssh.connected();
  telemetry_chip->setText(on_robot ? "robot" : "PC");
  telemetry_chip->setStyleSheet(chipStyle(on_robot ? "#1f5f99" : "#4a4d52"));
  const QJsonObject & d = telemetry_data_;
  double age = telemetry_time_ > 0 ? now() - telemetry_time_ : -1;
  bool stale = age < 0 || age > TELEMETRY_STALE_S;
  telemetry_age->setText(age < 0 ? "no data" : QString("data %1 s old").arg(fixed(age, 1)));
  telemetry_age->setStyleSheet(QString("color: %1;").arg(stale ? RED : GREEN));
  Snapshot s = telemetry.snapshot();
  if (s.state == "done" && s.exit_code != 0 && !s.lines.isEmpty()) {  // e.g. C++ telemetry not built
    telemetry_age->setText(s.lines.last().left(80));
    telemetry_age->setToolTip(s.lines.join('\n'));
  }

  auto num = [&](const char * key) {
    QJsonValue v = d.value(key);
    return v.isDouble() ? fixed(v.toDouble(), 0) : QString("-");
  };
  auto raw = [&](const char * key) {  // like str() of the value, "-" if missing
    QJsonValue v = d.value(key);
    if (v.isUndefined()) {
      return QString("-");
    }
    if (v.isDouble()) {
      return QString::number(v.toDouble(), 'g', 15);
    }
    if (v.isBool()) {
      return QString(v.toBool() ? "True" : "False");
    }
    return v.isString() ? v.toString() : QString("None");
  };
  auto truthy = [&](const char * key) {
    QJsonValue v = d.value(key);
    return (v.isDouble() && v.toDouble() != 0) || (v.isBool() && v.toBool()) || (v.isString() && !v.toString().isEmpty());
  };
  std::map<QString, std::pair<QString, QString>> values;
  values["fsm"] = {d.contains("fsm_state") ? raw("fsm_state") : "-", TEXT};
  values["key"] = {d.contains("cmd_key") ? raw("cmd_key") : "-", TEXT};
  QJsonValue armed = d.value("armed");
  values["armed"] = armed.isUndefined() || armed.isNull() ? std::make_pair(QString("-"), TEXT)
                    : armed.toBool()                      ? std::make_pair(QString("ARMED"), GREEN)
                                                          : std::make_pair(QString("NOT ARMED"), RED);
  values["mpx"] = {QString("%1 Hz · inv %2").arg(num("mpx_hz"), raw("mpx_invalid")),
                   truthy("mpx_invalid") ? RED : TEXT};
  values["wbc"] = {QString("%1 Hz · inv %2").arg(num("wbc_hz"), raw("wbc_invalid")),
                   truthy("wbc_invalid") ? RED : TEXT};
  values["llc"] = {num("llc_hz") + " Hz", TEXT};
  values["battery"] = {batteryShort(d.value("battery_left").toObject()) + " · " +
                         batteryShort(d.value("battery_right").toObject()),
                       TEXT};
  values["link"] = linkText();
  for (const auto & [key, value] : values) {
    tiles[key]->setText(value.first);
    tiles[key]->setStyleSheet(QString("color: %1;").arg(value.second));
  }
  tiles["battery"]->setToolTip("left: " + batteryText(d.value("battery_left").toObject()) +
                               "\nright: " + batteryText(d.value("battery_right").toObject()));
  tiles["llc"]->setToolTip("rate of joint_states = ros2_control loop of rl_controller");
}

void Panel::refreshPlots()
{
  if (!history_.empty() || telemetry.running()) {
    plots_->updatePlots(history_);
  }
}

// ---- dialogs
bool Panel::confirm(const QString & text)
{
  if (confirm_hook) {
    return confirm_hook(text);
  }
  return QMessageBox::question(this, "Confirm", text) == QMessageBox::Yes;
}

void Panel::showError(const QString & what, const QString & text)
{
  if (error_hook) {
    error_hook(what, text);
    return;
  }
  QMessageBox::warning(this, "Error", what + ": " + text);
}

// ---- small screen
void Panel::setCompact(bool compact)
{
  if (compact == compact_) {
    return;
  }
  compact_ = compact;
  for (auto * row : rows) {
    row->setCompact(compact);
  }
  // left column: narrower horizontally only (vertical spacing as on a large screen)
  buttons_content_->setStyleSheet(compact ? "QPushButton { padding-left: 8px; padding-right: 8px; }"
                                            "QLineEdit { padding-left: 4px; padding-right: 4px; }"
                                            "QGroupBox { padding-left: 2px; padding-right: 2px; }"
                                          : "");
  // tiles: 4 per row instead of 3, smaller text
  int columns = compact ? 4 : 3;
  for (size_t i = 0; i < tile_frames_.size(); ++i) {
    QFrame * tile = tile_frames_[i];
    tile_grid_->removeWidget(tile);
    tile_grid_->addWidget(tile, static_cast<int>(i) / columns, static_cast<int>(i) % columns);
    tile->layout()->setContentsMargins(compact ? QMargins(6, 1, 6, 1) : QMargins(8, 4, 8, 4));
    tile->layout()->setSpacing(compact ? 0 : 6);
    tile->setStyleSheet(QString("QFrame { background: %1; border-radius: 6px; }QLabel { background: %1; }%2")
                          .arg(BG, compact ? "QLabel#tile_title { font-size: 8pt; } QLabel#tile_value { font-size: 10pt; }"
                                           : ""));
  }
  for (int c = 0; c < 4; ++c) {
    tile_grid_->setColumnStretch(c, c < columns ? 1 : 0);
  }
  tile_grid_->setVerticalSpacing(compact ? 3 : 6);
}

void Panel::followScreen()
{
  QScreen * screen = windowHandle() != nullptr ? windowHandle()->screen() : nullptr;
  if (screen != nullptr) {
    setCompact(screen->availableGeometry().height() < COMPACT_SCREEN_HEIGHT);
  }
}

void Panel::showEvent(QShowEvent * event)
{
  QMainWindow::showEvent(event);
  static bool connected = false;  // one window per process
  if (!connected && windowHandle() != nullptr) {
    connected = true;
    connect(windowHandle(), &QWindow::screenChanged, this, [this](QScreen *) { followScreen(); });
  }
  followScreen();
}

void Panel::closeEvent(QCloseEvent * event)
{
  // The window cannot be closed while connected over SSH (any way: window button, Ctrl+C or
  // SIGTERM / SIGHUP of the launching terminal): Disconnect first.
  if (ssh.connected()) {
    event->ignore();
    showError("Close", "connected over SSH: press Disconnect before closing the panel");
    return;
  }
  // Nor while something started by the panel runs (local too, e.g. Gazebo): stop it first with
  // its Stop button (or Stop all); the panel never stops it by itself on close.
  QStringList running;
  for (auto * r : rows) {
    if (r->task->running()) {
      running << r->button.name;
    }
  }
  if (telemetry.running()) {
    running << "Telemetry";
  }
  if (!running.isEmpty()) {
    event->ignore();
    showError("Close", "still running, stop it first with its Stop button: " + running.join(", "));
    return;
  }
  ssh.close();
  event->accept();
}
}  // namespace panel
