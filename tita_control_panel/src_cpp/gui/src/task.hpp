// One command started by a button (or the telemetry): local process, or a session on the SSH connection.
#pragma once

#include <csignal>
#include <deque>
#include <functional>

#include <QFile>
#include <QProcess>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QWidget>

#include "ssh_connection.hpp"

namespace panel
{
struct Snapshot
{
  QString state;  // off | running | done
  int exit_code;
  bool on_robot;
  QStringList lines;
};

class Task
{
public:
  explicit Task(QString name, std::function<void(const QString &)> line_handler = {});
  ~Task();

  void startLocal(const QString & shell_command, const QProcessEnvironment * env = nullptr);
  void startArgv(const QStringList & argv, const QProcessEnvironment * env = nullptr);  // embedded terminal
  void startRobot(const SshConnection & ssh, const QString & shell_command, bool pty,
                  const QByteArray * stdin_text = nullptr);

  bool running() const { return state_ == "running"; }
  void stop();      // Ctrl+C (SIGINT); if still running after STOP_TIMEOUT_S: SIGKILL / session closed
  void killTmux();
  Snapshot snapshot() const;
  bool onRobot() const { return on_robot_; }

  QString name;
  int stop_signal = SIGINT;       // local Stop (embedded terminal: SIGTERM)
  QWidget * embed = nullptr;      // kind: embedded: the widget the terminal is drawn into
  QString tmux_socket, tmux_session;  // embedded: private tmux server inside the xterm

private:
  void begin(bool on_robot);
  void start(const QString & program, const QStringList & args, const QProcessEnvironment * env);
  void addLine(const QString & raw);
  void readOutput();
  void finish(int code);
  void forceStop();

  std::function<void(const QString &)> line_handler_;
  QProcess * proc_ = nullptr;
  QFile log_;
  QByteArray buffer_;
  std::deque<QString> lines_;
  QString state_ = "off";
  int exit_code_ = 0;
  bool on_robot_ = false;
  QTimer force_timer_;
};
}  // namespace panel
