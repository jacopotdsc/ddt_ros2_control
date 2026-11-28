#include "task.hpp"

#include <signal.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <QDateTime>
#include <QDir>
#include <QRegularExpression>

#include "common.hpp"

namespace panel
{
namespace
{
// own session / process group: Stop reaches the whole command, the launching terminal does not.
// ssh sessions (robot commands) also end with the panel (crash, kill -9): the remote command gets the
// hangup; local commands keep running.
class SessionProcess : public QProcess
{
public:
  bool die_with_panel = false;

protected:
  void setupChildProcess() override
  {
    ::setsid();
    if (die_with_panel) {
      ::prctl(PR_SET_PDEATHSIG, SIGTERM);
    }
  }
};
}  // namespace

Task::Task(QString n, std::function<void(const QString &)> line_handler)
: name(std::move(n)), line_handler_(std::move(line_handler))
{
  force_timer_.setSingleShot(true);
  force_timer_.setInterval(static_cast<int>(STOP_TIMEOUT_S * 1000));
  QObject::connect(&force_timer_, &QTimer::timeout, [this]() { forceStop(); });
}

Task::~Task()
{
  if (proc_ != nullptr) {
    proc_->disconnect();
    if (proc_->state() != QProcess::NotRunning) {
      proc_->kill();
      proc_->waitForFinished(1000);
    }
    delete proc_;
  }
}

void Task::begin(bool on_robot)
{
  QDir().mkpath(logDir());
  QString stamp = QDateTime::currentDateTime().toString("yyyy-MM-dd_HH-mm-ss");
  QString safe = name;
  safe.replace(QRegularExpression("[^A-Za-z0-9_.-]+"), "_");
  if (log_.isOpen()) {
    log_.close();
  }
  log_.setFileName(QDir(logDir()).filePath(safe + "_" + stamp + ".log"));
  log_.open(QIODevice::WriteOnly | QIODevice::Text);
  lines_.clear();
  buffer_.clear();
  state_ = "running";
  exit_code_ = 0;
  on_robot_ = on_robot;
}

void Task::start(const QString & program, const QStringList & args, const QProcessEnvironment * env)
{
  if (proc_ != nullptr) {
    proc_->disconnect();
    proc_->deleteLater();
  }
  auto * process = new SessionProcess();
  process->die_with_panel = on_robot_;
  proc_ = process;
  proc_->setProcessChannelMode(QProcess::MergedChannels);
  if (env != nullptr) {
    proc_->setProcessEnvironment(*env);
  }
  QObject::connect(proc_, &QProcess::readyRead, [this]() { readOutput(); });
  QObject::connect(proc_, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
                   [this](int code, QProcess::ExitStatus status) {
                     readOutput();
                     if (!buffer_.isEmpty()) {
                       addLine(QString::fromUtf8(buffer_));
                       buffer_.clear();
                     }
                     finish(status == QProcess::NormalExit ? code : -1);
                   });
  QObject::connect(proc_, &QProcess::errorOccurred, [this](QProcess::ProcessError error) {
    if (error == QProcess::FailedToStart) {
      addLine("[panel] could not start: " + proc_->errorString());
      finish(-1);
    }
  });
  proc_->start(program, args);
}

void Task::startLocal(const QString & shell_command, const QProcessEnvironment * env)
{
  begin(false);
  start("bash", {"-c", shell_command}, env);
  proc_->closeWriteChannel();  // stdin: nothing (like /dev/null)
}

void Task::startArgv(const QStringList & argv, const QProcessEnvironment * env)
{
  begin(false);
  start(argv.value(0), argv.mid(1), env);
  proc_->closeWriteChannel();
}

void Task::startRobot(const SshConnection & ssh, const QString & shell_command, bool pty,
                      const QByteArray * stdin_text)
{
  begin(true);
  // pty: wide terminal (250 columns), Ctrl+C on stdin = SIGINT remote
  QString command = "bash -ic " + shellQuote(shell_command);
  if (pty) {
    command = "stty cols 250 rows 50 2>/dev/null; " + command;
  }
  start("ssh", ssh.sessionArgs(pty) + QStringList{command}, nullptr);
  if (stdin_text != nullptr) {
    proc_->write(*stdin_text);
  }
  if (!pty) {
    proc_->closeWriteChannel();
  }
}

void Task::readOutput()
{
  if (proc_ == nullptr) {
    return;
  }
  buffer_ += proc_->readAll();
  int newline;
  while ((newline = buffer_.indexOf('\n')) >= 0) {
    addLine(QString::fromUtf8(buffer_.left(newline)));
    buffer_.remove(0, newline + 1);
  }
}

void Task::addLine(const QString & raw)
{
  QString line = raw;
  line.remove(ANSI).remove('\r');
  while (!line.isEmpty() && line.back().isSpace()) {
    line.chop(1);
  }
  if (line.isEmpty()) {
    return;
  }
  lines_.push_back(line);
  while (static_cast<int>(lines_.size()) > LOG_LINES) {
    lines_.pop_front();
  }
  if (log_.isOpen()) {
    log_.write((line + "\n").toUtf8());
    log_.flush();
  }
  if (line_handler_) {
    line_handler_(line);
  }
}

void Task::finish(int code)
{
  if (state_ != "running") {
    return;
  }
  state_ = "done";
  exit_code_ = code;
  force_timer_.stop();
  if (log_.isOpen()) {
    log_.write(QString("--- exit code %1\n").arg(code).toUtf8());
    log_.close();
  }
}

void Task::stop()
{
  killTmux();  // embedded terminal: its tmux server ends the shell and the ssh session
  if (!running() || proc_ == nullptr) {
    return;
  }
  if (on_robot_) {
    if (proc_->write("\x03") < 0) {
      proc_->kill();
    }
  } else {
    if (::killpg(static_cast<pid_t>(proc_->processId()), stop_signal) != 0) {
      return;
    }
  }
  force_timer_.start();
}

void Task::forceStop()
{
  if (!running() || proc_ == nullptr) {
    return;
  }
  addLine(QString("[panel] still running after %1 s: forced stop").arg(fixed(STOP_TIMEOUT_S, 0)));
  if (on_robot_) {
    proc_->kill();  // closes the session
  } else {
    ::killpg(static_cast<pid_t>(proc_->processId()), SIGKILL);
  }
}

void Task::killTmux()
{
  if (tmux_socket.isEmpty()) {
    return;
  }
  tmux(tmux_socket, {"kill-server"});
  // remove the socket file if no server uses it any more
  QString tmpdir = qEnvironmentVariable("TMUX_TMPDIR", "/tmp");
  QString path = QString("%1/tmux-%2/%3").arg(tmpdir).arg(::getuid()).arg(tmux_socket);
  if (QFile::exists(path) && tmux(tmux_socket, {"ls"}).code != 0) {
    QFile::remove(path);
  }
}

Snapshot Task::snapshot() const
{
  QStringList lines;
  for (const auto & l : lines_) {
    lines << l;
  }
  return {state_, exit_code_, on_robot_, lines};
}
}  // namespace panel
