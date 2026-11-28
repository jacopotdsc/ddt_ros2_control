#include "ssh_connection.hpp"

#include <csignal>
#include <sys/prctl.h>
#include <unistd.h>

#include <QCoreApplication>
#include <QElapsedTimer>
#include <QFile>
#include <QThread>

namespace panel
{
namespace
{
int counter = 0;

class SessionProcess : public QProcess
{
protected:
  void setupChildProcess() override
  {
    ::setsid();                       // Ctrl+C of the launching terminal does not reach it
    ::prctl(PR_SET_PDEATHSIG, SIGTERM);  // panel gone (crash, kill -9): the connection drops
  }
};

QStringList commonOptions()
{
  return {"-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=5",
          "-o", "ServerAliveCountMax=3", "-o", "PubkeyAuthentication=no", "-o",
          "PreferredAuthentications=password,keyboard-interactive", "-o", "NumberOfPasswordPrompts=1"};
}
}  // namespace

SshConnection::~SshConnection() { close(); }

bool SshConnection::connect(const QString & h, const QString & u, const QString & pw, QString * error)
{
  close();
  control_path_ = QString("/tmp/tita_panel_ssh_%1_%2.sock").arg(::getpid()).arg(++counter);
  QFile::remove(control_path_);
  auto * master = new SessionProcess();
  QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
  env.insert("SSHPASS", pw);  // sshpass -e: never on a command line
  master->setProcessEnvironment(env);
  master->setProcessChannelMode(QProcess::SeparateChannels);
  master->start("sshpass", QStringList{"-e", "ssh", "-M", "-S", control_path_, "-N", "-o",
                                       "ControlPersist=no"} + commonOptions() + QStringList{u + "@" + h});
  QElapsedTimer timer;
  timer.start();
  while (timer.elapsed() < 8000) {
    QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents, 50);
    if (master->state() == QProcess::NotRunning) {
      break;
    }
    if (QFile::exists(control_path_)) {
      QProcess check;
      check.start("ssh", {"-S", control_path_, "-O", "check", u + "@" + h});
      if (check.waitForFinished(3000) && check.exitCode() == 0) {
        master_ = master;
        host = h;
        user = u;
        password = pw;
        return true;
      }
    }
    QThread::msleep(50);
  }
  QString message = QString::fromUtf8(master->readAllStandardError()).trimmed();
  int code = master->state() == QProcess::NotRunning ? master->exitCode() : -1;
  if (master->state() != QProcess::NotRunning) {
    master->kill();
    master->waitForFinished(2000);
    message = "timeout";
  }
  delete master;
  QFile::remove(control_path_);
  if (code == 5) {
    message = "authentication failed (wrong password?)";
  } else if (code == 6 || message.contains("Host key verification failed")) {
    message = QString("host %1 not in ~/.ssh/known_hosts: connect once with ssh from a terminal").arg(h);
  }
  *error = message.isEmpty() ? QString("ssh exited with code %1").arg(code) : message;
  return false;
}

bool SshConnection::connected() const
{
  return master_ != nullptr && master_->state() == QProcess::Running && QFile::exists(control_path_);
}

void SshConnection::close()
{
  if (master_ == nullptr) {
    return;
  }
  if (master_->state() == QProcess::Running) {
    QProcess exit_request;
    exit_request.start("ssh", {"-S", control_path_, "-O", "exit", user + "@" + host});
    exit_request.waitForFinished(3000);
    if (!master_->waitForFinished(2000)) {
      master_->kill();
      master_->waitForFinished(2000);
    }
  }
  delete master_;
  master_ = nullptr;
  QFile::remove(control_path_);
}

QStringList SshConnection::sessionArgs(bool pty) const
{
  return QStringList{"-S", control_path_, "-o", "ControlMaster=no", pty ? "-tt" : "-T"} + commonOptions() +
         QStringList{user + "@" + host};
}
}  // namespace panel
