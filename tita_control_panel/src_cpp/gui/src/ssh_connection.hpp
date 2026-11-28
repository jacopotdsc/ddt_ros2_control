// One SSH connection to the robot (OpenSSH control master); every command opens its own session
// on it (ssh -S <socket>).
#pragma once

#include <QProcess>
#include <QString>
#include <QStringList>

namespace panel
{
class SshConnection
{
public:
  ~SshConnection();
  // Password login only, known hosts only (~/.ssh/known_hosts): unknown host = refused.
  bool connect(const QString & host, const QString & user, const QString & password, QString * error);
  bool connected() const;
  bool isOpen() const { return master_ != nullptr; }  // opened and not closed (lost = open, not connected)
  void close();
  // ssh arguments of one session on this connection (pty: -tt, Ctrl+C reaches the remote command)
  QStringList sessionArgs(bool pty) const;

  QString host, user, password;

private:
  QProcess * master_ = nullptr;
  QString control_path_;
};
}  // namespace panel
