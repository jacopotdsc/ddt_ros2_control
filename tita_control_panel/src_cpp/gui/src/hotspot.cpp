#include "hotspot.hpp"

#include <QHBoxLayout>
#include <QRegularExpression>
#include <QStyle>

#include "common.hpp"

namespace panel
{
namespace
{
// Synchronous command, stdout (short nmcli / iw queries)
QString output(const QString & program, const QStringList & args)
{
  QProcess p;
  p.start(program, args);
  p.waitForFinished(2000);
  return QString::fromUtf8(p.readAllStandardOutput());
}
}  // namespace

Hotspot::Hotspot(std::function<void(const QString &, const QString &)> error)
: error_(std::move(error))
{
  auto * row = new QHBoxLayout(this);
  row->setContentsMargins(0, 0, 0, 0);
  ssid_edit = new QLineEdit(HOTSPOT_SSID);
  ssid_edit->setToolTip("Hotspot network name (SSID)");
  ssid_edit->setFixedWidth(140);
  password_edit = new QLineEdit(HOTSPOT_PASSWORD);
  password_edit->setToolTip("Hotspot password");
  password_edit->setEchoMode(QLineEdit::Password);
  password_edit->setFixedWidth(140);
  button = new QPushButton();
  connect(button, &QPushButton::clicked, this, [this]() { clicked(); });
  chip = new QLabel();
  row->addWidget(ssid_edit);
  row->addWidget(password_edit);
  row->addWidget(button);
  row->addWidget(chip);

  connect(&timer_, &QTimer::timeout, this, [this]() { poll(); });
  timer_.start(HOTSPOT_POLL_MS);
  poll();
}

Hotspot::~Hotspot()
{
  if (action_proc_ != nullptr) {
    action_proc_->disconnect();
    action_proc_->setParent(nullptr);  // nmcli / sudo terminal left to finish
  }
}

void Hotspot::clicked()
{
  if (action_proc_ != nullptr) {
    return;
  }
  if (!device_.isEmpty()) {
    // stop the connection active on the hotspot interface, whatever its profile name
    // (nmcli dev wifi hotspot reuses an existing access-point profile, e.g. Hotspot-PC)
    QString uuid;
    for (const auto & line : output("nmcli", {"-t", "-f", "UUID,DEVICE", "connection", "show", "--active"}).split('\n')) {
      if (line.section(':', 1, 1) == device_) {
        uuid = line.section(':', 0, 0);
      }
    }
    if (uuid.isEmpty()) {
      error_("Hotspot", "no active connection on " + device_);
      return;
    }
    run({"connection", "down", "uuid", uuid});
    return;
  }
  // WPA2: 8-63 printable ASCII characters (nmcli: "is not valid WPA PSK")
  QString password = password_edit->text();
  if (!QRegularExpression("^[\\x20-\\x7e]{8,63}$").match(password).hasMatch()) {
    error_("Hotspot", QString("password not valid for WPA2-PSK (standard IEEE 802.11i, used by the hotspot): "
                              "minimum 8 characters, maximum 63, printable ASCII only (letters, digits, "
                              "symbols, no accents). This one has %1 characters.")
                        .arg(password.size()));
    return;
  }
  // first Wi-Fi device
  QString iface;
  for (const auto & line : output("nmcli", {"-t", "-f", "DEVICE,TYPE", "device"}).split('\n')) {
    if (line.endsWith(":wifi")) {
      iface = line.section(':', 0, 0);
      break;
    }
  }
  if (iface.isEmpty()) {
    error_("Hotspot", "no Wi-Fi device");
    return;
  }
  // profile "Hotspot" (the one of GNOME Settings, created if missing); no band / channel: chosen by
  // NetworkManager. Without con-name nmcli would reuse any access-point profile (e.g. Hotspot-1).
  run({"dev", "wifi", "hotspot", "ifname", iface, "con-name", "Hotspot", "ssid", ssid_edit->text(), "password",
       password});
}

// nmcli without sudo; if NetworkManager refuses, the same command with sudo in a terminal
// that closes by itself (on error it waits for Enter)
void Hotspot::run(const QStringList & args)
{
  action_proc_ = new QProcess(this);
  action_proc_->setProcessChannelMode(QProcess::MergedChannels);
  connect(action_proc_, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
          [this, args](int code, QProcess::ExitStatus status) {
            QString out = QString::fromUtf8(action_proc_->readAll()).trimmed();
            action_proc_->deleteLater();
            action_proc_ = nullptr;
            if (status == QProcess::NormalExit && code == 0) {
              poll();
              return;
            }
            if (out.contains(QRegularExpression("not authorized|insufficient privileges|permission",
                                                QRegularExpression::CaseInsensitiveOption))) {
              QString command = "sudo " + shellJoin(QStringList{"nmcli"} + args) +
                                " || read -rp 'nmcli failed, Enter to close '";
              action_proc_ = new QProcess(this);
              connect(action_proc_, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
                      [this](int, QProcess::ExitStatus) {
                        action_proc_->deleteLater();
                        action_proc_ = nullptr;
                        poll();
                      });
              action_proc_->start("gnome-terminal",
                                  {"--title", "Hotspot (sudo)", "--wait", "--", "bash", "-c", command});
              updateWidgets();
              return;
            }
            error_("Hotspot", out.isEmpty() ? QString("nmcli exited with %1").arg(code) : out);
            updateWidgets();
          });
  action_proc_->start("nmcli", args);
  updateWidgets();
}

// hotspot active = a Wi-Fi interface in AP mode (iw dev), any profile name; connected devices =
// stations of that interface (iw station dump). No root needed.
void Hotspot::poll()
{
  device_.clear();
  clients_.clear();
  QString iface;
  for (const auto & raw : output("iw", {"dev"}).split('\n')) {
    QString line = raw.trimmed();
    if (line.startsWith("Interface ")) {
      iface = line.section(' ', 1, 1);
    } else if (line == "type AP" && !iface.isEmpty()) {
      device_ = iface;
      break;
    }
  }
  if (!device_.isEmpty()) {
    for (const auto & line : output("iw", {"dev", device_, "station", "dump"}).split('\n')) {
      if (line.startsWith("Station ")) {
        clients_ << line.section(' ', 1, 1);
      }
    }
  }
  updateWidgets();
}

void Hotspot::updateWidgets()
{
  bool busy = action_proc_ != nullptr;
  bool on = !device_.isEmpty();
  button->setEnabled(!busy);
  button->setText(busy ? "Hotspot…" : on ? "■ Hotspot" : "▶ Hotspot");
  button->setObjectName(on ? "stop" : "start");
  button->style()->unpolish(button);
  button->style()->polish(button);
  ssid_edit->setEnabled(!on && !busy);
  password_edit->setEnabled(!on && !busy);
  if (!on) {
    chip->setText("hotspot off");
    chip->setStyleSheet(chipStyle(MUTED));
    chip->setToolTip("");
    return;
  }
  chip->setText(QString("%1 connected").arg(clients_.size()));
  chip->setStyleSheet(chipStyle(clients_.isEmpty() ? ORANGE : GREEN));
  chip->setToolTip(device_ + "\n" + clients_.join('\n'));
}
}  // namespace panel
