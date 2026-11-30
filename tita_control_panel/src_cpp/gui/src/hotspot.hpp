// Wi-Fi hotspot of the PC (top right of the window): network name, password, Hotspot button and
// number of connected devices (to see when the TITA joins). Runs "nmcli dev wifi hotspot".
#pragma once

#include <functional>

#include <QLabel>
#include <QLineEdit>
#include <QProcess>
#include <QPushButton>
#include <QTimer>
#include <QWidget>

namespace panel
{
inline const QString HOTSPOT_SSID = "FRITZ!Box7590JT";
inline const QString HOTSPOT_PASSWORD = "62566682729859366111";
constexpr int HOTSPOT_POLL_MS = 2000;  // state and connected devices

class Hotspot : public QWidget
{
public:
  explicit Hotspot(std::function<void(const QString &, const QString &)> error);
  ~Hotspot() override;

  QLineEdit *ssid_edit, *password_edit;
  QPushButton * button;
  QLabel * chip;

private:
  void clicked();
  void run(const QStringList & args);
  void poll();
  void updateWidgets();

  std::function<void(const QString &, const QString &)> error_;
  QTimer timer_;
  QProcess * action_proc_ = nullptr;  // nmcli (or the sudo terminal) running
  QString device_;                    // hotspot interface, empty = hotspot off
  QStringList clients_;               // MAC of the connected devices
};
}  // namespace panel
