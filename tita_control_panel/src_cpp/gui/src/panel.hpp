// Main window: connection bar, buttons (left), telemetry tiles and plots (right).
#pragma once

#include <functional>
#include <map>
#include <optional>
#include <vector>

#include <QCloseEvent>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QMainWindow>
#include <QProcess>
#include <QPushButton>
#include <QTimer>

#include "button_row.hpp"
#include "config.hpp"
#include "plots.hpp"
#include "ssh_connection.hpp"
#include "task.hpp"

namespace panel
{
class Panel : public QMainWindow
{
public:
  explicit Panel(const QString & config_path);

  // also used by the tests
  static std::optional<QString> inputValue(const InputSpec & spec, const QString & value);
  QString commandText(const ButtonSpec & button, const std::map<QString, QString> & values) const;
  std::pair<QStringList, QProcessEnvironment> terminalArgv(const ButtonSpec & button, const QString & command,
                                                           bool on_robot) const;
  std::pair<QStringList, QProcessEnvironment> embeddedArgv(const ButtonSpec & button, const QString & command,
                                                           bool on_robot, qulonglong window_id, int cols,
                                                           int rows, const QString & socket,
                                                           const QString & session) const;
  std::vector<ButtonRow *> rows;
  std::map<QString, QLabel *> tiles;
  QLineEdit *user_edit, *host_edit, *password_edit;
  QPushButton *telemetry_start, *telemetry_stop;
  QLabel *telemetry_age, *telemetry_chip, *connection_chip, *connection_label;
  SshConnection ssh;
  Task telemetry;
  // tests: replace the dialogs (error text, confirmation answer)
  std::function<void(const QString &, const QString &)> error_hook;
  std::function<bool(const QString &)> confirm_hook;
  void refreshForTest() { refresh(); }

protected:
  void closeEvent(QCloseEvent * event) override;

private:
  QLayout * topBar();
  QWidget * buttonsSide();
  QWidget * telemetrySide();

  bool runsOnRobot(const ButtonSpec & button) const;
  QString withSetup(const ButtonSpec & button, const QString & command, bool on_robot) const;
  void setConnectionText(const QString * text);
  void connectClicked();
  void disconnectClicked();
  void loginClicked(const Login & login);
  void startClicked(ButtonRow * row);
  void pasteClicked(ButtonRow * row);
  void openEmbedded(ButtonRow * row, const QString & command, bool on_robot);
  void openTerminal(ButtonRow * row, const QString & command, bool on_robot);
  void telemetryStartClicked();
  void onTelemetryLine(const QString & line);
  void stopAllClicked();
  std::vector<Task *> runningTasks();
  QStringList runningOverSsh() const;
  void startLinkPing(const QString & host);
  std::pair<QString, QString> linkText() const;

  void refresh();
  void refreshTelemetry();
  void refreshPlots();

  bool confirm(const QString & text);
  void showError(const QString & what, const QString & text);

  PanelConfig config_;
  QStringList embedded_terminal_, terminal_;
  QJsonObject telemetry_data_;
  double telemetry_time_ = 0;
  History history_;
  Plots * plots_ = nullptr;
  QTimer timer_, plot_timer_, link_timer_;
  QProcess * link_ping_ = nullptr;
  std::optional<double> link_ms_;  // last ping time to the connected host (none = no reply)
  QString link_host_;              // host being pinged (empty = not connected)
};
}  // namespace panel
