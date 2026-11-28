// TITA control panel: one window instead of several SSH terminals (buttons and commands from panel.yaml).
//
// Start:  ~/ddt_ros2_ws/install/tita_panel_gui/lib/tita_panel_gui/tita_panel [--config <panel.yaml>]
#include <csignal>

#include <QApplication>
#include <QCommandLineParser>
#include <QDir>
#include <QFileInfo>
#include <QMessageBox>
#include <QStyleFactory>

#include "common.hpp"
#include "panel.hpp"

namespace panel
{
extern volatile std::sig_atomic_t close_requested;
}

int main(int argc, char ** argv)
{
  QApplication app(argc, argv);
  QCommandLineParser parser;
  parser.setApplicationDescription("TITA control panel: one window instead of several SSH terminals.");
  parser.addHelpOption();
  QCommandLineOption config_option("config", "buttons and credentials (default: panel.yaml of the panel folder)",
                                   "file", QDir(panel::PANEL_DIR).filePath("panel.yaml"));
  parser.addOption(config_option);
  parser.process(app);
  QString config = QFileInfo(parser.value(config_option)).absoluteFilePath();

  app.setStyle(QStyleFactory::create("Fusion"));
  app.setStyleSheet(panel::styleSheet());
  std::unique_ptr<panel::Panel> window;
  try {
    window = std::make_unique<panel::Panel>(config);
  } catch (const std::exception & e) {
    QMessageBox::critical(nullptr, "TITA control panel", QString("cannot read %1: %2").arg(config, e.what()));
    return 1;
  }
  // Ctrl+C, SIGTERM or SIGHUP (launching terminal closed): normal close, refused while connected
  // over SSH or while something started by the panel runs (checked by the refresh timer)
  for (int sig : {SIGINT, SIGTERM, SIGHUP}) {
    std::signal(sig, [](int) { panel::close_requested = 1; });
  }
  window->showMaximized();  // whole screen (title bar and window buttons kept)
  return app.exec();
}
