// TITA control panel: constants, colours, style sheet and small helpers.
#pragma once

#include <QJsonObject>
#include <QProcess>
#include <QRegularExpression>
#include <QString>
#include <QStringList>

namespace panel
{
// Folder of panel.yaml, logs/, terminator.conf (set by CMake; the configuration file can be changed with --config)
extern QString PANEL_DIR;
QString logDir();
// telemetry node (package tita_panel_telemetry), relative to ~/ddt_ros2_ws (the setup cd's there)
inline const QString TELEMETRY_CPP =
  "install/tita_panel_telemetry/lib/tita_panel_telemetry/tita_panel_telemetry";

constexpr double LINK_PERIOD_S = 1.0;    // SSH link tile: one ping to the connected host every second
constexpr int LOG_LINES = 3;             // lines shown under each button
constexpr double STOP_TIMEOUT_S = 10.0;  // after Stop: forced kill / channel closed if still running
constexpr int REFRESH_MS = 200;          // buttons and values refresh period
constexpr int PLOT_MS = 200;             // plots refresh period
constexpr double TELEMETRY_STALE_S = 1.0;  // telemetry age shown in red above this
constexpr int COMPACT_SCREEN_HEIGHT = 900;  // px, available screen height below which the panel is compact
constexpr int EMBED_HEIGHT = 330;        // px, terminal embedded in the panel (kind: embedded)
inline const char * EMBED_FONT_FAMILY = "Ubuntu Mono";  // must match -fa / -fs of embedded_terminal
constexpr int EMBED_FONT_PT = 11;
inline const char * MONO_FAMILY = "DejaVu Sans Mono";   // commands and output lines
constexpr int MONO_PT = 9;

// Colours (dark theme)
inline const QString BG = "#1e1f22", CARD = "#2b2d31", BORDER = "#3a3d42", TEXT = "#dcdcdc",
                     MUTED = "#8b9096";
inline const QString GREEN = "#43a047", RED = "#e5534b", BLUE = "#4f9fe8", ORANGE = "#f0a03c",
                     YELLOW = "#d8c25a";

QString styleSheet();
QString chipStyle(const QString & colour);

// Text box values (they go into shell commands)
extern const QRegularExpression INPUT_OK;
extern const QRegularExpression INPUT_PATH_OK;   // final / allowed
extern const QRegularExpression INPUT_FLAGS_OK;  // type: flags, e.g. -r -C
extern const QRegularExpression INPUT_NAMES_OK;  // type: names (no options), may be empty
extern const QRegularExpression ANSI;

// Shell quoting (same rules as Python's shlex.quote / shlex.split)
QString shellQuote(const QString & text);
QString shellJoin(const QStringList & words);
QStringList shellSplit(const QString & text);

// Fixed-point text (printf: exact halves rounded to even)
QString fixed(double value, int decimals);

// Wall clock in seconds (like time.time())
double now();

// tmux command on the private server of one embedded terminal (never the user's tmux)
struct RunResult
{
  int code;
  QString out, err;
};
RunResult tmux(const QString & socket, const QStringList & args);

// Batteries, from the numeric fields of the telemetry
QString batteryShort(const QJsonObject & fields);
QString batteryText(const QJsonObject & fields);
}  // namespace panel
