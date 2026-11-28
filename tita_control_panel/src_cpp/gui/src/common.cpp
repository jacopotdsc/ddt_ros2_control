#include "common.hpp"

#include <chrono>
#include <cstdio>

#include <QDir>

namespace panel
{
QString PANEL_DIR = TITA_PANEL_DIR;  // compile definition (CMakeLists.txt)

QString logDir() { return QDir(PANEL_DIR).filePath("logs"); }

const QRegularExpression INPUT_OK("^[A-Za-z0-9_.-]+$");
const QRegularExpression INPUT_PATH_OK("^(~/|/)?[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*/?$");
const QRegularExpression INPUT_FLAGS_OK("^(-[A-Za-z0-9]+( +-[A-Za-z0-9]+)*)?$");
const QRegularExpression INPUT_NAMES_OK(
  "^([A-Za-z0-9_.][A-Za-z0-9_.-]*( +[A-Za-z0-9_.][A-Za-z0-9_.-]*)*)?$");
const QRegularExpression ANSI("\\x1b\\[[0-9;?]*[A-Za-z]");

QString styleSheet()
{
  return QString(R"(
QWidget { background: %1; color: %4; font-size: 10pt; }
QGroupBox { background: %2; border: 1px solid %3; border-radius: 8px;
            margin-top: 16px; padding: 10px 8px 8px 8px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; color: %5; }
QGroupBox QWidget { background: %2; }
QLineEdit { background: %1; border: 1px solid %3; border-radius: 4px; padding: 4px 6px; }
QPushButton { background: %3; border: none; border-radius: 4px; padding: 5px 12px; }
QPushButton:hover { background: #4a4e55; }
QPushButton:disabled { background: #303236; color: #62666b; }
QPushButton#start { background: #2e6b33; }
QPushButton#start:hover { background: #388e3c; }
QPushButton#stop { background: #8a3030; }
QPushButton#stop:hover { background: #a83a3a; }
QPushButton#start:disabled, QPushButton#stop:disabled { background: #303236; color: #62666b; }
QPushButton#danger { background: #8e2424; font-weight: bold; padding: 8px; }
QPushButton#danger:hover { background: #b02c2c; }
QLabel#console { background: #111214; color: #c8c8c8; border-radius: 4px; padding: 3px 6px;
                 font-family: "%6"; font-size: %7pt; }
QLabel#command { color: %5; }
QLabel#mono { color: %5; font-family: "%6"; font-size: %7pt; }
QLabel#title { font-size: 15pt; font-weight: bold; }
QLabel#tile_title { color: %5; font-size: 9pt; }
QLabel#tile_value { font-size: 13pt; font-weight: bold; }
QScrollArea { border: none; }
QSplitter::handle { background: %3; }
)")
    .arg(BG, CARD, BORDER, TEXT, MUTED, MONO_FAMILY)
    .arg(MONO_PT);
}

QString chipStyle(const QString & colour)
{
  return QString("background: %1; color: white; border-radius: 8px; padding: 1px 8px; font-size: 9pt;")
    .arg(colour);
}

QString shellQuote(const QString & text)
{
  static const QRegularExpression unsafe("[^A-Za-z0-9_@%+=:,./-]");  // shlex.quote: ASCII only
  if (text.isEmpty()) {
    return "''";
  }
  if (!unsafe.match(text).hasMatch()) {
    return text;
  }
  QString quoted = text;
  quoted.replace("'", "'\"'\"'");
  return "'" + quoted + "'";
}

QString shellJoin(const QStringList & words)
{
  QStringList quoted;
  for (const auto & w : words) {
    quoted << shellQuote(w);
  }
  return quoted.join(' ');
}

QStringList shellSplit(const QString & text)
{
  // POSIX rules: whitespace separates, '...' literal, "..." with \ escapes, \ outside quotes
  QStringList words;
  QString word;
  bool in_word = false;
  for (int i = 0; i < text.size(); ++i) {
    QChar c = text[i];
    if (c == '\'') {
      in_word = true;
      while (++i < text.size() && text[i] != '\'') {
        word += text[i];
      }
    } else if (c == '"') {
      in_word = true;
      while (++i < text.size() && text[i] != '"') {
        if (text[i] == '\\' && i + 1 < text.size() && QString("\\\"$`\n").contains(text[i + 1])) {
          ++i;
        }
        word += text[i];
      }
    } else if (c == '\\' && i + 1 < text.size()) {
      in_word = true;
      word += text[++i];
    } else if (c.isSpace()) {
      if (in_word) {
        words << word;
      }
      word.clear();
      in_word = false;
    } else {
      in_word = true;
      word += c;
    }
  }
  if (in_word) {
    words << word;
  }
  return words;
}

QString fixed(double value, int decimals)
{
  char text[64];
  std::snprintf(text, sizeof(text), "%.*f", decimals, value);
  return QString::fromLatin1(text);
}

double now()
{
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

RunResult tmux(const QString & socket, const QStringList & args)
{
  QProcess p;
  p.start("tmux", QStringList{"-L", socket} + args);
  if (!p.waitForFinished(5000)) {
    p.kill();
    p.waitForFinished();
    return {-1, "", "tmux did not answer"};
  }
  return {p.exitStatus() == QProcess::NormalExit ? p.exitCode() : -1,
          QString::fromUtf8(p.readAllStandardOutput()), QString::fromUtf8(p.readAllStandardError())};
}

namespace
{
QString percentText(double value) { return fixed(value <= 1 ? value * 100 : value, 0) + " %"; }
}  // namespace

QString batteryShort(const QJsonObject & fields)
{
  for (auto it = fields.begin(); it != fields.end(); ++it) {
    QString name = it.key().toLower();
    if ((name.contains("percent") || name.contains("soc")) && it.value().toDouble() > 0) {
      return percentText(it.value().toDouble());
    }
  }
  for (auto it = fields.begin(); it != fields.end(); ++it) {
    if (it.key().toLower().contains("volt")) {
      return fixed(it.value().toDouble(), 1) + " V";
    }
  }
  return "-";
}

QString batteryText(const QJsonObject & fields)
{
  // same order as the telemetry line (BatteryState field order): voltage, current, percentage
  QStringList volt, current, percent;
  for (auto it = fields.begin(); it != fields.end(); ++it) {
    QString name = it.key().toLower();
    double value = it.value().toDouble();
    if (name.contains("volt")) {
      volt << fixed(value, 1) + " V";
    } else if (name.contains("percent") || name.contains("soc")) {
      percent << percentText(value);
    } else if (name.contains("current")) {
      current << fixed(value, 1) + " A";
    }
  }
  QStringList parts = volt + current + percent;
  return parts.isEmpty() ? "-" : parts.join(" · ");
}
}  // namespace panel
