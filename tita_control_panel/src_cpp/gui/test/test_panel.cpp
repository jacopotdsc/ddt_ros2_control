// Checks of the panel: configuration, text boxes, commands, local
// processes and Stop, close rules, telemetry tiles (fake telemetry program), embedded terminal + Paste.
// Run:  tita_panel_test [--grab <png>]   (needs an X display for the embedded terminal part)
#include <unistd.h>

#include <cstdio>
#include <functional>

#include <QApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QProcess>
#include <QScrollBar>
#include <QStyleFactory>
#include <QTemporaryDir>
#include <QTextStream>
#include <QThread>

#include "common.hpp"
#include "panel.hpp"

using namespace panel;

namespace
{
int passed = 0, failed = 0;

void check(bool ok, const QString & label)
{
  (ok ? passed : failed)++;
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", label.toUtf8().constData());
  std::fflush(stdout);
}

void wait(int ms)
{
  QElapsedTimer t;
  t.start();
  while (t.elapsed() < ms) {
    QApplication::processEvents(QEventLoop::AllEvents, 20);
    QThread::msleep(10);
  }
}

bool waitFor(const std::function<bool()> & condition, int ms)
{
  QElapsedTimer t;
  t.start();
  while (t.elapsed() < ms) {
    if (condition()) {
      return true;
    }
    wait(50);
  }
  return condition();
}

void writeFile(const QString & path, const QString & text, bool executable = false)
{
  QDir().mkpath(QFileInfo(path).absolutePath());
  QFile f(path);
  f.open(QIODevice::WriteOnly);
  f.write(text.toUtf8());
  f.close();
  if (executable) {
    f.setPermissions(f.permissions() | QFileDevice::ExeOwner);
  }
}

ButtonRow * row(Panel & p, const QString & name)
{
  for (auto * r : p.rows) {
    if (r->button.name == name) {
      return r;
    }
  }
  return nullptr;
}

std::map<QString, QString> values(ButtonRow * r)
{
  std::map<QString, QString> v;
  for (auto & [spec, box] : r->inputs) {
    v[spec.key] = Panel::inputValue(spec, box->text().trimmed()).value_or("?");
  }
  return v;
}
}  // namespace

int main(int argc, char ** argv)
{
  QApplication app(argc, argv);
  app.setStyle(QStyleFactory::create("Fusion"));
  app.setStyleSheet(styleSheet());
  QString grab_path = app.arguments().contains("--grab") ? app.arguments().value(app.arguments().indexOf("--grab") + 1) : "";
  QTemporaryDir tmp;

  // ---- 1. the real panel.yaml
  {
    Panel p(QDir(PANEL_DIR).filePath("panel.yaml"));
    QStringList names;
    for (auto * r : p.rows) {
      names << r->button.name;
    }
    check(names.value(0).startsWith("Setup") && names.contains("Copy src to robot") && names.contains("colcon build (robot)") && names.contains("colcon build (PC)") &&
            names.contains("MPX launch") && names.contains("Copy bag robot → PC") && names.contains("Ping robot"),
          "panel.yaml buttons: " + names.join(", "));
    QSize minimum = p.minimumSizeHint();
    check(minimum.width() <= 1300 && minimum.height() <= 650,
          QString("window fits a 1360x768 screen: minimum %1x%2").arg(minimum.width()).arg(minimum.height()));
    // 1360x768 screen (window ~700 px high inside): compact = narrower left column, same heights, vertical scroll
    p.resize(1360, 700);
    p.show();
    p.setCompact(false);
    wait(200);
    int normal_h = p.buttonsContent()->sizeHint().height();
    p.setCompact(true);
    wait(200);
    int compact_h = p.buttonsContent()->sizeHint().height(), view_h = p.buttonsScroll()->viewport()->height();
    check(!p.buttonsScroll()->horizontalScrollBar()->isVisible(),
          QString("compact (1360x768): no horizontal scroll bar (buttons %1 px wide, column %2 px)")
            .arg(p.buttonsContent()->minimumSizeHint().width()).arg(p.buttonsScroll()->viewport()->width()));
    check(compact_h >= normal_h && !row(p, "hw.launch")->command->isHidden(),
          QString("compact (1360x768): spacing not reduced, buttons %1 px (normal %2, column %3 px), command lines kept")
            .arg(compact_h).arg(normal_h).arg(view_h));
    p.setCompact(false);
    p.hide();
    check(p.user_edit->text() == "robot" && p.host_edit->text() == "192.168.42.1" && p.password_edit->text().isEmpty(),
          "user/host from panel.yaml, password never from the file");
    ButtonRow * copy = row(p, "Copy src to robot");
    QStringList defaults;
    for (auto & [spec, box] : copy->inputs) {
      defaults << box->text();
    }
    check(defaults == QStringList({"ddt_ros2_ws/src", "ddt_ros2_ws/", "-r"}), "Copy src: three boxes " + defaults.join(" | "));
    check(p.commandText(copy->button, values(copy)) == "scp -r $HOME/ddt_ros2_ws/src robot@192.168.42.1:ddt_ros2_ws/" &&
            copy->embedded,
          "Copy src: terminal in the panel, plain scp: " + p.commandText(copy->button, values(copy)));
    ButtonRow * bag_copy = row(p, "Copy bag robot → PC");
    check(bag_copy->embedded && p.commandText(bag_copy->button, values(bag_copy)) ==
            "mkdir -p $HOME/ddt_ros2_ws/bags && scp -r robot@192.168.42.1:bags/panel $HOME/ddt_ros2_ws/bags/ && "
            "scp -r robot@192.168.42.1:bags/panel.info $HOME/ddt_ros2_ws/bags/",
          "Copy bag: terminal in the panel, plain scp of bag and .info");
    bool sourced = true;
    for (const char * n : {"hw.launch", "Radio (teleop_command)", "MPX launch", "Rerun"}) {
      sourced = sourced && row(p, n)->button.command.startsWith("source ~/ddt_ros2_ws/install/setup.bash && ");
    }
    check(sourced && !row(p, "Radio (teleop_command)")->button.command.contains("LOCALHOST") &&
            !row(p, "Gazebo")->button.command.contains("LOCALHOST"),
          "robot commands start with source ~/ddt_ros2_ws/install/setup.bash");
    ButtonRow * build = row(p, "colcon build (robot)");
    QString build_cmd = p.commandText(build->button, {{"ws", "ddt_ros2_ws"}, {"packages", "mpx rl_controller"}});
    QProcess sh;
    sh.start("bash", {"-c", "source(){ :; }; colcon(){ echo \"colcon $*\"; }; " + build_cmd});
    sh.waitForFinished();
    check(QString::fromUtf8(sh.readAllStandardOutput()).trimmed() == "colcon build --packages-select mpx rl_controller",
          "colcon build with packages");
    sh.start("bash", {"-c", "source(){ :; }; colcon(){ echo \"colcon $*\"; }; " + p.commandText(build->button, {{"ws", "ddt_ros2_ws"}, {"packages", ""}})});
    sh.waitForFinished();
    check(QString::fromUtf8(sh.readAllStandardOutput()).trimmed() == "colcon build", "colcon build, empty box = all");
    // text boxes
    InputSpec path{"k", "", "", "path", ""}, remote{"k", "", "", "remote_path", ""}, flags{"k", "", "", "flags", ""},
      names_spec{"k", "", "", "names", ""}, text{"k", "", "", "text", ""};
    check(Panel::inputValue(path, "bags/x").value_or("") == "$HOME/bags/x" && Panel::inputValue(path, "~/a/").value_or("") == "$HOME/a" &&
            Panel::inputValue(path, "/tmp/").value_or("") == "/tmp" && !Panel::inputValue(path, "a//b") &&
            !Panel::inputValue(path, "a;rm") && Panel::inputValue(remote, "ddt_ros2_ws/").value_or("") == "ddt_ros2_ws",
          "path / remote_path boxes");
    check(Panel::inputValue(flags, "-r -C").has_value() && Panel::inputValue(flags, "").has_value() &&
            !Panel::inputValue(flags, "-r; rm") && !Panel::inputValue(flags, "--recursive") &&
            Panel::inputValue(names_spec, "  mpx   rl ").value_or("") == "mpx rl" && Panel::inputValue(names_spec, "").has_value() &&
            !Panel::inputValue(names_spec, "--symlink-install") && !Panel::inputValue(names_spec, "$(id)") &&
            !Panel::inputValue(text, "a b"),
          "flags / names / text boxes");
    // terminals: own ssh session, no password passed
    p.ssh.user = "robot";
    p.ssh.host = "192.168.42.1";
    ButtonRow * term = row(p, "SSH terminal");
    auto [targv, tenv] = p.terminalArgv(term->button, "", true);
    check(targv.mid(0, 5) == QStringList({"terminator", "-g", PANEL_DIR + "/terminator.conf", "-u", "-e"}) &&
            shellSplit(targv.value(5)).value(2).startsWith("ssh -t robot@192.168.42.1") && !tenv.contains("SSHPASS"),
          "SSH terminal: terminator -u -e, plain ssh -t, no SSHPASS");
    ButtonRow * setup = row(p, "Setup (Direct mode, start.bash, power save)");
    auto [eargv, eenv] = p.embeddedArgv(setup->button, p.commandText(setup->button, {}), true, 123, 90, 20, "sock", "panel");
    int e = eargv.indexOf("-e");
    check(eargv.value(0) == "xterm" && eargv.value(eargv.indexOf("-into") + 1) == "123" &&
            eargv.mid(e + 1, 7) == QStringList({"tmux", "-L", "sock", "-f", "/dev/null", "new-session", "-s"}) &&
            eargv.value(e + 9) == "ssh -t robot@192.168.42.1" && setup->paste != nullptr && !eenv.contains("SSHPASS"),
          "Setup: xterm -into, tmux, plain robot login (Paste button)");
    ButtonRow * radio = row(p, "Radio (teleop_command)");
    auto [rargv, renv] = p.embeddedArgv(radio->button, p.commandText(radio->button, {}), true, 1, 90, 20, "s", "panel");
    QString remote_cmd = shellSplit(shellSplit(rargv.value(rargv.indexOf("-e") + 9)).last()).last();
    check(radio->embedded && radio->paste == nullptr && remote_cmd.startsWith("source /opt/ros/humble/setup.bash") &&
            remote_cmd.endsWith("; exec bash -i"),
          "Radio: embedded terminal that runs the node right away");
    ButtonRow * keyboard = row(p, "Radio keyboard (sim)");
    auto [kargv, kenv] = p.embeddedArgv(keyboard->button, p.commandText(keyboard->button, {}), false, 1, 90, 20, "s", "panel");
    QString local_cmd = shellSplit(kargv.value(kargv.indexOf("-e") + 9)).last();
    check(keyboard->embedded && keyboard->paste == nullptr && local_cmd.startsWith("source /opt/ros/humble/setup.bash") &&
            local_cmd.endsWith("ros2 run keyboard_controller radio_keyboard; exec bash -i"),
          "Radio keyboard (sim): terminal inside the panel, runs radio_keyboard right away");
    p.ssh.user.clear();
    p.ssh.host.clear();
    p.refreshForTest();
    if (!grab_path.isEmpty()) {  // the real panel.yaml
      p.resize(1500, 950);
      p.show();
      wait(500);
      p.grab().save(QString(grab_path).replace(".png", "_config.png"));
      p.resize(1360, 730);  // 1360x768 screen
      p.setCompact(true);
      wait(500);
      p.grab().save(QString(grab_path).replace(".png", "_compact.png"));
      p.setCompact(false);
    }
    check(!row(p, "MPX launch")->start->isEnabled() && row(p, "Gazebo")->start->isEnabled() &&
            !copy->start->isEnabled() && row(p, "Bag")->chip->text() == "PC",
          "not connected: where ssh / requires_connection disabled, no where -> PC");
  }

  // ---- 2. local processes, Stop, close rules
  QString cfg = tmp.filePath("panel_test.yaml");
  writeFile(cfg, QString(R"YAML(robot: {host: 127.0.0.1, user: tester, setup: "true"}
local: {setup: "true", embedded_terminal: "xterm -fa 'Ubuntu Mono' -fs 11", terminal: "terminator -u -e"}
telemetry: {window_s: 10, rate_hz: 20}
buttons:
  - {name: "echo once", kind: once, where: local, command: "echo hello from once; echo second line"}
  - {name: "tick", kind: process, where: local, command: "while true; do echo tick; sleep 0.2; done"}
  - {name: "stubborn", kind: process, where: local, command: "trap '' INT; while true; do echo still; sleep 0.5; done"}
  - {name: "no where", kind: process, command: "while true; do echo where-test; sleep 0.5; done"}
  - {name: "bad box", kind: once, where: local, inputs: [{key: v, default: "a;b"}], command: "echo {v}"}
  - {name: "Terminal test", where: local, kind: terminal, setup: false, command: "sleep 4242"}
  - {name: "Embedded test", group: "Robot setup", where: local, kind: embedded, paste: true, setup: false,
     command: 'echo -e "\n--[S] $(echo active)" && echo HELLO_PASTED'}
)YAML"));
  {
    Panel p(cfg);
    QStringList errors;
    p.error_hook = [&](const QString & w, const QString & t) { errors << w + ": " + t; };
    p.confirm_hook = [](const QString &) { return true; };
    p.show();
    wait(300);
    row(p, "echo once")->start->click();
    waitFor([&] { return !row(p, "echo once")->task->running(); }, 3000);
    wait(300);
    Snapshot s = row(p, "echo once")->task->snapshot();
    check(s.state == "done" && s.exit_code == 0 && s.lines == QStringList({"hello from once", "second line"}) &&
            row(p, "echo once")->state->text() == "done (0)",
          "once: output lines and done (0)");
    ButtonRow * tick = row(p, "tick");
    tick->start->click();
    wait(800);
    check(tick->task->running() && tick->task->snapshot().lines.contains("tick") && tick->state->text() == "running" &&
            !tick->start->isEnabled() && tick->stop->isEnabled(),
          "process: running, output, Start disabled / Stop enabled");
    // close refused while it runs (no question), process left running
    p.close();
    wait(300);
    check(p.isVisible() && tick->task->running() && !errors.isEmpty() && errors.last().contains("tick"),
          "close refused while a process runs: " + errors.value(errors.size() - 1));
    tick->stop->click();
    waitFor([&] { return !tick->task->running(); }, 3000);
    check(!tick->task->running(), "Stop (SIGINT to the group) ends it");
    ButtonRow * stubborn = row(p, "stubborn");
    stubborn->start->click();
    wait(800);
    stubborn->stop->click();
    wait(3000);
    bool still = stubborn->task->running();
    waitFor([&] { return !stubborn->task->running(); }, 12000);
    check(still && !stubborn->task->running() && stubborn->task->snapshot().lines.join("\n").contains("forced stop"),
          "ignores SIGINT: still running at 3 s, SIGKILL after 10 s");
    ButtonRow * nowhere = row(p, "no where");
    nowhere->start->click();
    wait(600);
    check(nowhere->task->running() && !nowhere->task->onRobot() && nowhere->chip->text() == "PC", "no where: runs on the PC");
    errors.clear();
    row(p, "bad box")->start->click();
    wait(200);
    check(!row(p, "bad box")->task->running() && errors.value(0).contains("invalid value 'a;b'"), "invalid text box refused");
    nowhere->stop->click();
    waitFor([&] { return !nowhere->task->running(); }, 3000);
    bool logs = false;
    for (const auto & f : QDir(logDir()).entryList()) {
      logs = logs || f.startsWith("echo_once_");
    }
    check(logs, "log files in logs/");

  }

  // ---- 3. telemetry tiles with a fake C++ telemetry program
  QString fake_ws = tmp.filePath("ws");
  writeFile(fake_ws + "/" + TELEMETRY_CPP, R"(#!/bin/bash
while true; do
  echo '{"armed": true, "battery_left": {"voltage": 25.812, "current": -1.235, "percentage": 0.781}, "battery_right": {"voltage": 25.7, "current": -1.235, "percentage": 0.0}, "cmd_key": "mpc", "com_z_cmd": 0.35, "com_z_mpx": 0.3481, "fsm_state": "mpc", "llc_hz": 499.6, "mpx_hz": 49.8, "mpx_invalid": 2, "pitch_deg": -11.4, "roll_deg": 5.7, "time": 1.0, "vx_cmd": 0.4, "vx_meas": 0.12, "wbc_hz": 99.7, "wbc_invalid": 0, "wz_cmd": -0.6, "wz_meas": 0.00001, "yaw_deg": 17.1}'
  sleep 0.05
done
)", true);
  QString cfg2 = tmp.filePath("panel_tel.yaml");
  writeFile(cfg2, QString("robot: {host: 127.0.0.1, user: tester, setup: \"true\"}\n"
                          "local: {setup: \"cd %1\"}\ntelemetry: {window_s: 10, rate_hz: 20}\n"
                          "buttons:\n  - {name: \"x\", where: local, command: \"true\"}\n").arg(fake_ws));
  {
    Panel p(cfg2);
    p.resize(1500, 950);
    p.show();
    p.telemetry_start->click();
    wait(2500);
    std::map<QString, QString> t;
    for (auto & [k, v] : p.tiles) {
      t[k] = v->text();
    }
    check(t["fsm"] == "mpc" && t["key"] == "mpc" && t["armed"] == "ARMED" && t["mpx"] == "50 Hz · inv 2" &&
            t["wbc"] == "100 Hz · inv 0" && t["llc"] == "500 Hz" && t["battery"] == "78 % · 25.7 V" && t["link"] == "-",
          QString("tiles: %1 | %2 | %3 | %4 | %5 | %6 | %7 | %8").arg(t["fsm"], t["key"], t["armed"], t["mpx"], t["wbc"], t["llc"], t["battery"], t["link"]));
    check(p.tiles["battery"]->toolTip() == "left: 25.8 V · -1.2 A · 78 %\nright: 25.7 V · -1.2 A · 0 %",
          "battery tooltip: " + p.tiles["battery"]->toolTip());
    check(p.telemetry_age->text().startsWith("data 0."), "data age: " + p.telemetry_age->text());
    if (!grab_path.isEmpty()) {
      p.grab().save(grab_path);
    }
    // Stop all also stops the telemetry
    p.confirm_hook = [](const QString &) { return true; };
    QPushButton * stop_all = nullptr;
    for (auto * b : p.findChildren<QPushButton *>()) {
      if (b->text().contains("Stop all")) {
        stop_all = b;
      }
    }
    stop_all->click();
    bool stopped = waitFor([&] { return !p.telemetry.running(); }, 3000);
    check(stopped, "Stop all stops the telemetry (fake node)");
  }
  {  // real telemetry node on this PC, real panel.yaml (not connected): Stop all stops it within 3 s
    Panel p(QDir(PANEL_DIR).filePath("panel.yaml"));
    p.confirm_hook = [](const QString &) { return true; };
    p.show();
    p.telemetry_start->click();
    wait(4000);
    bool was_running = p.telemetry.running();
    for (auto * b : p.findChildren<QPushButton *>()) {
      if (b->text().contains("Stop all")) {
        b->click();
      }
    }
    bool stopped = waitFor([&] { return !p.telemetry.running(); }, 3000);
    check(was_running && stopped, "real telemetry node: Stop all stops it within 3 s");
  }
  QString cfg3 = tmp.filePath("panel_nobuild.yaml");
  writeFile(cfg3, "local: {setup: \"cd /tmp\"}\nbuttons: []\n");
  {
    Panel p(cfg3);
    p.show();
    p.telemetry_start->click();
    waitFor([&] { return !p.telemetry.running(); }, 3000);
    wait(400);
    check(p.telemetry_age->text().startsWith("telemetry not built here"), "not built: " + p.telemetry_age->text());
  }

  // ---- 4. embedded terminal + Paste (X display)
  if (qEnvironmentVariable("QT_QPA_PLATFORM") != "offscreen") {
    Panel p(cfg);
    p.resize(1300, 800);
    p.show();
    wait(800);
    // terminal window (kind: terminal) is a task: Stop all closes it and what runs in it
    ButtonRow * term = row(p, "Terminal test");
    term->start->click();
    wait(2500);
    qint64 pid = term->task->running() ? 1 : 0;
    QProcess find;
    find.start("bash", {"-c", "ps -eo pid,args | grep '[s]leep 4242' | grep -v grep | grep -v bash"});
    find.waitForFinished();
    bool child = !find.readAllStandardOutput().trimmed().isEmpty();
    check(pid && child && term->stop->isVisible() && term->chip->text() == "PC", "terminal window open, its command running, Stop shown");
    p.confirm_hook = [](const QString &) { return true; };
    for (auto * b : p.findChildren<QPushButton *>()) {
      if (b->text().contains("Stop all")) {
        b->click();
      }
    }
    bool closed = waitFor([&] { return !term->task->running(); }, 4000);
    wait(500);
    QProcess ps;
    ps.start("bash", {"-c", "ps -eo pid,args | grep '[s]leep 4242' | grep -v grep | grep -v bash"});
    ps.waitForFinished();
    QString left = QString::fromUtf8(ps.readAllStandardOutput()).trimmed();
    check(closed && left.isEmpty(), QString("Stop all closes the terminal window (closed=%1) and its command (left: '%2')")
                                       .arg(closed).arg(left));
    ButtonRow * r = row(p, "Embedded test");
    check(r->paste != nullptr && !r->paste->isEnabled(), "Paste disabled before opening");
    r->start->click();
    wait(2500);
    QString sock = r->task->tmux_socket, sess = r->task->tmux_session;
    auto pane = [&] { return tmux(sock, {"capture-pane", "-p", "-t", sess}).out; };
    QStringList lines = pane().split('\n', Qt::SkipEmptyParts);
    check(r->embed->isVisible() && !lines.isEmpty() && lines.last().trimmed().endsWith("$"),
          "xterm inside the panel, plain shell: " + lines.value(lines.size() - 1));
    check(r->paste->isEnabled(), "Paste enabled");
    r->paste->click();
    wait(800);
    QString flat = pane().remove('\n');
    check(flat.contains("echo HELLO_PASTED") && !pane().contains("--[S] active"), "Paste: typed in the prompt, not run");
    tmux(sock, {"send-keys", "-t", sess, "Enter"});
    wait(1000);
    check(pane().contains("--[S] active") && pane().contains("\nHELLO_PASTED"), "Enter runs it");
    r->stop->click();
    wait(2500);
    check(!r->task->running() && tmux(sock, {"ls"}).code != 0 && !r->embed->isVisible(), "Stop: xterm closed, tmux gone");
  }
  // ---- 5. SSH errors (TITA_PANEL_TEST_SSH=1): wrong password to localhost, unknown host key
  if (qEnvironmentVariable("TITA_PANEL_TEST_SSH") == "1") {
    SshConnection ssh;
    QString error;
    bool ok = ssh.connect("localhost", qEnvironmentVariable("USER"), "certainly-not-the-password", &error);
    check(!ok && !ssh.connected() && !error.isEmpty(), "wrong password refused: " + error);
    ok = ssh.connect("127.0.0.2", "nobody", "x", &error);
    check(!ok && !error.isEmpty(), "host not in known_hosts or not reachable: " + error);
  }
  std::printf("%d/%d PASS\n", passed, passed + failed);
  return failed == 0 ? 0 : 1;
}
