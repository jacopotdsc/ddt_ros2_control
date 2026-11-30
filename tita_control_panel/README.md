# TITA control panel

One window instead of several SSH terminals. On the left, the buttons grouped in boxes: each one runs a
command on the robot (over SSH) or on this PC, shows the last 3 lines of its output and can be stopped.
On the right, the telemetry: values (FSM state, requested state, radio armed or not, MPX, batteries) and
real-time plots of the last seconds (commanded and measured vx and wz, commanded and MPX-estimated COM
height, roll and pitch).

## Start

```bash
~/ddt_ros2_ws/src/tita_control_panel/run_cpp.sh                  # builds GUI + telemetry node, starts the GUI
~/ddt_ros2_ws/src/tita_control_panel/run_cpp.sh --config other.yaml
# or by hand:
cd ~/ddt_ros2_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select tita_panel_gui tita_panel_telemetry
install/tita_panel_gui/lib/tita_panel_gui/tita_panel            # [--config <file>]
build/tita_panel_gui/tita_panel_test                            # checks (embedded terminal part needs X)
```

C++ / Qt5 Widgets + yaml-cpp (the GUI package is skipped by colcon where they are missing, e.g. on the
robot). Needs `sshpass`, `ssh`, `terminator`, `xterm`, `tmux` on the PC. The SSH connection is an OpenSSH
control master (`sshpass -e ssh -M`, password only, hosts in `~/.ssh/known_hosts` only); every robot command
is a session on it (`ssh -S <socket>`, `-tt` for processes: Stop = Ctrl+C). If the panel dies, its SSH
sessions end with it (the robot commands get the hangup); local commands keep running.

## Where a command runs

- Button **without** `where`: on the robot over SSH when the panel is **connected**, otherwise on this PC.
- `where: ssh`: always on the robot (button disabled when not connected).
- `where: local`: always on this PC.

The panel opens maximized; its minimum size (about 1010×500) fits small screens too, so the window
manager's maximize button works on every screen (narrow window: the buttons column gets a horizontal
scroll bar).

A chip next to each button says where it will run ("robot" / "PC"). The telemetry follows the same rule.

## Buttons: `panel.yaml`

Everything is in `panel.yaml`: credentials (user and IP; the password is never in the file, it is typed in the GUI), the `setup` run
before every command (robot / PC), the terminal program, the telemetry settings and the buttons.
A new button is one entry:

```yaml
  - name: "My command"
    kind: process            # once | process | terminal | embedded
    where: local             # optional: ssh | local
    group: "Debug"           # optional: box it is shown in
    command: "ros2 topic echo /fsm_state"
```

The command shown under each button is exactly the one in the file. `{host}` and `{user}` are replaced
with the values of the fields at the top.

Login presets (`logins`): one button each in the connection bar, between Disconnect and the status text.
A click fills user and host; type the password, then press Connect.

```yaml
logins:
  - {name: "robot", host: 192.168.42.1, user: robot}
```

Other button fields:
- `kind: embedded`: a terminal drawn inside the panel, under the button (`xterm -into`, options in
  `local.embedded_terminal`). Inside it runs a private tmux
  session (own socket, no user config, no status bar) with the shell: ssh to the robot when `where: ssh`,
  otherwise a local shell. Keys go to it while the mouse is over it. Stop closes it (and its tmux server).
  Mouse wheel scrolls the tmux history; hold Shift to select text.
- `paste: true` (embedded): the terminal opens a plain shell and the command is not run; a **Paste command**
  button next to the name types it in the prompt (`tmux send-keys`), Enter is up to you.
- `requires_connection: true`: only while the panel is connected over SSH (button disabled otherwise);
  `{host}`, `{user}` and the password are those of the active connection, and while it runs Disconnect is
  refused. Used by *Copy src to robot*.
- `confirm: true`: asks for confirmation before starting.
- `setup: false`: the robot / PC setup is not run before the command.
- `sudo: true`: the robot password is written once on the command's stdin (`sudo -S`).
- `password: true`: the password of the field is given to `sshpass -e` through the `SSHPASS` variable,
  never written in the command (it does not show in `ps`).
- `inputs`: text boxes next to the button, a list of `{key, default, hint, type}`; `{key}` in the command
  becomes the value. `type: path` = path on the machine that runs the command (relative or `~/` = from its
  home folder, `/` = absolute); `type: remote_path` = path on the robot for `scp` (`user@host:<path>`,
  relative = robot home). Allowed characters: letters, digits, `_ - . /`. `type: flags` = short options
  like `-r -C -p`. `type: names` = names separated by spaces (may be empty, none starting with `-`).
  `label` = fixed text shown before the box.

Terminal for `kind: terminal` buttons: `local.terminal` (now
`terminator -g {panel_dir}/terminator.conf -e`, `{panel_dir}` = this folder). Ending with `-e`, the command
is passed as one string (with `terminator -x` it would be split again by a shell); otherwise as separate
arguments (e.g. `gnome-terminal --`). `terminator.conf` = the default profile with a smaller font (Ubuntu
Mono 11 instead of 13) and the same window size: 103×27 characters instead of 80×24. To change it:
`font = ...` in `terminator.conf`.

Telemetry (`telemetry` section): `window_s` = seconds shown in the plots (10), `rate_hz` = data rate (20).
The node is `src_cpp/telemetry/` (package `tita_panel_telemetry`, read-only, one JSON line per period): it
must be built with `colcon build --packages-select tita_panel_telemetry` on the machine that runs it (the
robot when connected, e.g. with the *colcon build (robot)* button after *Copy src*); if it is not built, the panel
says so next to the telemetry Start.

Telemetry tiles: FSM state, requested state, radio (armed), MPC and WBC (Hz and invalid steps, from
their log lines on `/rosout`, every 5 s), low-level loop (rate of `joint_states`, i.e. the ros2_control
loop of `rl_controller`, counted every second), batteries left · right (percentage, or voltage when the
percentage is 0; details in the tooltip), SSH link (one ping per second to the connected host).

Passwords: never read from `panel.yaml`. The password field is used only for the panel connection (given
to `sshpass -e`, the panel has no terminal to type it in). The terminals (Setup, Radio, the two scp
copies, SSH terminal) open their own `ssh` / `scp` and ask for the password themselves, in the terminal.

## Current buttons

- **Robot setup**: *Setup (Direct mode, start.bash, power save)*, a terminal inside the panel with a
  plain robot shell; *Paste command* types the block of `src/md_files/real_deployment.md` in the prompt,
  Enter runs it, sudo asks for the password there; *Copy src to robot*, a terminal inside the panel
  running `scp {flags} {src} {user}@{host}:{dst}/` (asks the password there), three boxes (folder on the PC,
  default `ddt_ros2_ws/src`; folder on the robot, default `ddt_ros2_ws/`; scp options, default `-r`), only
  while connected, asks for confirmation; overwrites the files with the
  same name, does not delete files that exist only on the robot; `src` is about 1.3 GB. *colcon build (robot)* (only while
  connected) and *colcon build (PC)*, two boxes each: workspace (from ~, default `ddt_ros2_ws`) and, after
  `--packages-select`, the packages (empty = `colcon build` of every package, otherwise only the packages
  written there, separated by spaces); only ROS is sourced before it (the workspace `install/` may not exist yet).
- **Robot** (all `where: ssh`, always on the robot; every command starts with
  `source ~/ddt_ros2_ws/install/setup.bash &&`): `hw.launch`, radio (`teleop_command`, a terminal inside the
  panel), MPX launch (state estimator, `base_state_source:=filter`), Rerun.
- **Simulation** (this PC): Gazebo, radio keyboard (a terminal inside the panel, like the robot Radio;
  the keys go to it while the mouse is over it), MPX launch (filter), Rerun.
- **Other**: *Bag*, the text box is the destination path (relative = from the home folder of the machine
  that runs it, or `~/...`, `/...`; the last part is the bag name; it does not start if it already exists);
  *Copy bag robot → PC*, a terminal inside the panel, three boxes (bag on the robot, folder on the PC,
  scp options default `-r`): `scp` of the bag, then of its `.info` folder (the password is asked twice).
- **Debug**: ping to the robot (last 3 lines = latency), SSH terminal.

## Connection rules

- The window **cannot be closed while connected over SSH**, in any way (window button, Ctrl+C, SIGTERM or
  SIGHUP of the launching terminal): press Disconnect first. Only `kill -9` cannot be blocked.
- Nor **while something started by the panel runs** (local too, e.g. Gazebo, and the telemetry): stop it
  with its Stop button (or Stop all); the panel never stops it by itself when closing.
- **Disconnect is refused while something runs over SSH** (robot commands, robot telemetry, the embedded
  terminal on the robot): stop them first; the message lists them.
- `kind: terminal` windows (e.g. *SSH terminal*) are processes of the panel too: Stop / Stop all close
  them, and while one on the robot is open Disconnect is refused. The terminal program must stay in its
  own process (`terminator -u`, or `gnome-terminal --wait`), otherwise the panel cannot follow the window.

## How a process is stopped

- **Robot:** Stop sends Ctrl+C in the remote terminal (as pressing it in an SSH terminal). If it is still
  running after 10 s, the channel is closed. If the connection drops, the robot processes stop as when an
  SSH terminal is closed.
- **PC:** Stop sends SIGINT to the whole process group of the command; SIGKILL after 10 s.
- **Terminals** (inside the panel or windows): Stop closes the terminal (SIGTERM); what runs in it gets
  the hangup (SIGHUP), on the robot too (the ssh session ends).
- **Stop all** stops everything the panel started (never other processes): commands, terminals, telemetry.
  Closing the window is refused while something runs. What can survive: a program that detaches itself
  (daemon, `nohup`, `setsid`, a systemd service) or, on the robot, one that ignores the hangup.

## Files

| File | What |
|---|---|
| `panel.yaml` | credentials, setup, terminal, telemetry, buttons and commands |
| `run_cpp.sh` | builds the two packages and starts the GUI |
| `src_cpp/gui/` | the GUI, package `tita_panel_gui` (`src/`, checks in `test/test_panel.cpp`) |
| `src_cpp/telemetry/` | telemetry node, package `tita_panel_telemetry` |
| `terminator.conf` | terminator profile of the terminal buttons (smaller font, same window size) |
| `logs/` | full output of every command (`<button>_<date>.log`, not in git) |

Benchmark of 28/11 (Python version, removed, against this one; data in `agent/panel_benchmark_2026_11_28`):
with the telemetry on, GUI ~9 % of a core and telemetry node ~9 % (Python: ~99 % and ~70 %).
