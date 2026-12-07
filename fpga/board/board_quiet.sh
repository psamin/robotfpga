#!/bin/sh
# Quiet the KR260 for the arm run: stop the non-essential systemd timers (apt, man-db, updatedb, fwupd, motd,
# snap repair, ...) so none fires mid-run and eats an A53 core (an updater spinning one core once doubled the
# ARM time, 22 -> 41 s). Reversible: `restore` starts exactly the timers this script stopped; a reboot also
# restores them (stop is not disable). Never touches a running service, the FPGA, the clock or the network.
#
#   sudo sh fpga/board/board_quiet.sh status    # what is scheduled / running now (read-only)
#   sudo sh fpga/board/board_quiet.sh stop      # stop the listed timers that are active; saved list in $STATE
#   sudo sh fpga/board/board_quiet.sh restore   # start them again
#
# Root: the Jupyter terminal (PYNQ's Jupyter runs as root), or any root shell.
STATE=/run/board_quiet.timers
CANDIDATES="apt-daily.timer apt-daily-upgrade.timer man-db.timer plocate-updatedb.timer mlocate.timer \
fwupd-refresh.timer motd-news.timer update-notifier-download.timer update-notifier-motd.timer \
snapd.snap-repair.timer e2scrub_all.timer fstrim.timer dpkg-db-backup.timer ua-timer.timer \
apport-autoreport.timer sysstat-collect.timer sysstat-summary.timer logrotate.timer"
BUSY="unattended-upgrades apt-daily.service apt-daily-upgrade.service packagekit man-db.service \
plocate-updatedb.service fwupd snapd"

case "$1" in
status)
  echo "== timers (next run, UTC board clock)"; systemctl list-timers --all --no-pager 2>/dev/null
  echo "== services that load a core when they run"
  for s in $BUSY; do printf '%-28s %s\n' "$s" "$(systemctl is-active "$s" 2>/dev/null)"; done
  echo "== top CPU now"; ps -eo pid,pcpu,etime,args --sort=-pcpu | head -8
  [ -f "$STATE" ] && echo "== stopped by this script: $(cat "$STATE")"
  ;;
stop)
  [ "$(id -u)" = 0 ] || { echo "needs root"; exit 1; }
  : > "$STATE.new"
  for t in $CANDIDATES; do
    if [ "$(systemctl is-active "$t" 2>/dev/null)" = active ]; then
      systemctl stop "$t" && echo "$t" >> "$STATE.new" && echo "stopped $t"
    fi
  done
  cat "$STATE.new" >> "$STATE" 2>/dev/null; rm -f "$STATE.new"
  for s in $BUSY; do
    [ "$(systemctl is-active "$s" 2>/dev/null)" = active ] && echo "WARNING: $s is RUNNING now (not stopped by this script; wait for it or stop it yourself)"
  done
  echo "done; restore with: sudo sh $0 restore"
  ;;
restore)
  [ "$(id -u)" = 0 ] || { echo "needs root"; exit 1; }
  [ -s "$STATE" ] || { echo "nothing recorded in $STATE"; exit 0; }
  for t in $(sort -u "$STATE"); do systemctl start "$t" && echo "started $t"; done
  rm -f "$STATE"
  ;;
*) echo "usage: sudo sh $0 status|stop|restore"; exit 2 ;;
esac
