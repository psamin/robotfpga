#!/bin/sh
# final_server.sh: the 8 AM policy server and board recovery in one place (l11 completeness critic, 2026-11-23).
# ROOT shell on the board, cwd /home/ubuntu/smolvla (Jupyter terminal http://192.168.137.35:9090, or brd.py).
#
#   sh fpga/board/final_server.sh print     # print the exact commands it would run (changes nothing)
#   sh fpga/board/final_server.sh status    # server / watchdog / PL clock / QoS / newest server log
#   sh fpga/board/final_server.sh stop      # stop the policy server (any serve_policy_fpga / serve_levers)
#   sh fpga/board/final_server.sh start     # drop caches, QoS, start the server, wait for "PolicyServer started"
#   sh fpga/board/final_server.sh recover   # board rebooted / FPGA hung: stop, overlay, clock 250 + verify,
#                                                # watchdog, QoS, check_engine, start  (RUN_ARM.md section R)
#
# The BOARD OWNER sets the three variables below during the board validation (timeline B4) and records the
# result in RUN_ARM.md's status box. Nothing here was run on the board when it was written: `print` first.
# Never moves or powers the arm. The only clock command is the user-approved `plclock set 250` (IOPLL/4).

BIT=${BIT:-float_f12a.bit}      # l16 (2026-11-24): final12a, validated on the board at 250 MHz (final11 = float_r240f11.bit, the fallback)
TIER=${TIER:-B}                 # l16 default B (validated: duty 1.000, D 1.631 s on final12a). A = the l10 server (serve_levers.py)
                                # B = A + guards + split-start + keep-policy (adopt only after B4 passes on the board)
JITF=${JITF:-0.78}              # jit's initial F estimate, s (it learns; final12a + levers + xpall + io15 live median 0.767 s)

WD=/home/ubuntu/smolvla
PY=/home/ubuntu/lerobot-venv/bin/python
PYNQ=/usr/local/share/pynq-venv/bin/python3
CKPT=$WD/ckpt/smolvla-so101_medicine_bottle_pickplace-12392-native
ENVS="HF_HOME=$WD/hfcache HF_HUB_OFFLINE=1"
LEVERS=${LEVERS:-pv1_addd,sdx=8192,ldx=8192,xpall=8192}  # l16: xpall=8192 board-checked bit-exact on final12a (build/brief/l16/board_log.md)
EXTRA=${EXTRA---obs-shm 8082 --jit-stale-ms 100 --jit-stale-wait-ms 80}  # l19: defaults = the shared-memory observation hand-off listener for the ONBOARD client (opt-in per client; the laptop client is unaffected) + the jit stale guard (scheduling only). EXTRA="" turns it off; other extra serve_policy_fpga flags go here too
COMMON="--engine xrt --path list --threads 3 --arenas 2 --inflight 2 --clock-mhz 0 --schedule jit --fast-host --lazy-obs --coarse-wait --fast-pre --obs-socket 8081 --switch-interval-ms 0.5 --jit-fpga-s $JITF --port 8080 $EXTRA"
case "$TIER" in
  # A: exactly the l10 live-validated server (serve_levers.py takes only --levers / --qos out of argv, so no literal
  #    serve_policy_fpga.py here; preflight.ps1 and this script also match "serve_levers"). QoS applied in start.
  A) SERVER="build/brief/l10/serve_levers.py --levers $LEVERS $COMMON --spec-pre jit" ;;
  # B: serve_guarded (the literal fpga/board/serve_policy_fpga.py keeps the process checks working) + split-start
  #    without --spec-pre (split_start.md: spec-pre only cancels its work once split; and keep-policy + spec-pre +
  #    split-start stacks prepare_images hooks on every kept reconnect, untested) + keep-policy with its load lock.
  B) SERVER="fpga/board/serve_guarded.py --health-log-s 60 --expect-pl-mhz 250 --single-client --gc-freeze --levers $LEVERS fpga/board/serve_policy_fpga.py $COMMON --split-start 3 --keep-policy --keep-policy-file logs/last_instructions.pkl --preload" ;;
  *) echo "TIER must be A or B"; exit 2 ;;
esac

cd "$WD" || { echo "FAIL: $WD missing"; exit 1; }

server_pid() { ps -eo pid,args | awk '$2 ~ /lerobot-venv.bin.python$/ && /serve_policy_fpga|serve_levers|serve_guarded/ && !/--selftest/ {print $1}'; }

do_status() {
  P=$(server_pid)
  if [ -n "$P" ]; then echo "server: PID $P: $(ps -o args= -p $P | cut -c1-200)"; else echo "server: NOT RUNNING"; fi
  W=$(ps -eo pid,args | awk '/plclock.py watchdog/ && !/awk/ {print $1}' | head -1)
  echo "watchdog: ${W:-NOT RUNNING}; $(tail -1 logs/plclock_watchdog.log 2>/dev/null | cut -c1-120)"
  python3 fpga/board/plclock.py verify 250 >/dev/null 2>&1 && echo "PL clock 0: verify 250 OK" || echo "PL clock 0: verify 250 FAILED -> recover"
  python3 fpga/board/axi_qos.py show 2>/dev/null | grep -iE "hpc0|afifm0" | head -2
  echo "fpga manager: $(cat /sys/class/fpga_manager/fpga0/state 2>/dev/null)"
  L=$(ls -t logs/policy_server_final_*.log 2>/dev/null | head -1)
  echo "server log: ${L:-none}"
  [ -n "$L" ] && grep -a -E 'PolicyServer started|POLICY READY|PL clock 0|serve_guarded|REFUSED|Traceback|EXIT|jit chunk #' "$L" | tail -5 | cut -c1-200
  echo "clients: $(ss -Htn state established '( sport = :8080 )' 2>/dev/null | wc -l) on 8080, $(ss -Htn state established '( sport = :8081 )' 2>/dev/null | wc -l) on 8081"
  echo "temps (millideg): $(cat /sys/class/hwmon/hwmon*/temp*_input 2>/dev/null | tr '\n' ' ')"
}

do_stop() {
  P=$(server_pid)
  [ -z "$P" ] && { echo "stop: no server running"; return 0; }
  kill $P; i=0
  while [ $i -lt 20 ] && [ -n "$(server_pid)" ]; do sleep 1; i=$((i + 1)); done
  [ -n "$(server_pid)" ] && { echo "stop: still running after 20 s, kill -9"; kill -9 $(server_pid); sleep 2; }
  echo "stop: server stopped"
}

do_start() {
  [ -n "$(server_pid)" ] && { echo "start: a server is already running (PID $(server_pid)): stop first"; return 1; }
  python3 fpga/board/plclock.py verify 250 || { echo "start: REFUSED: PL clock 0 is not 250 MHz -> recover"; return 1; }
  sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory 2>/dev/null
  echo "CmaFree: $(awk '/CmaFree/ {print $2" kB"}' /proc/meminfo)"
  python3 fpga/board/axi_qos.py apply --profile io15 || { echo "start: REFUSED: axi_qos apply failed (read the line above)"; return 1; }
  LOG=logs/policy_server_final_$(date +%H%M%S).log
  # shellcheck disable=SC2086
  setsid nohup sh -c "env $ENVS $PY $SERVER; echo EXIT \$?" > "$LOG" 2>&1 < /dev/null &
  echo "start: tier $TIER, log $LOG"
  i=0
  while [ $i -lt 90 ]; do
    grep -aq 'PolicyServer started' "$LOG" && { echo "start: PolicyServer started after ${i} s"; grep -a -E 'serve_guarded|list_levers|POLICY READY|REFUSED' "$LOG" | cut -c1-200; return 0; }
    grep -aqE '^EXIT|REFUSED|Traceback' "$LOG" && { echo "start: FAILED"; tail -15 "$LOG"; return 1; }
    sleep 1; i=$((i + 1))
  done
  echo "start: no 'PolicyServer started' within 90 s"; tail -15 "$LOG"; return 1
}

do_recover() {
  do_stop
  echo "recover: loading $BIT (PL idle, no server)"
  $PYNQ fpga/board/load_overlay.py --bit "$BIT" --max-mhz 240 || { echo "recover: load_overlay FAILED"; return 1; }
  python3 fpga/board/plclock.py set 250 --no-idle-check --apply
  python3 fpga/board/plclock.py verify 250 || { echo "recover: verify 250 FAILED: do not start the server"; return 1; }
  for W in $(ps -eo pid,args | awk '/plclock.py watchdog/ && !/awk/ {print $1}'); do kill $W; done
  setsid nohup python3 fpga/board/plclock.py watchdog 250 --interval 1 > logs/plclock_watchdog.log 2>&1 < /dev/null &
  sleep 3; tail -1 logs/plclock_watchdog.log
  # shellcheck disable=SC2086
  env $ENVS $PY fpga/board/check_engine.py --list-check --clock-mhz 250 2>&1 | tail -1
  do_start
}

case "$1" in
  print)
    echo "TIER=$TIER BIT=$BIT JITF=$JITF LEVERS=$LEVERS EXTRA=$EXTRA"
    echo "server: env $ENVS $PY $SERVER"
    echo "recover: $PYNQ fpga/board/load_overlay.py --bit $BIT --max-mhz 240; python3 fpga/board/plclock.py set 250 --no-idle-check --apply; python3 fpga/board/plclock.py verify 250; (watchdog 250, separate); axi_qos apply io15; check_engine --list-check; start" ;;
  status) do_status ;;
  stop) do_stop ;;
  start) do_start ;;
  recover) do_recover ;;
  *) echo "usage: sh fpga/board/final_server.sh print|status|stop|start|recover   (env: TIER=A|B BIT=... JITF=...)"; exit 2 ;;
esac
