#!/usr/bin/env bash
# ONBOARD version, one command ON THE KR260 (follower serial adapter + both cameras plugged into the board).
# From the laptop: ssh -t ubuntu@192.168.137.35, then
#     cd /home/ubuntu/smolvla && fpga/board/run_onboard.sh [options] [onboard_client.py options]
#
#  1. policy server: a running serve_policy_fpga.py (not a --selftest) is used as it is. None running:
#     --start-server starts it (sudo: the XRT engine runs as root; sudo asks for the ubuntu password) with the
#     final flags (SERVER_FLAGS below; --server-flags replaces them, --server-extra appends), else the script stops
#     and says how to start it;
#  2. preflight (--skip-preflight skips it; read-only, nothing moves): no FPGA test (selftest / soak / probe /
#     sweep / fload / e2e) running, the PL clock watchdog, temperatures and board power, client_preflight.py
#     (gRPC READY, observation socket handshake, server flags, policy directory, no other client connected);
#     real arm only: onboard_devices.py (the follower's adapter + both cameras found) and a --stream-secs (5) s
#     stream of BOTH cameras at once with snapshots in logs/onboard_preflight/ (cameras only, never the serial port);
#  3. fpga/board/onboard_client.py (the arm starts only after its Enter prompt; --yes skips it), output also in
#     logs/onboard_client_<time>.log; the last two lines are ONBOARD_STATS and CONTINUITY_RESULT.
#
# Options (all others go to onboard_client.py, e.g. --cpus 0 --camera-load mjpg --run-secs 120 --shadow):
#   --mock                 MockFollower run: no serial port, no camera is opened (onboard_client.py --mock)
#   --start-server         start the policy server if none runs     --stop-server: stop it at the end if WE started it
#   --server-flags "..."   replace SERVER_FLAGS                     --server-extra "...": append (e.g. "--cpu-split 1-3/0")
#   --skip-preflight       --stream-secs N (0: no camera stream test)   --force: run even if an FPGA test is running
#   --dry-run              checks + onboard_client.py --dry-run only: never starts the server, streams, or connects
#   --port/--front/--wrist/--fourcc/--policy/--server/--obs-socket: as onboard_client.py (the preflight uses them too)
#   --final                add the client flags measured continuous on the board (FINAL_ARGS below): use this for runs
#   --detach               after the checks, start the client DETACHED from this terminal (its own session, no controlling
#                          terminal): the ssh session / the laptop can then be closed or unplugged and the run goes on.
#                          The real arm asks for YES here first (the client then runs with --yes). PID + log in
#                          logs/onboard_client.pid. Stop it with:  fpga/board/run_onboard.sh --stop   (or the arm's power)
#   --stop                 stop a detached client cleanly (SIGTERM: it ends at the end of the tick and disconnects,
#                          torque off unless --robot.disable_torque_on_disconnect=false was given), wait for it and
#                          print its result line
#   --status / --watch     is a detached client running + its last continuity line / follow its continuity lines (Ctrl-C
#                          here only ends the watching)
# Ctrl-C: during the checks it ends the script; during the run it goes to the client, which stops the arm at the
# end of the tick and disconnects (torque off); the script then prints the result lines. It never stops the
# server unless --stop-server (and only one it started).
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO" || exit 2
PY=${PY:-/home/ubuntu/lerobot-venv/bin/python}
export HF_HOME=${HF_HOME:-/home/ubuntu/smolvla/hfcache} HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
POLICY=/home/ubuntu/smolvla/ckpt/smolvla-so101_medicine_bottle_pickplace-12392-native
SERVER=127.0.0.1:8080
OBS=127.0.0.1:8081
# build/brief/l11/RUN_ARM.md R6 (the validated final configuration)
SERVER_FLAGS="--engine xrt --path list --threads 3 --arenas 2 --inflight 2 --clock-mhz 0 --schedule jit --fast-host --lazy-obs --coarse-wait --fast-pre --spec-pre jit --obs-socket 8081 --switch-interval-ms 0.5 --jit-fpga-s 0.842 --port 8080"
SERVER_EXTRA=""
MOCK=0 START=0 STOP=0 SKIP=0 FORCE=0 DRY=0 STREAM=5
DETACH=0 ACTION=""
PIDF=logs/onboard_client.pid
# --final: the client flags measured continuous on the board (build/brief/l19/board_log.md, queues F/G, 2026-11-24:
# duty 1.000, D 1.590 s with emulated MJPG cameras): camera frames are dequeued always but decoded only in a short
# window around each capture (gated; no queue-low unlock; gate closes 3 ms after the capture), observations captured
# off the tick grid, handed to the server through shared memory (the server must run with --obs-shm 8082:
# fpga/board/final_server.sh starts it so), one background observation a second, camera threads on core 0,
# client guards. YUYV cameras: add  --camera-decode ondemand --offgrid-burst 1  (measured duty 1.000, D 1.604 s).
FINAL_ARGS=(--guard --gc-freeze --camera-decode gated --camera-queue-low -1 --camera-gate-post-ms 3 --obs-capture offgrid --obs-handoff shm --obs-background-hz 1 --camera-cpus 0)
PORT=auto FRONT=auto WRIST=auto FOURCC=auto
CARGS=()
need() { [ $# -ge 2 ] || { echo "run_onboard: $1 needs a value"; exit 2; }; }
while [ $# -gt 0 ]; do
    case "$1" in
        --mock) MOCK=1; CARGS+=("$1") ;;
        --start-server) START=1 ;;
        --stop-server) STOP=1 ;;
        --server-flags) need "$@"; SERVER_FLAGS=$2; shift ;;
        --server-extra) need "$@"; SERVER_EXTRA=$2; shift ;;
        --skip-preflight) SKIP=1 ;;
        --stream-secs) need "$@"; STREAM=$2; shift ;;
        --force) FORCE=1 ;;
        --dry-run) DRY=1; CARGS+=("$1") ;;
        --detach) DETACH=1 ;;
        --final) CARGS+=("${FINAL_ARGS[@]}") ;;
        --stop|--status|--watch) ACTION=${1#--} ;;
        --port|--front|--wrist|--fourcc|--policy|--server|--obs-socket)
            need "$@"
            case "$1" in
                --port) PORT=$2 ;; --front) FRONT=$2 ;; --wrist) WRIST=$2 ;; --fourcc) FOURCC=$2 ;;
                --policy) POLICY=$2 ;; --server) SERVER=$2 ;; --obs-socket) OBS=$2 ;;
            esac
            CARGS+=("$1" "$2"); shift ;;
        -h|--help) sed -n '2,/^set -u/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        *) CARGS+=("$1") ;;
    esac
    shift
done
SPORT=${SERVER##*:}
OPORT=${OBS##*:}
TS=$(date +%Y%m%d_%H%M%S)
mkdir -p logs

# ---- detached client: --stop / --status / --watch (no checks, nothing started)
detached_pid() {  # the PID in $PIDF if that process is still our onboard client
    [ -f "$PIDF" ] || return 1
    local p; p=$(sed -n 1p "$PIDF")
    [ -n "$p" ] && [ -r "/proc/$p/cmdline" ] && tr '\0' ' ' < "/proc/$p/cmdline" | grep -q 'onboard_client\.py' && echo "$p"
}
detached_log() { [ -f "$PIDF" ] && sed -n 2p "$PIDF"; }
if [ -n "$ACTION" ]; then
    DP=$(detached_pid); DL=$(detached_log)
    case "$ACTION" in
        status)
            if [ -n "$DP" ]; then echo "run_onboard: detached client RUNNING, PID $DP, log $DL"; else echo "run_onboard: no detached client is running${DL:+ (last log $DL)}"; fi
            [ -n "$DL" ] && [ -f "$DL" ] && grep -a -E 'CONTINUITY' "$DL" | tail -1 | cut -c1-300
            [ -n "$DP" ]; exit $? ;;
        watch)
            [ -n "$DL" ] && [ -f "$DL" ] || { echo "run_onboard: no detached client log"; exit 2; }
            echo "run_onboard: following $DL (Ctrl-C ends the watching only; stop the run with --stop)"
            exec tail -n 5 -F "$DL" ;;
        stop)
            [ -n "$DP" ] || { echo "run_onboard: no detached client is running${DL:+ (last log $DL)}"; exit 0; }
            echo "run_onboard: stopping the detached client PID $DP (it ends at the end of the tick and disconnects)"
            kill -TERM "$DP"
            for _ in $(seq 1 40); do [ -d "/proc/$DP" ] || break; sleep 0.5; done
            if [ -d "/proc/$DP" ]; then echo "run_onboard: PID $DP is STILL RUNNING after 20 s: run --stop again, or 'kill -TERM $DP' twice more to force it; the arm's power is the emergency stop"; exit 1; fi
            echo "run_onboard: client stopped"
            [ -f "$DL" ] && grep -a '^CONTINUITY_RESULT' "$DL" | tail -1 | cut -c1-400 | sed 's/^/run_onboard: result: /'
            exit 0 ;;
    esac
fi
if [ $DETACH = 1 ] && [ -n "$(detached_pid)" ]; then
    echo "run_onboard: a detached client is already running (PID $(detached_pid)): --stop it first"; exit 2
fi
trap 'echo; echo "run_onboard: interrupted (nothing was started on the arm)"; exit 130' INT

server_pid() {  # the policy server (not a selftest) of the LeRobot venv
    ps -eo pid,args | awk '$2 ~ /python/ && /serve_policy_fpga|serve_guarded|serve_levers/ && !/--selftest/ && !/awk/ {print $1; exit}'
}
fpga_tests() {
    ps -eo pid,args | grep -E '(serve_policy_fpga|serve_levers)\.py.*--selftest|soak_list\.py|probe_l9\.py|sweep_[a-z]+\.py|fload(_cams)?\.py|jit/e2e\.py|cam_load\.py|check_engine\.py' | grep -v grep
}
sensors() {
    t=""
    for f in /sys/class/hwmon/hwmon*/temp*_input; do [ -r "$f" ] && t="$t $(( $(cat "$f") / 1000 ))"; done
    p=""
    for f in /sys/class/hwmon/hwmon*/power*_input; do [ -r "$f" ] && p="$p $(awk '{printf "%.1f", $1 / 1e6}' "$f")"; done
    echo "temps C:${t:- unknown}, board power W:${p:- unknown}, load $(cut -d' ' -f1-3 /proc/loadavg)"
}

# ---- 1. no FPGA test may run alongside (it would be disturbed, and it would disturb this run)
T=$(fpga_tests)
if [ -n "$T" ]; then
    echo "run_onboard: an FPGA test / benchmark is running on the board:"
    echo "$T" | sed 's/^/    /'
    if [ $FORCE = 1 ]; then echo "run_onboard: --force: going on anyway"; else echo "run_onboard: wait for it to end (or --force)"; exit 2; fi
fi
echo "run_onboard: $(sensors)"

# ---- 2. the policy server
STARTED=""
SPID=$(server_pid)
if [ -n "$SPID" ]; then
    echo "run_onboard: policy server running: PID $SPID: $(ps -o args= -p "$SPID" | cut -c1-400)"
elif [ $DRY = 1 ]; then
    echo "run_onboard: (dry run) no policy server running; --start-server would run: serve_policy_fpga.py $SERVER_FLAGS $SERVER_EXTRA"
elif [ $START = 1 ]; then
    if [ "$(cat /sys/class/fpga_manager/fpga0/state 2>/dev/null)" != operating ]; then
        echo "run_onboard: the PL is not configured (fpga_manager state: $(cat /sys/class/fpga_manager/fpga0/state 2>/dev/null || echo unknown)): load the overlay first (RUN_ARM.md R2-R5)"
        exit 2
    fi
    ps -eo args | grep -q '[p]lclock.py watchdog' || echo "run_onboard: WARNING: no PL clock watchdog is running (RUN_ARM.md R3 + R4)"
    SLOG=logs/policy_server_onboard_$TS.log
    echo "run_onboard: starting the policy server (sudo; log $SLOG): serve_policy_fpga.py $SERVER_FLAGS $SERVER_EXTRA"
    sudo -v || { echo "run_onboard: sudo failed: start the server from a root shell (RUN_ARM.md R6)"; exit 2; }
    # shellcheck disable=SC2086
    sudo setsid nohup sh -c "cd '$REPO' && exec env HF_HOME='$HF_HOME' HF_HUB_OFFLINE=1 '$PY' fpga/board/serve_policy_fpga.py $SERVER_FLAGS $SERVER_EXTRA" > "$SLOG" 2>&1 < /dev/null &
    for _ in $(seq 1 120); do
        grep -aq 'PolicyServer started' "$SLOG" 2>/dev/null && break
        if grep -aq 'Traceback' "$SLOG" 2>/dev/null; then echo "run_onboard: the server failed:"; tail -20 "$SLOG"; exit 2; fi
        sleep 1
    done
    grep -aq 'PolicyServer started' "$SLOG" || { echo "run_onboard: the server did not start within 120 s:"; tail -20 "$SLOG"; exit 2; }
    SPID=$(server_pid)
    STARTED=$SPID
    echo "run_onboard: policy server up: PID $SPID (it loads the policy when the client connects: 2.5-4 min)"
else
    echo "run_onboard: no policy server is running. Start the FINAL server (RUN_ARM_ONBOARD.md section 3), in a root shell:"
    echo "    sh fpga/board/final_server.sh start      (after a reboot: ... final_server.sh recover)"
    echo "  (--start-server here starts an older, slower server set-up: not the one --final was measured with)"
    exit 2
fi

# ---- 3. preflight (read-only)
if [ $SKIP = 0 ]; then
    INFO=$(mktemp)
    {
        ps -eo args | grep -E 'serve_policy_fp[g]a|serve_guarde[d]|serve_leve[r]s' | grep -v -- --selftest
        if [ -d "$POLICY" ] || [ "$POLICY" = stub ]; then echo POLICY_DIR=yes; else echo POLICY_DIR=no; fi
        echo "CLIENTS=$(ss -Htn state established "( sport = :$SPORT )" | wc -l)"
    } > "$INFO"
    PF=(fpga/board/client_preflight.py --server "$SERVER" --timeout 20 --board-info-file "$INFO" --policy "$POLICY")
    [ "$OBS" != off ] && PF+=(--obs "$OBS" --board-obs-port "$OPORT")
    if [ $DRY = 1 ] && [ -z "$SPID" ]; then
        echo "run_onboard: (dry run) no server: client_preflight.py skipped"
    elif ! "$PY" "${PF[@]}"; then
        rm -f "$INFO"; echo "run_onboard: preflight FAILED (the FAIL lines above); --skip-preflight runs anyway"; exit 2
    fi
    rm -f "$INFO"
    if [ $MOCK = 0 ] && systemctl is-active --quiet ModemManager 2>/dev/null \
        && ! grep -qs 'ID_MM_DEVICE_IGNORE' /etc/udev/rules.d/99-so101-modemmanager-ignore.rules; then
        P=""
        for f in /sys/class/tty/ttyACM*/device/bInterfaceProtocol; do [ -r "$f" ] && P="$P $(basename "$(dirname "$(dirname "$f")")")=$(cat "$f")"; done
        echo "run_onboard: WARNING: ModemManager is running. It may probe a newly plugged CDC-ACM adapter (AT commands,"
        echo "    the port held for some seconds after plug-in; ACM interface protocol 01-06 = 'AT' is what it probes:${P:- no ttyACM})."
        echo "    Plug the follower's adapter in >= 30 s before the run, or, once (root, survives reboots):"
        echo "    echo 'ATTRS{idVendor}==\"1a86\", ATTRS{idProduct}==\"55d3\", ENV{ID_MM_DEVICE_IGNORE}=\"1\"' | sudo tee /etc/udev/rules.d/99-so101-modemmanager-ignore.rules && sudo udevadm control --reload-rules"
        echo "    (then replug the adapter), or until the next reboot: sudo systemctl stop ModemManager"
    fi
    if [ $MOCK = 0 ]; then
        DV=(fpga/board/onboard_devices.py --json "logs/onboard_devices_$TS.json")
        case "$FOURCC" in auto|YUYV|MJPG|none) DV+=(--fourcc "$FOURCC") ;; *) echo "run_onboard: per-camera --fourcc $FOURCC: the stream test uses auto" ;; esac
        [[ "$FRONT" =~ ^[0-9]+$ ]] && DV+=(--front "$FRONT")
        [[ "$WRIST" =~ ^[0-9]+$ ]] && DV+=(--wrist "$WRIST")
        if [ $DRY = 0 ] && [ "$STREAM" != 0 ]; then DV+=(--stream-test "$STREAM" --snap-dir logs/onboard_preflight); fi
        echo "run_onboard: devices: ${DV[*]}"
        "$PY" "${DV[@]}"
        rc=$?
        if [ $rc != 0 ] && [ $DRY = 0 ]; then
            echo "run_onboard: device check FAILED (exit $rc): see the lines above (follower adapter, cameras, stream FAIL/WARN); --skip-preflight runs anyway"
            exit 2
        fi
        [ $DRY = 0 ] && [ "$STREAM" != 0 ] && echo "run_onboard: camera snapshots: $REPO/logs/onboard_preflight/camera{1,2}.jpg  (laptop: scp ubuntu@192.168.137.35:$REPO/logs/onboard_preflight/*.jpg .)"
    fi
fi

# ---- 4. the client
LOG=logs/onboard_client_$TS$([ $MOCK = 1 ] && echo _mock).log
if [ $DETACH = 1 ] && [ $DRY = 0 ]; then
    if [ $MOCK = 0 ]; then
        case " ${CARGS[*]-} " in *" --yes "*) ;; *)
            echo "run_onboard: --detach starts the REAL ARM without a further prompt and keeps it running after this terminal closes."
            echo "             Stop: fpga/board/run_onboard.sh --stop   (emergency: the arm's power)"
            read -r -p "Type YES to start: " ANS
            [ "$ANS" = YES ] || { echo "run_onboard: not started"; exit 130; }
            CARGS+=(--yes) ;;
        esac
    fi
    echo "run_onboard: client (DETACHED): onboard_client.py ${CARGS[*]-}   (log $LOG)"
    trap '' INT  # the client is being started: no Ctrl-C exit before its PID file exists
    setsid nohup "$PY" -u fpga/board/onboard_client.py "${CARGS[@]}" > "$LOG" 2>&1 < /dev/null &
    DPID=$!
    printf '%s\n%s\n' "$DPID" "$LOG" > "$PIDF"
    # from here on Ctrl-C ends only this wait: the client has its own session and goes on
    trap 'echo; echo "run_onboard: Ctrl-C ended only this wait: the DETACHED client PID $DPID KEEPS RUNNING. Stop it: fpga/board/run_onboard.sh --stop   (emergency: the arm power)"; exit 130' INT
    echo "run_onboard: waiting until the client has connected the robot (about 30-40 s, at most 120 s): keep this terminal open"
    UP=0
    for _ in $(seq 1 120); do
        if grep -aq 'Robot connected and ready' "$LOG" 2>/dev/null; then UP=1; break; fi
        [ -d "/proc/$DPID" ] || break
        sleep 1
    done
    if [ ! -d "/proc/$DPID" ]; then echo "run_onboard: the client ENDED during its start (nothing is running): see $LOG"; tail -5 "$LOG" | cut -c1-400; exit 1; fi
    if [ $UP = 1 ]; then
        echo "run_onboard: started, PID $DPID, robot connected. Check --status once (first CONTINUITY line), then this terminal / the laptop can be closed; the run continues on the board."
    else
        echo "run_onboard: WARNING: PID $DPID is running but has NOT connected the robot after 120 s: look with --watch before closing this terminal"
    fi
    echo "             watch:  fpga/board/run_onboard.sh --watch      status: fpga/board/run_onboard.sh --status"
    echo "             stop:   fpga/board/run_onboard.sh --stop       (never log in more than needed during a run: each new login can delay a chunk)"
    exit 0
fi
echo "run_onboard: client: onboard_client.py ${CARGS[*]-}   (log $LOG)"
trap 'echo "run_onboard: Ctrl-C went to the client: it stops at the end of the tick and disconnects (wait for CONTINUITY_RESULT)"' INT
"$PY" -u fpga/board/onboard_client.py "${CARGS[@]}" 2>&1 | tee -i "$LOG"
RC=${PIPESTATUS[0]}
trap - INT
echo "run_onboard: client exit $RC; $(sensors)"
grep -a '^CONTINUITY_RESULT' "$LOG" | tail -1 | cut -c1-400 | sed 's/^/run_onboard: result: /'
if [ $STOP = 1 ] && [ -n "$STARTED" ]; then
    echo "run_onboard: --stop-server: stopping the policy server PID $STARTED"
    sudo kill "$STARTED"
elif [ -n "$STARTED" ]; then
    echo "run_onboard: the policy server PID $STARTED keeps running (stop it when done: sudo kill $STARTED)"
fi
exit "$RC"
