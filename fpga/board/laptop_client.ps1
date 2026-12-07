# Run the pick-and-place SmolVLA on the real SO-101 from this Windows laptop, with the policy served by the
# KR260 (docs/run-smolvla-on-kr260.md §4). Start the board side first (final configuration, handoff 2026-11-23):
#   serve_policy_fpga.py --path list --inflight 2 --schedule jit --fast-host --lazy-obs --coarse-wait --fast-pre
#     --spec-pre jit --obs-socket 8081 --switch-interval-ms 0.5 --threads 3 ...   (or deploy_smolvla.py --serve)
# Then, in PowerShell from the repo root:   .\fpga\board\laptop_client.ps1
# Arm at rest, bottle + plate placed as in robot/calibration/reference_frames. Ctrl-C stops the client (it
# does not glide the arm home). Values below are this laptop's on 2026-10-21: follower COM3, front C920 =
# OpenCV 0, wrist IMX307 = OpenCV 2 (indexes move when cameras are replugged, and the laptop's own Integrated
# Camera takes an index too: the preflight lists the indexes that open and writes one snapshot per configured
# camera to build/brief/l11/preflight/ to look at). FrontRotation 180: the C920 is mounted turned around
# relative to robot/calibration/reference_frames/front.jpg (arm base must be at the top of the frame).
#
# What runs (defaults = the best measured pipeline):
#  - policy: psamin's -12392 checkpoint on the board (-Policy overrides);
#  - tunnel: ssh -tt + a remote "sleep 86400" (an interactive session: both ends set TCP_NODELAY; a -N tunnel
#    stalls every 1.84 MB observation ~45 ms on Nagle vs delayed ACK: 66 -> 23 ms per observation, board bench
#    2026-11-23), -L ServerPort -> board 8080 (gRPC) and -L ObsPort -> board BoardObsPort (--obs-socket), cipher
#    aes128-gcm (~96 MB/s). -Ssh picks the binary; default Git's OpenSSH 10.5p1 if installed: the measured
#    23 ms pty tunnel ran with it; Windows' own OpenSSH 9.5p2 was never measured on the board link;
#  - client: build/brief/ovh/fast_client_ovh.py = LeRobot 0.6.2's robot client patched in memory only
#    (fpga/board/fast_client.py + fast_host.py): paced non-blocking observation sender (-ObsSender), compact
#    reply decoder (any server works with it; -NoFastReply turns it off), observations over the plain TCP
#    socket (-NoObsSocket: LeRobot's gRPC send; the client also falls back to gRPC if the socket drops), and
#    the live continuity line every -ContinuityEvery s (fpga/board/continuity.py: duty, stall episodes, max
#    stall ticks, tick period, queue min; CONTINUITY_RESULT at the end; JSON lines in build/brief/l11/runs/);
#  - preflight (fpga/board/client_preflight.py; -SkipPreflight skips it): the local ports are free (or
#    -ReuseTunnel), the tunnel comes up, the board's serve_policy_fpga.py flags (read over ssh), gRPC READY on
#    the server, the observation socket's handshake, the follower's COM port is present (listed, never
#    opened), the cameras open with the right size (snapshots). The real arm starts only after Enter (-Yes:
#    no prompt).
#  - -Mock: the identical client path with build/brief/jit/e2e.py's MockFollower instead of the SO-101 (NO
#    serial port, NO camera is opened): against the board (a dry run of everything but the arm) or, with
#    -NoTunnel, against a local server on 127.0.0.1:ServerPort / ObsPort (build/brief/jit/e2e.py server with
#    its stub FPGA). -MockReadMs / -MockWriteMs give the mock a fixed bus time per read / write (the real bus
#    time is unknown until measured on the arm). -RunSecs T stops T s after the warm-up (tests).
#  - -ObsCapture offgrid: the paced sender's thread captures the observation itself just before the server's
#    predicted take, with one lock around the robot's bus calls (fpga/board/offgrid_capture.py; needs the
#    --obs-capture flag in fast_client_ovh.py and -ObsSender paced). Default tick = LeRobot's tick captures.
#  - -Priority high (default): the client process runs in Windows' HIGH priority class (scheduling only), so
#    a busy laptop does not stretch the 33 ms control tick; -Priority normal = as before.
#  - the client keeps the laptop awake while it runs (-AllowSleep: not; on battery this laptop sleeps after
#    10 min without input), and this console's QuickEdit mode is off while it runs (-KeepQuickEdit: not): in a
#    classic console window a mouse text selection pauses every thread that writes to it, and the observation
#    sender thread logs every 10 s, so a forgotten selection would starve the server of observations.
#  - -SshOptions adds options to both ssh calls (e.g. "-p", "2222", "-i", "key": tests against a local sshd).
#  - -TunnelWatchdog (opt-in; build/brief/l11/RUN_ARM.md section 4b): the same ssh -tt tunnel plus keepalives
#    (-AliveInterval 2 s x -AliveCount 3), run by build/brief/l15/tunnel_watchdog.py, which starts it again
#    0.5 s after any exit (log and status: build/brief/l11/runs/tunnel_<time>.log / .json). It also passes the
#    client --must-go-rearm-s -MustGoRearmS (3; 0 = off): a chunk lost to the dropped connection must not hold
#    the arm for good (build/brief/l15 tunnel review).
#  - -ClientArgs passes extra fast_client_ovh.py / fast_client.py flags through (e.g. a new sender option).
#  - -Stock: LeRobot's own client module, unpatched (ignores the sender / reply / socket / continuity options).
param(
    [string]$Board = "ubuntu@192.168.137.35",
    [string]$Policy = "/home/ubuntu/smolvla/ckpt/smolvla-so101_medicine_bottle_pickplace-12392-native",
    [string]$Port = "COM3",
    [int]$Front = 0,
    [int]$Wrist = 2,
    [int]$FrontRotation = 180,
    [int]$MaxStep = 10,
    [string]$Py = "C:\kp\lerobot-venv\Scripts\python.exe",
    [ValidateSet("paced", "async", "stock")][string]$ObsSender = "paced",
    [ValidateSet("tick", "offgrid")][string]$ObsCapture = "tick",
    [string]$Cipher = "aes128-gcm@openssh.com",
    [string]$Ssh = "",
    [string[]]$SshOptions = @(),
    [switch]$TunnelWatchdog,
    [int]$AliveInterval = 2,
    [int]$AliveCount = 3,
    [double]$MustGoRearmS = 3,
    [int]$ServerPort = 8080,
    [int]$ObsPort = 8081,
    [int]$BoardPort = 8080,
    [int]$BoardObsPort = 8081,
    [switch]$NoObsSocket,
    [switch]$NoFastReply,
    [switch]$FastHost,
    [switch]$Stock,
    [switch]$Mock,
    [double]$MockReadMs = 0,
    [double]$MockWriteMs = 0,
    [switch]$NoTunnel,
    [switch]$ReuseTunnel,
    [double]$ContinuityEvery = 10,
    [double]$ContinuityWarm = 15,
    [string]$ContinuityJson = "",
    [double]$RunSecs = 0,
    [double]$PreflightTimeout = 20,
    [ValidateSet("normal", "above", "high")][string]$Priority = "high",
    [switch]$SkipPreflight,
    [switch]$SkipCameraCheck,
    [switch]$Yes,
    [switch]$KeepQuickEdit,
    [switch]$AllowSleep,
    [string[]]$ClientArgs = @()
)
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$task = "Pick up the medicine bottle and place it on the plate"
$cams = "{ camera1: {type: opencv, index_or_path: $Front, width: 640, height: 480, fps: 30, rotation: $FrontRotation, warmup_s: 3}, camera2: {type: opencv, index_or_path: $Wrist, width: 480, height: 640, fps: 30, rotation: 90, warmup_s: 3}}"
if ($FastHost) { Write-Host "-FastHost is the default now (the compact reply decoder is on unless -NoFastReply)" }
if ($Mock -and $Stock) { Write-Error "-Mock needs the patched client (not -Stock)"; exit 1 }
$useSocket = -not ($NoObsSocket -or $Stock)

function Get-Listeners([int[]]$ports) {
    @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $ports -contains $_.LocalPort })
}

$tunnel = $null
$wdStatus = $null  # -TunnelWatchdog only (read in the finally: never one left over from the calling session)
$sshExe = $Ssh
if (-not $sshExe) {
    $gitSsh = "C:\Program Files\Git\usr\bin\ssh.exe"
    if (Test-Path $gitSsh) { $sshExe = $gitSsh } else { $sshExe = "ssh" }
}
$localPorts = @($ServerPort)
if ($useSocket) { $localPorts += $ObsPort }
if ($NoTunnel) {
    Write-Host ("no tunnel: client -> 127.0.0.1:$ServerPort" + $(if ($useSocket) { ", observations -> 127.0.0.1:$ObsPort" } else { "" }))
} else {
    $busy = Get-Listeners $localPorts
    if ($busy.Count -gt 0 -and -not $ReuseTunnel) {
        foreach ($b in $busy) {
            $p = Get-Process -Id $b.OwningProcess -ErrorAction SilentlyContinue
            Write-Host "laptop port $($b.LocalPort) is already in use by PID $($b.OwningProcess) ($($p.ProcessName)): an old tunnel? Stop-Process -Id $($b.OwningProcess), or pass -ReuseTunnel to use it"
        }
        exit 1
    }
    if ($busy.Count -gt 0) {
        Write-Host "-ReuseTunnel: using the listeners already on laptop ports $($localPorts -join ', ')"
    } else {
        $fwd = @("-L", "$($ServerPort):127.0.0.1:$BoardPort")
        if ($useSocket) { $fwd += @("-L", "$($ObsPort):127.0.0.1:$BoardObsPort") }
        $sshArgs = @("-tt", "-c", $Cipher, "-o", "ExitOnForwardFailure=yes", "-o", "BatchMode=yes") + $SshOptions + $fwd + @($Board, "sleep 86400")
        if ($TunnelWatchdog) {
            $sshArgs = @("-tt", "-c", $Cipher, "-o", "ExitOnForwardFailure=yes", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=$AliveInterval", "-o", "ServerAliveCountMax=$AliveCount", "-o", "TCPKeepAlive=yes", "-o", "ConnectTimeout=5") + $SshOptions + $fwd + @($Board, "sleep 86400")
            $runs = Join-Path $repo "build\brief\l11\runs"
            New-Item -ItemType Directory -Force $runs | Out-Null
            $wdStamp = Get-Date -Format "yyyyMMdd_HHmmss"
            $wdLog = Join-Path $runs "tunnel_$wdStamp.log"
            $wdStatus = Join-Path $runs "tunnel_$wdStamp.json"
            $wdArgs = @((Join-Path $repo "build\brief\l15\tunnel_watchdog.py"), "--log", $wdLog, "--status", $wdStatus, "--ports", ($localPorts -join ","), "--", $sshExe) + $sshArgs
            # one argument string, each element quoted for CommandLineToArgvW (the ssh path has a space)
            $line = ($wdArgs | ForEach-Object { if ($_ -eq "" -or $_ -match '[\s"]') { '"' + (($_ -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"' } else { $_ } }) -join " "
            Write-Host "SSH tunnel ($sshExe): $($fwd -join ' ') to $Board (pty session, keepalive ${AliveInterval} s x $AliveCount) under the tunnel watchdog: ssh restarts 0.5 s after any exit; log $wdLog"
            $tunnel = Start-Process -FilePath $Py -ArgumentList $line -PassThru
        } else {
            Write-Host "SSH tunnel ($sshExe): $($fwd -join ' ') to $Board (pty session; its window closes when the client stops)"
            # l16 (board-measured): ssh stdin at EOF, not a console: 22-23 ms per observation instead of 33-35 ms
            $emptyIn = Join-Path $env:TEMP "laptop_client_ssh_stdin.txt"; [IO.File]::WriteAllBytes($emptyIn, [byte[]]@())
            $tunnel = Start-Process -FilePath $sshExe -ArgumentList $sshArgs -RedirectStandardInput $emptyIn -WindowStyle Minimized -PassThru
        }
        $t0 = Get-Date
        while (((Get-Date) - $t0).TotalSeconds -lt 15 -and -not $tunnel.HasExited -and (Get-Listeners $localPorts).Count -lt $localPorts.Count) {
            Start-Sleep -Milliseconds 250
        }
        if ($tunnel.HasExited) { Write-Error "tunnel exited (exit code $($tunnel.ExitCode)): SSH key installed (deploy --setup)? board reachable?"; exit 1 }
        if ((Get-Listeners $localPorts).Count -lt $localPorts.Count) { Write-Error "tunnel did not open laptop ports $($localPorts -join ', ') within 15 s"; Stop-Process -Id $tunnel.Id; exit 1 }
    }
}
$quickEdit = $null
if (-not $KeepQuickEdit) {
    try {
        Add-Type -Namespace FpgaLauncher -Name Con -ErrorAction Stop -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern IntPtr GetStdHandle(int h);
[DllImport("kernel32.dll")] public static extern bool GetConsoleMode(IntPtr h, out uint m);
[DllImport("kernel32.dll")] public static extern bool SetConsoleMode(IntPtr h, uint m);
'@
        $hIn = [FpgaLauncher.Con]::GetStdHandle(-10)
        [uint32]$mode = 0
        if ([FpgaLauncher.Con]::GetConsoleMode($hIn, [ref]$mode) -and ($mode -band 0x40)) {
            if ([FpgaLauncher.Con]::SetConsoleMode($hIn, [uint32](($mode - 0x40) -bor 0x80))) {
                $quickEdit = $mode
                Write-Host "console QuickEdit off while the client runs (a text selection would pause its output threads)"
            }
        }
    } catch { }
}
try {
    if (-not $SkipPreflight) {
        $pf = @((Join-Path $PSScriptRoot "client_preflight.py"), "--server", "127.0.0.1:$ServerPort", "--timeout", "$PreflightTimeout")
        if ($useSocket) { $pf += @("--obs", "127.0.0.1:$ObsPort") }
        if (-not $NoTunnel) {  # read-only on the board: the server's command line, and that -Policy exists
            $infoFile = Join-Path $env:TEMP "fpga_board_info.txt"
            # (single-quoted pieces: PowerShell must not expand the remote shell's $(...))
            $remote = 'ps -eo args | grep ''serve_policy_fp[g]a''; if [ -d ''' + $Policy + ''' ]; then echo POLICY_DIR=yes; else echo POLICY_DIR=no; fi; if command -v ss >/dev/null; then echo CLIENTS=$(ss -Htn state established ''( sport = :' + $BoardPort + ' )'' | wc -l); else echo CLIENTS=unknown; fi'
            $info = & $sshExe -o BatchMode=yes -o ConnectTimeout=5 @SshOptions $Board $remote
            @($info) | Out-File -FilePath $infoFile -Encoding ascii
            $pf += @("--board-info-file", $infoFile, "--policy", $Policy)
            if ($useSocket) { $pf += @("--board-obs-port", "$BoardObsPort") }
        }
        if (-not $Mock) {
            $pf += @("--com", $Port)
            if (-not $SkipCameraCheck) { $pf += @("--cameras", "$($Front):640x480:$FrontRotation", "$($Wrist):480x640:90") }
        }
        & $Py @pf
        if ($LASTEXITCODE -ne 0) { Write-Error "preflight failed (see the FAIL lines above); -SkipPreflight runs anyway"; exit 1 }
    }
    $entry = @("-m", "lerobot.async_inference.robot_client")
    if (-not $Stock) {
        $entry = @((Join-Path $repo "build\brief\ovh\fast_client_ovh.py"), "--obs-sender", $ObsSender)
        if ($NoFastReply) { $entry += "--no-fast-reply" }
        if ($Priority -ne "normal") { $entry += @("--priority", $Priority) }
        if (-not $AllowSleep) { $entry += "--keep-awake" }
        if ($ObsCapture -ne "tick") { $entry += @("--obs-capture", $ObsCapture) }
        if ($useSocket) { $entry += @("--obs-socket", "127.0.0.1:$ObsPort") }
        if ($useSocket -and $TunnelWatchdog) { $entry += @("--obs-socket-retry-s", "1") }  # back on the socket 1 s after a tunnel restart
        if ($TunnelWatchdog -and $MustGoRearmS -gt 0) { $entry += @("--must-go-rearm-s", "$MustGoRearmS") }  # a lost chunk must not hold the arm for good
        if ($ContinuityEvery -gt 0 -or $RunSecs -gt 0) {
            if (-not $ContinuityJson) {
                $runs = Join-Path $repo "build\brief\l11\runs"
                New-Item -ItemType Directory -Force $runs | Out-Null
                $ContinuityJson = Join-Path $runs ("continuity_{0}{1}.jsonl" -f (Get-Date -Format "yyyyMMdd_HHmmss"), $(if ($Mock) { "_mock" } else { "" }))
            }
            $entry += @("--continuity-log-s", "$ContinuityEvery", "--continuity-warm-s", "$ContinuityWarm", "--continuity-json", $ContinuityJson)
            if ($RunSecs -gt 0) { $entry += @("--run-secs", "$RunSecs") }
        }
        if ($Mock) { $entry += @("--mock-follower", "--mock-read-ms", "$MockReadMs", "--mock-write-ms", "$MockWriteMs") }
        $entry += $ClientArgs
        Write-Host ("robot client: fast_client_ovh.py, observation sender $ObsSender (capture $ObsCapture), compact reply decoder $(-not $NoFastReply), priority $Priority," +
            " observation socket $(if ($useSocket) { "127.0.0.1:$ObsPort" } else { 'off (gRPC)' }), continuity line every $ContinuityEvery s" +
            $(if ($Mock) { ", MOCK follower (no serial port, no camera)" } else { ", follower $Port" }) + ", policy $Policy")
        if ($ContinuityJson) { Write-Host "continuity JSON lines: $ContinuityJson" }
    }
    if (-not $Mock -and -not $Yes) {
        Read-Host "REAL ARM: arm at rest, bottle + plate placed, snapshots checked? Enter starts the robot client (Ctrl-C aborts)" | Out-Null
    }
    & $Py @entry `
        --server_address=127.0.0.1:$ServerPort --robot.type=so101_follower --robot.port=$Port --robot.id=my_follower `
        --robot.cameras="$cams" --robot.max_relative_target=$MaxStep --task="$task" `
        --policy_type=smolvla --pretrained_name_or_path=$Policy --policy_device=cpu `
        --actions_per_chunk=50 --chunk_size_threshold=0.5 --aggregate_fn_name=weighted_average --fps=30
    $code = $LASTEXITCODE
} finally {
    if ($tunnel -ne $null -and -not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id }
    if ($wdStatus) {  # -TunnelWatchdog: its job object ends its ssh with it; make sure, and report the restarts
        $s = $null
        try { $s = Get-Content $wdStatus -Raw -ErrorAction Stop | ConvertFrom-Json } catch { }
        if ($s) {
            Write-Host "tunnel watchdog: $($s.starts) ssh start(s), $($s.restarts) restart(s); log $wdLog"
            if ($s.ssh_pid) {
                $t0 = Get-Date
                while (((Get-Date) - $t0).TotalSeconds -lt 3 -and (Get-Process -Id $s.ssh_pid -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -eq "ssh" })) { Start-Sleep -Milliseconds 200 }
                Get-Process -Id $s.ssh_pid -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -eq "ssh" } | Stop-Process -ErrorAction SilentlyContinue
            }
        }
    }
    if ($quickEdit -ne $null) { [FpgaLauncher.Con]::SetConsoleMode([FpgaLauncher.Con]::GetStdHandle(-10), $quickEdit) | Out-Null }
}
exit $code
