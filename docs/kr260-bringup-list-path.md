# KR260 bring-up: the command-list bitstream (`--path list`)

This is the first time the command-list `float_top` runs on silicon. The risks are a hang (no `ap_done`), AXI
errors, a wrong PL clock, and the round-2 engine's static state. Part A is for the human at the board and the
laptop. Part B is for the operator (the agent), who works only from the laptop. **The human runs the arm. The
agent never moves it.**

Board facts: KR260, Ubuntu 22.04 + PYNQ 3.0.1, user `ubuntu`, reached through Windows Internet Connection
Sharing, last seen at `192.168.137.35` ([SETUP.md §6](../SETUP.md)). Jupyter (root) runs on port 9090 and is
what `deploy_smolvla.py` uses.

---

## A. Human checklist

### A1. Unpack and cable (board unpowered)

1. Put the board on a flat, non-metal surface with free air around the fan. The K26 module's fan must not
   be blocked: the FPGA will run at full load.
2. Plug the Ethernet cable into the same RJ45 port as before (SETUP.md: **J10D**). Plug the other end into the
   laptop's Ethernet port (or its USB-Ethernet adapter).
3. Optional, but useful if SSH never comes up: connect the micro-USB serial console to the laptop
   (115200 8N1).
4. Leave the SO-101 arm powered off and at rest. Nothing in parts A–B before the arm step needs it.
5. Connect the 12 V supply last. The board boots on power. Check that the fan spins and the LEDs light up.
   Booting takes about 1–2 minutes (estimate, not measured).

### A2. Windows network sharing (laptop)

1. Press Win+R, type `ncpa.cpl`, Enter.
2. Right-click the adapter that has the Internet connection (Wi-Fi), then Properties > Sharing.
3. Tick "Allow other network users to connect through this computer's Internet connection".
4. Under "Home networking connection", choose the Ethernet adapter that the board is plugged into. Click OK.
5. Check in PowerShell: `ipconfig` should show `192.168.137.1` on that Ethernet adapter.
6. If sharing was already on but the board gets no address: untick it, OK, tick it again, OK. Then
   power-cycle the board.

### A3. Find the board and check SSH (PowerShell)

```powershell
arp -a -N 192.168.137.1                     # a 192.168.137.x "dynamic" entry = the board (was .35)
ping -n 3 192.168.137.35
ssh ubuntu@192.168.137.35 "hostname; uptime; free -m; grep -i cma /proc/meminfo; ls -d ~/smolvla ~/lerobot-venv/bin/python; cat /sys/class/fpga_manager/fpga0/state"
curl.exe -s -o NUL -w "jupyter %{http_code}`n" http://192.168.137.35:9090/login
```

If the address is not `.35`, use the one `arp` shows everywhere below. For the operator, also set
`$env:BOARD_JUPYTER = "<address>:9090"`, and pass `-Board ubuntu@<address>` to the laptop client.

### A4. What to send the operator

- The output of the four commands in A3 (paste everything).
- The board address, if it is not `.35`.
- Whether the fan spins.
- Whether the arm is powered off and at rest.

Then wait. The operator will tell you when the policy server is up and the arm step (A5) can start.

### A5. Arm step (only after the operator says the selftest PASSED and the server is up)

Arm at rest. Bottle and plate placed as in `robot/calibration/reference_frames`. Check the camera indexes with
`lerobot-find-cameras opencv` (they move when cameras are replugged). Then, from the repo root:

```powershell
.\fpga\board\laptop_client.ps1 -Policy /home/ubuntu/smolvla/ckpt/smolvla-so101_medicine_bottle_pickplace-12392-native -Front 0 -Wrist 2
```

The `-Policy` path is required: the script's default is the old -9604 checkpoint. Ctrl-C stops the client;
it does not glide the arm home. Watch the arm the whole time. Stop if it moves unexpectedly, or if the board
gets hot (the operator watches the temperatures, see B6).

---

## B. Operator checklist (from the laptop, repo root, `C:/kp/lerobot-venv/Scripts/python.exe` = `py`)

### B0. Before touching the board

- Have the bitstream `.bit` with its `.hwh` beside it (same base name), and the Vivado timing report with
  **WNS >= 0** at the clock you will run. The file names of the round-2 builds are unknown until the
  builds finish: `<bit>` below stands for one of them.
- Pick the clock. PL0 comes from the IOPLL at 1500 MHz. The divider steps are 300 (/5), 250 (/6),
  214.29 (/7) and 187.5 (/8). Run the highest step at or below the closed Fmax, never above it.
  - **LEAN** at 250 (T ≈ 0.766 s; it needs ≥ ~234 MHz to be continuous). If it closes only between 214.29 and
    250, the next step down is 214.29, where LEAN gives T ≈ 0.766 × 250 / 214.29 ≈ 0.89 s. That is not
    continuous, so use the backup.
  - **FUSED backup** (`-DFSTREAM_FUSE=1`) at **214.29** (target T ≤ 0.82 s). The runtime has
    `ListRuntime(variant="fused")`, but `deploy_smolvla.py --help` has no `--variant` yet (checked
    2026-11-22). Until it does, a FUSED bitstream cannot be deployed by the commands below. Its start-up
    variant probe refuses a LEAN list. Tell the human/integrator.
  - The block design's default PL clock is **300 MHz**: always pass `--clock-mhz`.
- If `build/brief/board_kit_proposed.diff` is not applied yet, `deploy_smolvla.py` does not push
  `diag_list.py`. Copy it by hand after the first push (B2):
  `scp fpga/board/diag_list.py fpga/board/test_diag_list.py ubuntu@192.168.137.35:/home/ubuntu/smolvla/fpga/board/`

### B1. Board state

- SSH works and `~/lerobot-venv/bin/python` exists (A3). If the venv is missing, run
  `py fpga/board/deploy_smolvla.py --setup` (offline kit in `build/board_py312`, about an hour or more).
- Remove stale replay batches. -9604's frames have the same names and sizes as -12392's, and the deploy
  skips files that are already there:
  `py fpga/board/jb.py run "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('/root/jupyter_notebooks/smolvla/batches', '/home/ubuntu/smolvla/batches')]; print('ok')"`

### B2. Deploy, engine check, selftest (no serving yet)

```sh
py fpga/board/deploy_smolvla.py --path list --bit <bit> --clock-mhz 250 \
  --model build/ckpt/smolvla-12392/smolvla-so101_medicine_bottle_pickplace-12392-native \
  --batches build/ckpt/smolvla-12392/batches-12392 --inflight 2
```

(For the fallback clock, use `--clock-mhz 214.29`; the read-back is 214.286.) The command runs these steps:

1. Push to `/root/jupyter_notebooks/smolvla`, mirrored to `/home/ubuntu/smolvla`.
2. Quiet the board: stop the desktop and the updaters.
3. `load_overlay.py --bit <name> --clock-mhz C` (PYNQ, root). The log line shows the PL clock read back.
4. `check_engine.py --list-check --clock-mhz C`. This checks the clock read-back (±0.5 %) and runs the probe
   (a per-call bitstream answers `ap_return 1` and is refused). Then one known list (QUANT_X + GEMM +
   LayerNorm + END) runs, and every output byte must equal the golden executor.
5. `serve_policy_fpga.py --path list --selftest`. Each -12392 frame against PyTorch: **PASS if
   max |chunk − ref| < 0.05**. Two in flight must be bit-equal to one at a time. Results go to
   `build/deploy/<name>/board_selftest.json`.

Logs on the board: `/home/ubuntu/smolvla/logs/` (`load_overlay.log`, `check_engine_list.log`,
`selftest.log`). Record `seconds_per_chunk` and `fpga_seconds` per frame. The goal is chunk time T ≤ ~0.82 s.

### B3. If something fails: diagnose (on the board)

Every diag command below runs from an SSH shell on the board, after defining `d` once:

```sh
cd /home/ubuntu/smolvla
d() { sudo bash -c "source /etc/profile.d/pynq_venv.sh; cd /home/ubuntu/smolvla; HF_HOME=/home/ubuntu/smolvla/hfcache HF_HUB_OFFLINE=1 /home/ubuntu/lerobot-venv/bin/python fpga/board/diag_list.py $*"; }
d show --expect-mhz 250 --overlay-loaded   # registers, ap_return, status block, stop record, clock, temps
```

(`--overlay-loaded` confirms that you ran `load_overlay.py` this boot. Without it, and without PYNQ state or
the `/run` marker from the proposed patch naming a `float*.bit`, the tool refuses to touch `0xA000_0000`. With
no float_top behind that address, a read can hang the CPU. `show` does not read `AP_CTRL` while a server,
selftest or check runs, because reading it clears `ap_done`. Use `--read-ctrl` only when that process has
already timed out.)

| `show` says | Meaning | Do |
|---|---|---|
| `ap_return 0x1`, probe "per-call" | the wrong bitstream (per-call float_top) | load the list-mode `.bit` |
| `pl_clock.ok: false` / "ABOVE" | the clock is not what timing closed at | reload with the right `--clock-mhz` |
| `stop.state: busy` | a start never ended (hang); `start_index` = where that start began | B4 |
| `MODE_ERROR` + `mode_error` + `record` | the IP's `validate_hw` refused record `index`; `record.host_validate` is the host's verdict on the same bytes | if host says OK and the IP does not: a `validate_hw` / decode bug in hardware; send the record |
| `BAD_CHECK` / `BAD_MAGIC` / `BAD_VERSION` | the record bytes the IP fetched are wrong (cache flush, address, or io read path) | compare with the built list; check the flush before start |
| `END` but check outputs differ | a datapath / timing fault; the check's `outputs` say which (xq = quantizer, y = GEMM, z = norm) | rerun at 214.29: if it passes there, it is timing |
| `status_note` "stale" | the status block was not written / not seen | ymem write path or missing invalidate |

The status block's `cycles` is this start's PL cycle count (`ms_at_clock` converts it). `starts` counts the
starts since configuration: a reload sets it back to 0.

### B4. After a hang, a reset or a timeout: reload, throwaway, locate

The round-2 GEMM unit keeps its operand delay lines in static registers. An `ap_rst` in the middle of a call
corrupts the **first block of the next call**. So after any reset, reload or timeout, run one small known
list and discard its outputs before anything whose bits matter:

```sh
sudo pkill -f '[s]erve_policy_fpga.py'     # stop whoever drove the IP
sudo bash -c "source /etc/profile.d/pynq_venv.sh; cd /home/ubuntu/smolvla; python3 fpga/board/load_overlay.py --bit <name>.bit --clock-mhz 250"
d throwaway --overlay-loaded     # QUANT_X + GEMM (N = 1) + NORM + END, outputs discarded
d recover --expect-mhz 250 --overlay-loaded   # throwaway, then the list engine check (bit-exact)
d locate-check --overlay-loaded  # step mode on the 4-record list (does step mode work on silicon?)
d locate-chunk --model ckpt/smolvla-so101_medicine_bottle_pickplace-12392-native --batches batches --clock-mhz 250 --overlay-loaded
```

`locate-chunk` loads the policy as the selftest does. It runs the throwaway and then replays frame 0's chunk
**one record per start** (step mode, 2 s per record). It reports one of two outcomes:

- `HANG LOCATED`: the index, opcode, tag, slots and params of the record that never finishes, plus its builder
  note. The IP is then busy again: reload the overlay before anything else.
- No hang: the per-record cycle profile (the slowest records, cycles per opcode) and
  **step-mode chunk == free-running chunk bit for bit**.

Whether the other units (row unit, softmax) keep static state like the GEMM unit is unknown. The throwaway
also runs QUANT_X and NORM. With the proposed patch applied, `cmdlist.py` runs the throwaway itself: at every
start-up after the probe, inside `list_engine_check` after the probe, and before the first chunk after a
timeout (it refuses with "reload the overlay" while the IP is still busy).

### B5. Serve (the human then runs A5)

```sh
py fpga/board/deploy_smolvla.py --path list --bit <bit> --clock-mhz 250 \
  --model build/ckpt/smolvla-12392/smolvla-so101_medicine_bottle_pickplace-12392-native \
  --batches build/ckpt/smolvla-12392/batches-12392 --inflight 2 --skip-push --skip-selftest --serve
```

This reloads the overlay (fresh), reruns the list check, and leaves `serve_policy_fpga.py --path list
--inflight 2 --clock-mhz 250 --port 8080` running on the board's 127.0.0.1. The log is
`/home/ubuntu/smolvla/logs/policy_server.log`. When it says SERVING, tell the human to start A5. The agent
does not start `laptop_client.ps1`.

To stop: `ssh ubuntu@192.168.137.35 "sudo pkill -f '[s]erve_policy_fpga.py'"`.

### B6. While it runs

- Temperatures and the clock: `d show --overlay-loaded` prints `temperatures_c` (AMS; "unknown"
  when the IIO device is not found) and the PL clock. It skips `AP_CTRL` while the server runs.
  `sudo xmutil platformstats` may also exist on this image (unknown). Stop if temperatures climb steadily
  (safe limit: see the K26 data sheet; not recorded in this repo).
- A chunk that fails raises in the server log (`list stopped: ...` or `no ap_done after 30 s`). Then do B3,
  then B4.

### Unknowns (not guessed)

- The round-2 bitstream names, their closed Fmax, and whether 250 MHz closes.
- Whether `/dev/mem` may read CMA RAM on this kernel (`CONFIG_STRICT_DEVMEM`). If not, `show` decodes the
  registers only, and the status block / record are read in-process (`locate-chunk`, or the runtime's own
  error message).
- Whether reloading the overlay while another process still holds XRT buffers is safe. Stop that process
  first (B4).
- The path of PYNQ 3.0.1's state file. `diag_list.py` globs
  `/usr/local/share/pynq-venv/lib/python3*/site-packages/pynq/pl_server/*.json`.
- The boot time, the exact KR260 port names beyond J10D, and the board's safe temperature limit.
