# robotfpga

A vision-language-action robot policy ([SmolVLA](https://huggingface.co/lerobot/smolvla_base), ~450M parameters,
fine-tuned on our own demonstrations of a pick-and-place task) running entirely on an AMD Kria KR260: an int16
inference engine in the FPGA fabric at 250 MHz, with camera capture, scheduling and the robot control loop on the
board's four Arm Cortex-A53 cores. It drives a real SO-101 arm at 30 Hz with no host PC.

![The SO-101 arm picks up the bottle and places it in the bowl, with the policy running on the KR260 in the foreground](media/demo.gif)

*The KR260 (front left) runs the whole policy; no PC is involved. Played at 1.5× speed.*

![System diagram](media/kr260_system.png)

## Results

| | |
|---|---|
| Clock | 250 MHz, routed timing met (WNS +0.021 ns) |
| FPGA time per chunk | **0.752 s** for 50 actions (10 denoising steps, two 256×256 cameras) |
| Control loop | **30 Hz with zero stalls**: 17,936 ticks over a 10-minute soak (emulated arm and camera load); 3,575 ticks with the real cameras and arm connected |
| Accuracy | max deviation **0.0017** (normalized action units) from the PyTorch FP32 reference |
| Device use | DSP 1,147 / 1,248 (92%) · BRAM 130 / 144 · URAM 48 / 64 · LUT 71,666 / 117,120 |
| Verification | 56 of 56 RTL simulation tests equal the software model byte for byte |
| Robot | autonomous pick-and-place demonstrated on an SO-101 follower arm |

## How it works

**The policy** is SmolVLA fine-tuned on 15 real teleoperated demonstrations
([dataset](https://huggingface.co/datasets/flyingturtleboop/so101_medicine_bottle_pickplace)). Checkpoints are
published as [releases](https://github.com/psamin/robotfpga/releases); the board runs
`smolvla-so101_medicine_bottle_pickplace-12392`.

**The engine** (`fpga/hls`, `fpga/kernels`) is a Vitis HLS design that executes a whole model chunk from a command
list in DDR: the Arm cores build the list and pack the weights once when the policy loads, then start each chunk
through the engine's control registers, with no host round-trip per layer. It contains:

- **A 32×32 int16 MAC array** of 1,024 DSP48E2 slices, written as RTL (`fpga/hls/cascade/`) and used by HLS as a
  black box. Weights enter each 32-slice column and move down the DSPs' dedicated A cascade; finished partial sums
  drain through the P cascade, so only one slice per column drives the fabric (1,376 wires instead of 44,032). That,
  plus splitting high-fanout reset nets, is what closed timing at 250 MHz with 92% of the DSPs in use.
- **Vector units** for everything that is not a matrix multiply: layer norm, activations, rotary embeddings,
  softmax and re-quantization, plus a dequantizing epilogue after the array.
- **Memory**: four 128-bit AXI ports stream weights from DDR in parallel (S_AXI_HP0–3), a fifth carries activations
  (S_AXI_HPC0); UltraRAM buffers feed the array.

**The runtime** (`fpga/board`) runs on the board's Linux:

- A policy server (LeRobot's PolicyServer with the FPGA backend) keeps the policy loaded, schedules two chunks in
  flight just in time, and does the small pre/post-processing steps on the Arm cores.
- A robot client runs the 30 Hz control loop: camera threads that decode only the frames the next observation needs,
  a shared-memory observation hand-off, and an action queue that a new chunk refills every 0.77 s, before it runs dry.
  Every executed action comes from a camera frame less than 1.67 s old.
- An arm guard clips actions to the training range, stops on a blocked joint or a bus error, detects a finished task
  (a grip counts only when the gripper is stopped by the object) and glides the arm home before turning torque off.
- A stand-alone mode (`standalone.py`, a systemd service) loads the FPGA at boot, keeps the next run warm, and starts
  it from the carrier's push button: about 5 s from press to motion. A status LED shows the state.

## Repository layout

```
fpga/hls/        engine top level, int16 linear unit, RTL DSP columns (cascade/), HLS and Vivado build scripts
fpga/kernels/    vector-unit kernels (norm, softmax, RoPE, quantize, GELU/SiLU), command-list contract and builder
fpga/board/      board runtime: policy server backend, robot client, scheduling, safety, stand-alone mode, tests
policy/          SmolVLA checks: the whole model run through the engine's software model
robot/           SO-101 calibration, real-arm toolkit (teleop, recording, rollouts), wrist camera mount
cluster/         Slurm jobs for training and checks (GT Futurama)
docs/            design notes, bring-up log, how to run it
media/           system diagram (draw.io source and generator), Vivado floorplan colouring script
```

Comments in the engine code refer to experiment logs (`build/brief/...`) from its working repository; they are not
included here. Earlier cube-sorting work (TinyPolicy, int8) is preserved at the git tag `archive/cube-sorting`.

## Building and running

- **Engine IP**: Vitis HLS 2022.2, `fpga/hls/run_float_hls.tcl` with these switches (the deployed build):
  `FSTREAM_ARITH=16 FSTREAM_NBX=2 FSTREAM_SEQ=1 FSTREAM_PERIOD=4.0 FSTREAM_CASCADE=1 FSTREAM_SHADOW_SHIFT=1
  FSTREAM_URAM_REBIND=0 FSTREAM_RU_FRP=31 FSTREAM_DQ_FRP=3 FSTREAM_PDRAIN=1 FSTREAM_MAXI_LAT=64
  FSTREAM_PDRAIN_SEG=32 FSTREAM_FANOUT=2 FSTREAM_LUTRAM_CUT=3 FSTREAM_XOVL=1 FSTREAM_DQ2=1`.
- **Bitstream**: Vivado 2022.2, `fpga/hls/build_bd.tcl` (Zynq UltraScale+ PS + the engine), part
  `xck26-sfvc784-2LV-c`. The deployed bitstream was closed by re-routing a saved placement; a fresh build from this
  source has not been checked to reproduce it bit for bit.
- **Board**: Ubuntu with PYNQ and XRT on the KR260. `fpga/board/final_server.sh recover` loads the bitstream, sets and
  verifies the 250 MHz clock and starts the policy server; `fpga/board/run_onboard.sh --final` runs the robot.
  See [docs/run-smolvla-on-kr260.md](docs/run-smolvla-on-kr260.md).
- **Robot and training setup**: [SETUP.md](SETUP.md).

## Credits

Built by [Athithan Elamaran](https://github.com/athithan-elamaran1) (FPGA engine, board runtime and on-board robot
control) and [Praneeth Samineni](https://github.com/psamin) (policy fine-tuning, demonstration data and the robot
setup).

MIT license.
