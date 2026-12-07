"""--lazy-obs (serve_policy_fpga.py, --schedule jit only): unpickle only the observation the scheduler takes.

LeRobot 0.6.2's SendObservations reassembles every received observation through a BytesIO (two copies of the
~1.84 MB pickle), unpickles it (a third copy) and logs "Starting receiver" at INFO, on a gRPC worker thread
that holds the GIL for all of it. The jit schedule keeps only the newest observation and takes about one per
FPGA period, so ~10 of every 11 observations are thrown away after that work. Here:

  1. receive: a stream of ONE message (TRANSFER_END: every observation under LeRobot's 2 MB chunk) is its own
     bytes, item.data, with no BytesIO; anything else goes through LeRobot's receive_bytes_in_chunks itself;
  2. decide: the scheduler's decision needs only timestep, timestamp and must_go. peek_header reads them from
     the pickle's fixed prefix and suffix (robot_client's pickle.dumps(TimedObservation), protocol 4/5) and
     returns None for any other layout; then the observation is unpickled at once, as LeRobot does;
  3. take: the observation the scheduler takes is pickle.loads of the same bytes (LazyObservation.load), and
     its timestep / timestamp / must_go must equal the peeked ones (else the job fails, nothing runs).

The policy therefore sees the very TimedObservation LeRobot's server would have built, and every
filter decision (must_go, the already-predicted timestep, the newest-wins slot) uses the same three values.
What differs: the "Starting receiver" log line is not written for single-message observations, and a
malformed pickle fails when it is taken (logged as a failed job) instead of in SendObservations.

P. --fast-pre (serve_policy_fpga.py, with --fast-host; patch_pre, cache_tokenizer): the pre-processing of the
taken observation (take -> list submit) with the same bytes in the arena. Each piece is installed only if the
LeRobot / cmdlist function it stands for is the version mirrored here (source digest), else left alone:
  P1. raw_observation_to_observation: LeRobot's prepare_raw_observation copies each camera frame twice with
      torch.tensor (once into an image_dict it discards, once for the resize) and prepare_image converts to
      float32 and then divides by 255 (two passes over 3.7 MB). Here: one HWC -> CHW uint8 copy (the same
      transpose --fast-host's resize makes) and torch.div(u8, 255, out=float32), one pass. Every element is
      the IEEE float32 quotient fl(float(x) / 255.0f) of the same operands either way (uint8 -> float32 is
      exact); check_frames runs all 256 values at every pixel position of both camera shapes. Writable uint8
      HWC ndarrays of the feature's own H x W only; anything else is LeRobot's function;
  P2. tokenizer: TokenizerProcessorStep._tokenize_text of the (constant) task string cached per (text,
      max_length, truncation, padding, padding_side, tokenizer); every call gets fresh clones;
  P3. cmdlist.ArenaProgram.lang_rows: the same token ids from the same, unmodified embedding table (weakref,
      data_ptr, _version) give the rows computed the first time (a clone);
  P4. cmdlist.ListRuntime._write_inputs: the patch im2col as ONE stack of the permuted views (same element
      order, one copy instead of two) and quant_rows_torch's ops done in place in that buffer (same ops, same
      order, same operands), converted to int16 while copied into the arena (exact: integral values).
S. --spec-pre (with --fast-pre and --lazy-obs on --schedule jit; SpecPre, install_spec_pre): a background
   thread runs the WHOLE pre-processing (unpickle, P1, the preprocessor, the policy's _prepare_batch /
   prepare_images / prepare_state, P4's packing) of the newest offered observation before the jit takes it.
   Which observation is taken does not change (JitCore's newest slot, as before). The job that takes it
   claims the result (LazyObservation.load -> SpecPre.claim: ready, or the worker finishes it, or computes
   it at once if it had not started) and only samples the noise, writes the arena and submits. The values
   are identical by construction: the same functions on the same bytes with the same torch thread count
   (set in the worker), no RNG draw (the noise stays in the job, after the take), and nothing the server
   keeps is touched (last_processed_obs is still set by the job). The hooks that consume it (fast_host
   _predict_action_chunk, the policy's prepare_images / prepare_state, P4's _write_inputs) match it by
   tensor identity, so anything else (selftest replays, other callers) runs as before.
   Mode "jit" (default) starts the speculation of the newest observation only from (the jit's take time -
   the measured speculation time - guard): about one observation per chunk is pre-processed, like now,
   just earlier; a newer arrival after that start cancels the older one between steps. "eager" starts
   every newest observation at once (more ARM work while the FPGA runs)."""

from __future__ import annotations

import itertools
import pickle  # nosec - LeRobot's transport is pickle already (localhost / SSH tunnel only)
import struct
import threading
import time

_MOD = b"lerobot.async_inference.helpers"
_CLS = b"TimedObservation"
_PREFIX = (
    b"\x8c" + bytes([len(_MOD)]) + _MOD + b"\x94"  # SHORT_BINUNICODE module, MEMOIZE
    + b"\x8c" + bytes([len(_CLS)]) + _CLS + b"\x94"  # SHORT_BINUNICODE class, MEMOIZE
    + b"\x93\x94)\x81\x94}\x94("  # STACK_GLOBAL MEMOIZE EMPTY_TUPLE NEWOBJ MEMOIZE EMPTY_DICT MEMOIZE MARK
    + b"\x8c\x09timestamp\x94G"  # 'timestamp' MEMOIZE BINFLOAT
)
_TS = b"\x8c\x08timestep\x94"
_TAIL = b"\x8c\x07must_go\x94"  # ... 'must_go' MEMOIZE NEWTRUE|NEWFALSE SETITEMS BUILD STOP


def peek_header(blob) -> tuple[int, float, bool] | None:
    """(timestep, timestamp, must_go) of a pickled TimedObservation, or None if the layout is not exactly the
    expected one (dataclass fields timestamp, timestep, observation, must_go in that order)."""
    b = memoryview(blob)
    if len(b) < 128 or b[0] != 0x80 or b[1] not in (4, 5):
        return None
    i = 2
    if b[i] == 0x95:  # FRAME (8-byte length)
        i += 9
    n = len(_PREFIX)
    if b[i : i + n] != _PREFIX:
        return None
    i += n
    (timestamp,) = struct.unpack(">d", b[i : i + 8])
    i += 8
    if b[i : i + len(_TS)] != _TS:
        return None
    i += len(_TS)
    op = b[i]
    if op == 0x4B:  # BININT1
        ts = b[i + 1]
    elif op == 0x4D:  # BININT2
        (ts,) = struct.unpack("<H", b[i + 1 : i + 3])
    elif op == 0x4A:  # BININT
        (ts,) = struct.unpack("<i", b[i + 1 : i + 5])
    else:
        return None
    t = b[-(len(_TAIL) + 4) :]
    if t[: len(_TAIL)] != _TAIL or t[-3:] != b"ub." or t[len(_TAIL)] not in (0x88, 0x89):
        return None
    return int(ts), timestamp, t[len(_TAIL)] == 0x88


class LazyObservation:
    """The TimedObservation interface the jit filters use (get_timestep, get_timestamp, must_go), over the
    received bytes; load() is the real one."""

    __slots__ = ("data", "_ts", "_t", "must_go", "_obs", "_lock", "spec", "claimed")

    def __init__(self, data: bytes, header: tuple[int, float, bool]):
        self.data = data
        self._ts, self._t, self.must_go = header
        self._obs = None
        self._lock = threading.Lock()
        self.spec = None  # --spec-pre: the SpecPre that may pre-process it (set when offered to the jit)
        self.claimed = False

    def get_timestep(self) -> int:
        return self._ts

    def get_timestamp(self) -> float:
        return self._t

    def unpickle(self):
        """The TimedObservation (unpickled once, by whichever thread asks first: the speculator or the job)."""
        with self._lock:
            if self._obs is None:
                if self.data is None:
                    raise RuntimeError(f"lazy observation #{self._ts} was already handed to its job and released")
                obs = pickle.loads(self.data)  # nosec - same trust as LeRobot's SendObservations
                got = (obs.get_timestep(), obs.get_timestamp(), obs.must_go)
                if got != (self._ts, self._t, self.must_go) or type(got[1]) is not float:
                    raise RuntimeError(
                        f"lazy observation header {(self._ts, self._t, self.must_go)} != unpickled {got}"
                    )
                self._obs, self.data = obs, None
            return self._obs

    def load(self):
        """The real TimedObservation, called by the jit job that took this observation; with --spec-pre the
        speculator's pre-processing of it is handed to this thread first (SpecPre.claim).
        Called once per observation (the job); the reference is then dropped here: JitCore.history keeps the
        last 256 jobs and their observation objects, which would otherwise pin 256 unpickled observations
        (472 MB of camera frames, measured on the laptop with two 480x640x3 frames)."""
        obs = None
        spec = self.spec
        if spec is not None:
            prep = spec.claim(self)
            if prep is not None:
                obs = prep.obs_t
        if obs is None:
            obs = self.unpickle()
        with self._lock:
            self._obs = None
        return obs


def materialize(obs):
    """The TimedObservation itself (a LazyObservation is unpickled; anything else is returned as is)."""
    return obs.load() if isinstance(obs, LazyObservation) else obs


def receive(request_iterator, shutdown_event, log_prefix, receive_bytes_in_chunks, end_state):
    """LeRobot's receive_bytes_in_chunks(request_iterator, None, shutdown_event, log_prefix), without its
    BytesIO for a one-message stream (the observation's bytes are that message's data)."""
    it = iter(request_iterator)
    for first in it:
        if shutdown_event.is_set():
            return None
        if first.transfer_state == end_state:
            return first.data
        return receive_bytes_in_chunks(itertools.chain([first], it), None, shutdown_event, log_prefix)
    return None


def patch_send_observations(ps) -> None:
    """LeRobot 0.6.2's PolicyServer.SendObservations with 1-3 above (for the jit schedule's
    _enqueue_observation, which only reads must_go and the timestep before the scheduler takes one)."""
    from lerobot.transport import services_pb2
    from lerobot.transport.utils import receive_bytes_in_chunks

    end = services_pb2.TransferState.TRANSFER_END
    stats = {"received": 0, "peeked": 0, "full": 0}

    def SendObservations(self, request_iterator, context):  # noqa: N802
        receive_time = time.time()
        data = receive(request_iterator, self.shutdown_event, self.logger, receive_bytes_in_chunks, end)
        if data is None:  # LeRobot: pickle.loads(None) raises TypeError here (shutdown mid-stream)
            raise TypeError("a bytes-like object is required, not 'NoneType'")
        stats["received"] += 1
        header = peek_header(data)
        if header is None:
            obs = pickle.loads(data)  # nosec - LeRobot's own path
            stats["full"] += 1
        else:
            obs = LazyObservation(data, header)
            stats["peeked"] += 1
        fps = self.fps_tracker.calculate_fps_metrics(obs.get_timestamp())
        if self.logger.isEnabledFor(10):  # DEBUG: LeRobot's per-observation lines
            self.logger.debug(
                f"Received observation #{obs.get_timestep()} | Avg FPS: {fps['avg_fps']:.2f} | One-way latency:"
                f" {(receive_time - obs.get_timestamp()) * 1000:.2f}ms"
            )
        if not self._enqueue_observation(obs):
            self.logger.debug(f"Observation #{obs.get_timestep()} has been filtered out")
        return services_pb2.Empty()

    ps.PolicyServer.SendObservations = SendObservations
    ps.PolicyServer._fpga_lazy_obs_stats = stats


# ================================================================ P. --fast-pre
# sha256 (first 16 hex) of the whitespace-normalized source of each function a P piece stands in for or
# mirrors (LeRobot 0.6.2, this repo's cmdlist / build_smolvla / fast_host); another version: not installed
DIGESTS = {
    "helpers.prepare_raw_observation": "89ebf791deda4237",
    "helpers.raw_observation_to_observation": "bce9075da0ea8222",
    "helpers.prepare_image": "620f95ebe32a3baf",
    "TokenizerProcessorStep._tokenize_text": "649c122c52a31387",
    "ArenaProgram.lang_rows": "15496be253f93564",
    "ListRuntime._write_inputs": "76967c1a055f22f6",
    "Program._put_qin": "56b4671f28aeadb6",
    "fast_host._put_qin_fast": "265becc6fcd1da0d",
}


def source_digest(fn) -> str:
    import hashlib
    import inspect

    src = inspect.getsource(fn).replace("\r", "")
    norm = "\n".join(line.rstrip() for line in src.split("\n")).strip()
    return hashlib.sha256(norm.encode()).hexdigest()[:16]


def same_source(name: str, fn) -> bool:
    try:
        return bool(DIGESTS.get(name)) and source_digest(fn) == DIGESTS[name]
    except (OSError, TypeError):
        return False


# ---------------------------------------------------------------- P1. camera frames
def frame_ok(a, dims) -> bool:
    """A writable uint8 HWC ndarray of the policy feature's (C, H, W) height and width."""
    import numpy as np

    return (
        type(a) is np.ndarray
        and a.dtype == np.uint8
        and a.ndim == 3
        and len(dims) == 3
        and tuple(a.shape[:2]) == (dims[1], dims[2])
        and a.flags.writeable
        and all(s > 0 for s in a.strides)
    )


def unit_float_chw(a):
    """prepare_image(resize_robot_observation_image(torch.tensor(a), dims)) for a frame_ok frame (the resize of
    --fast-host: the HWC -> CHW uint8 copy): one copy, then float32(x) / 255 in one pass."""
    import torch

    u8 = torch.from_numpy(a).permute(2, 0, 1).contiguous()
    f = torch.empty(u8.shape, dtype=torch.float32)
    torch.div(u8, 255, out=f)
    return f


def _raw_to_obs_fast(orig):
    def raw_observation_to_observation(raw_observation, lerobot_features, policy_image_features):
        from lerobot.async_inference import helpers as H
        from lerobot.utils.constants import OBS_STATE

        lerobot_obs = H.make_lerobot_observation(raw_observation, lerobot_features)
        image_keys = list(filter(H.is_image_key, lerobot_obs))
        if not all(k in policy_image_features and frame_ok(lerobot_obs[k], policy_image_features[k].shape)
                   for k in image_keys):  # fmt: skip
            return orig(raw_observation, lerobot_features, policy_image_features)
        # LeRobot's dict: {state, task?, images...} in this order (prepare_raw_observation's {**state, **images})
        out = {OBS_STATE: H.extract_state_from_raw_observation(lerobot_obs)}
        if "task" in raw_observation:
            out["task"] = raw_observation["task"]
        for k in image_keys:
            out[k] = unit_float_chw(lerobot_obs[k]).unsqueeze(0)
        return out

    raw_observation_to_observation._fast_pre = True
    raw_observation_to_observation._orig = orig
    return raw_observation_to_observation


# ---------------------------------------------------------------- P2. tokenizer
def _cached_tokenize(step, orig, size: int = 8):
    lock = threading.Lock()
    cache: dict = {}

    def _tokenize_text(text):
        import torch

        key = (
            type(text).__name__,
            tuple(text) if isinstance(text, (list, tuple)) else text,
            step.max_length, step.truncation, step.padding, step.padding_side, id(step.input_tokenizer),
        )  # fmt: skip
        with lock:
            hit = cache.get(key)
        if hit is None:
            enc = orig(text)
            if not all(isinstance(v, torch.Tensor) for v in enc.values()):
                return enc
            with lock:
                if len(cache) >= size:
                    cache.clear()
                cache[key] = (type(enc), {k: v.clone() for k, v in enc.items()})
            return enc
        cls, data = hit
        fresh = {k: v.clone() for k, v in data.items()}
        try:
            return cls(fresh)
        except Exception:  # noqa: BLE001 - LeRobot reads it as a mapping
            return fresh

    _tokenize_text._fast_pre = True
    return _tokenize_text


def cache_tokenizer(preprocessor) -> int:
    """P2 on every TokenizerProcessorStep of a loaded preprocessor pipeline (call after each policy load)."""
    try:
        from lerobot.processor import TokenizerProcessorStep
    except ImportError:
        return 0
    n = 0
    for step in getattr(preprocessor, "steps", None) or []:
        if not isinstance(step, TokenizerProcessorStep) or "_tokenize_text" in vars(step):
            continue
        if same_source("TokenizerProcessorStep._tokenize_text", type(step)._tokenize_text):
            step._tokenize_text = _cached_tokenize(step, step._tokenize_text)
            n += 1
    return n


# ---------------------------------------------------------------- P3. language rows
def _lang_rows_cached(orig, size: int = 4):
    import weakref

    lock = threading.Lock()
    cache: dict = {}

    def lang_rows(self, lang_tokens, lang_masks):
        w = self.text.get_input_embeddings().weight
        key = (
            str(lang_tokens.dtype), tuple(lang_tokens.shape), lang_tokens.detach().cpu().contiguous().numpy().tobytes(),
            str(lang_masks.dtype), tuple(lang_masks.shape), lang_masks.detach().cpu().contiguous().numpy().tobytes(),
        )  # fmt: skip
        ident = (w.data_ptr(), w._version, tuple(w.shape), w.dtype)
        with lock:
            hit = cache.get(key)
        if hit is not None and hit[0]() is w and hit[1] == ident:
            return hit[2].clone()
        rows = orig(self, lang_tokens, lang_masks)
        with lock:
            if len(cache) >= size:
                cache.clear()
            cache[key] = (weakref.ref(w), ident, rows.clone())
        return rows

    lang_rows._fast_pre = True
    lang_rows._orig = orig
    return lang_rows


# ---------------------------------------------------------------- P4. list inputs
_CONTRACT = []


def _contract():
    """fpga/kernels/contract.py, imported once (fast_host._kernels_path resolves a path on every call)."""
    if not _CONTRACT:
        from fpga.board.fast_host import _kernels_path

        _kernels_path()
        import contract

        _CONTRACT.append(contract)
    return _CONTRACT[0]


def quant_rows_f(x, inplace: bool = False):
    """fast_host.quant_rows_torch(x) up to the int16 conversion: (rows rounded and clamped, still float32; s).
    The same ops in the same order; inplace: x itself is divided, rounded and clamped (a buffer of the caller's
    own). The int16 conversion of these integral values (.to or a copy_ into an int16 view) is exact."""
    import torch

    K = _contract()

    x = x.float()
    tiny = torch.tensor(float(K.TINY), dtype=torch.float32)
    qmax = torch.tensor(float(K.C.QMAX), dtype=torch.float32)
    a = x.abs().amax(dim=-1, keepdim=True)
    s = torch.maximum(a, tiny) / qmax
    s = torch.where(a == 0, torch.ones_like(s), s)
    t = x.div_(s) if inplace else x / s
    t.round_()
    t.clamp_(-qmax, qmax)
    return t, s[..., 0]


def quant_rows_i16(x):
    """fast_host.quant_rows_torch(x) (q int16, s)."""
    import torch

    t, s = quant_rows_f(x)
    return t.to(torch.int16), s


def im2col(images):
    """cmdlist._write_inputs' patch rows [B][256][768] as one stack of the permuted views."""
    import torch

    v = [im[0].float().reshape(3, 16, 16, 16, 16).permute(1, 3, 0, 2, 4) for im in images]
    return torch.stack(v).reshape(len(images), 256, 768)


def pack_inputs(prog, images, lang_tokens, lang_masks, state, int16: bool = True) -> dict:
    """The arena-independent part of cmdlist.ListRuntime._write_inputs (fast_host's _put_qin: the torch
    quantizer for the patch rows, contract.quant_rows for the 32-value state row; the language rows). The
    patch rows are quantized in place in the im2col buffer (this function's own); int16 False keeps them as
    the rounded float32 values, which write_packed converts while copying them into the arena."""
    import torch

    K = _contract()

    with torch.no_grad():
        q, s = quant_rows_f(im2col(images), inplace=True)
        if int16:
            q = q.to(torch.int16)
        xs = state.float().reshape(1, 1, -1)
        st = [K.quant_rows(xs[b].numpy()) for b in range(xs.shape[0])]
        lang = prog.lang_rows(lang_tokens, lang_masks).numpy().tobytes()
    return {"patch": (q, s), "state": st, "lang": lang, "text": getattr(prog, "text", None)}


def write_packed(prog, mem, packed: dict, C) -> None:
    """pack_inputs' rows into an arena: the bytes build_smolvla.Program._put_qin / fast_host's _put_qin and
    _write_inputs write (int16 rows at the A slot's pitch, scales padded with 1.0 to pad4, language rows)."""
    import numpy as np
    import torch

    K = _contract()

    f32 = np.float32
    c = prog.find("vision", "patch", C.OP_GEMM)
    A, Fs = c.slot("A"), c.slot("F")
    q, s = packed["patch"]
    for b in range(q.shape[0]):
        prog.mem.view(A.addr + b * A.stride, q.shape[1:], (A.pitch, 2), torch.int16).copy_(q[b])
        sb = s[b].numpy()
        prog.mem.write(Fs.addr + b * Fs.stride, np.concatenate([sb, np.ones(K.pad4(len(sb)) - len(sb), f32)]).tobytes())
    c = prog.find("connector", "state", C.OP_GEMM)
    A, Fs = c.slot("A"), c.slot("F")
    for b, (qs, ss) in enumerate(packed["state"]):
        prog.mem.view(A.addr + b * A.stride, qs.shape, (A.pitch, 2), torch.int16).copy_(torch.from_numpy(qs))
        prog.mem.write(Fs.addr + b * Fs.stride, np.concatenate([ss, np.ones(K.pad4(len(ss)) - len(ss), f32)]).tobytes())
    mem.write(prog.find("connector", "lang", C.OP_COPY).slot("A").addr, packed["lang"])


def _qin_ok(cl, fn) -> bool:
    """Program._put_qin as mirrored by write_packed: build_smolvla's or fast_host's torch-quantizer wrapper."""
    return fn is cl.BS.Program._put_qin or getattr(fn, "_fast_host", False)


def _qin_split_ok(images, state) -> bool:
    """write_packed quantizes the patch rows with the torch quantizer and the state row with
    contract.quant_rows, which is fast_host._put_qin's choice only while state < QUANT_MIN <= patch elements
    (the digest of _put_qin_fast does not cover the constant's value)."""
    from fpga.board.fast_host import QUANT_MIN

    return state.numel() < QUANT_MIN <= len(images) * 256 * 768


def _write_inputs_fast(orig, cl):
    def _write_inputs(self, a, images, lang_tokens, lang_masks, state, noise):
        import torch

        from fpga.board.fast_host import active_prepared

        prog = a.prog
        if prog.exact or not _qin_ok(cl, type(prog)._put_qin) or not _qin_split_ok(images, state):
            return orig(self, a, images, lang_tokens, lang_masks, state, noise)
        p = active_prepared()
        packed = None
        if (
            p is not None
            and p.packed is not None
            and p.packed.get("text") is getattr(prog, "text", None)  # lang rows of this program's embedding
            and p.same_inputs(images, lang_tokens, lang_masks, state)
        ):
            packed = p.packed  # --spec-pre: packed by the speculator from these very tensors
        with torch.no_grad():
            if packed is None:
                packed = pack_inputs(prog, images, lang_tokens, lang_masks, state, int16=False)
            write_packed(prog, self.mem, packed, cl.C)
            self.mem.write(a.x_t[0], noise[0].float().contiguous().numpy().tobytes())
        for addr, n in a.inputs:
            self.mem.flush(addr, n)

    _write_inputs._fast_pre = True
    _write_inputs._orig = orig
    return _write_inputs


def patch_pre(ps=None, cmdlist=None) -> list[str]:
    """Install P1, P3 and P4 (P2 is per loaded preprocessor: cache_tokenizer). ps: LeRobot's policy_server
    module (P1 replaces its raw_observation_to_observation, which fast_host's _predict_action_chunk calls);
    cmdlist: fpga.board.cmdlist (P3, P4; None: not the list path). Returns what was installed / skipped."""
    from lerobot.async_inference import helpers as H

    from fpga.board import fast_host as FH

    if ps is None:
        from lerobot.async_inference import policy_server as ps
    done = []
    raw_ok = all(
        same_source(f"helpers.{n}", getattr(H, n))
        for n in ("prepare_raw_observation", "raw_observation_to_observation", "prepare_image")
    )
    if raw_ok and getattr(H.resize_robot_observation_image, "_fast_host", False):
        if not getattr(ps.raw_observation_to_observation, "_fast_pre", False):
            ps.raw_observation_to_observation = _raw_to_obs_fast(ps.raw_observation_to_observation)
        done.append("camera frames: one copy + one-pass float conversion")
    else:
        done.append("camera frames: LeRobot's (needs --fast-host's resize and LeRobot 0.6.2's helpers)")
    if cmdlist is not None:
        cl = cmdlist
        lr = cl.ArenaProgram.lang_rows
        if getattr(lr, "_fast_pre", False) or same_source("ArenaProgram.lang_rows", lr):
            if not getattr(lr, "_fast_pre", False):
                cl.ArenaProgram.lang_rows = _lang_rows_cached(lr)
            done.append("language rows cached")
        else:
            done.append("language rows: not cached (cmdlist changed)")
        wi = cl.ListRuntime._write_inputs
        ok = getattr(wi, "_fast_pre", False) or (
            same_source("ListRuntime._write_inputs", wi)
            and same_source("Program._put_qin", cl.BS.Program._put_qin)
            and same_source("fast_host._put_qin_fast", FH._put_qin_fast)
        )
        if ok:
            if not getattr(wi, "_fast_pre", False):
                cl.ListRuntime._write_inputs = _write_inputs_fast(wi, cl)
            done.append("list inputs: one-copy im2col, quantizer in place")
        else:
            done.append("list inputs: cmdlist's (it changed)")
    return done


def unpatch_pre(ps=None, cmdlist=None) -> None:
    """Undo patch_pre (tests)."""
    if ps is None:
        from lerobot.async_inference import policy_server as ps
    f = ps.raw_observation_to_observation
    if getattr(f, "_fast_pre", False):
        ps.raw_observation_to_observation = f._orig
    if cmdlist is not None:
        for cls, name in ((cmdlist.ArenaProgram, "lang_rows"), (cmdlist.ListRuntime, "_write_inputs")):
            g = getattr(cls, name)
            if getattr(g, "_fast_pre", False):
                setattr(cls, name, g._orig)


# ---------------------------------------------------------------- P checks (selftest, tests)
def check_frames(offsets=range(256)) -> dict:
    """unit_float_chw against LeRobot's prepare_image(--fast-host resize(torch.tensor(a))): every uint8 value
    at every pixel position of both camera shapes (offset o puts (i + o) % 256 at flat index i), bit for bit,
    with the same dtype, shape, strides; plus a frame read back from a pickle."""
    import numpy as np
    import torch
    from lerobot.async_inference import helpers as H

    from fpga.board.fast_host import _resize_fast

    orig = getattr(H.resize_robot_observation_image, "_orig", H.resize_robot_observation_image)
    rz = _resize_fast(orig)
    ok, n = True, 0
    for h, w in ((480, 640), (640, 480)):
        base = np.arange(h * w * 3, dtype=np.int64)
        for o in offsets:
            a = ((base + o) % 256).astype(np.uint8).reshape(h, w, 3)
            ref = H.prepare_image(rz(torch.tensor(a), (3, h, w)))
            got = unit_float_chw(a)
            ok &= bool(torch.equal(ref, got)) and ref.dtype == got.dtype and ref.stride() == got.stride()
            ok &= ref.numpy().tobytes() == got.numpy().tobytes()
            n += 1
    a = pickle.loads(pickle.dumps(np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)))
    ref = H.prepare_image(rz(torch.tensor(a), (3, 480, 640)))
    ok &= frame_ok(a, (3, 480, 640)) and bool(torch.equal(ref, unit_float_chw(a)))
    return {"frames": n, "bit_equal": bool(ok)}


def check_quant_i16() -> dict:
    import torch

    from fpga.board.fast_host import _edge_rows, quant_rows_torch

    g = torch.Generator().manual_seed(0)
    cases = [torch.randn(2, 256, 768, generator=g) * 0.7, torch.rand(2, 256, 768, generator=g) * 2 - 1,
             _edge_rows(torch).reshape(1, -1, 768)]  # fmt: skip
    ok = True
    for c in cases:
        (qa, sa), (qb, sb) = quant_rows_torch(c), quant_rows_i16(c)
        ok &= bool(torch.equal(qa, qb)) and qa.dtype == qb.dtype and sa.numpy().tobytes() == sb.numpy().tobytes()
    return {"cases": len(cases), "bit_equal": bool(ok)}


def check_im2col() -> dict:
    import torch

    g = torch.Generator().manual_seed(1)
    ims = [torch.rand(1, 3, 256, 256, generator=g) * 2 - 1 for _ in range(2)]
    ref = torch.stack(
        [im[0].float().reshape(3, 16, 16, 16, 16).permute(1, 3, 0, 2, 4).reshape(256, 768) for im in ims]
    )
    got = im2col(ims)
    return {"bit_equal": bool(torch.equal(ref, got) and ref.stride() == got.stride())}


def fast_pre_check(offsets=range(256)) -> dict:
    """The value checks of P1 and P4's arithmetic on this torch build (selftest --fast-pre, tests)."""
    out = {"frames": check_frames(offsets), "quant": check_quant_i16(), "im2col": check_im2col()}
    out["ok"] = all(v["bit_equal"] for v in out.values())
    return out


# ================================================================ S. --spec-pre
class Prepared:
    """One observation's pre-processing, as the job would have computed it after the take."""

    __slots__ = ("obs_t", "observation", "batch", "images", "img_masks", "state", "lang_tokens", "lang_masks",
                 "packed", "t", "info")  # fmt: skip

    def __init__(self, **kw):
        self.info = {}
        for k, v in kw.items():
            setattr(self, k, v)

    def same_batch(self, b) -> bool:
        return b.keys() == self.batch.keys() and all(b[k] is v for k, v in self.batch.items())

    def same_inputs(self, images, lang_tokens, lang_masks, state) -> bool:
        return (
            len(images) == len(self.images)
            and all(x is y for x, y in zip(images, self.images, strict=True))
            and lang_tokens is self.lang_tokens
            and lang_masks is self.lang_masks
            and state is self.state
        )


def install_prepared_hooks(policy):
    """policy.prepare_images / prepare_state return the active Prepared's tensors when called on its very
    batch (cmdlist.predict_action_chunk's _prepare_batch(dict(observation)) keeps the tensor objects), else
    the policy's own. Returns the policy's own (orig_prepare_images, orig_prepare_state)."""
    from fpga.board.fast_host import active_prepared

    if not all(hasattr(policy, n) for n in ("_prepare_batch", "prepare_images", "prepare_state")):
        return None, None  # not SmolVLA's interface: the speculator stops after the preprocessor
    cur = vars(policy).get("prepare_images")
    if getattr(cur, "_spec_pre", False):
        return cur._orig, vars(policy)["prepare_state"]._orig
    orig_pi, orig_ps = policy.prepare_images, policy.prepare_state

    def prepare_images(batch):
        p = active_prepared()
        if p is not None and p.same_batch(batch):
            return list(p.images), list(p.img_masks)
        return orig_pi(batch)

    def prepare_state(batch):
        p = active_prepared()
        if p is not None and p.same_batch(batch):
            return p.state
        return orig_ps(batch)

    for fn, o in ((prepare_images, orig_pi), (prepare_state, orig_ps)):
        fn._spec_pre, fn._orig = True, o
    policy.prepare_images, policy.prepare_state = prepare_images, prepare_state
    return orig_pi, orig_ps


def make_spec_prepare(server, policy, rt, orig_prepare_images, orig_prepare_state):
    """prepare(lazy, cancelled) -> Prepared | None (cancelled between steps): what fast_host's
    _predict_action_chunk and cmdlist.predict_action_chunk / _write_inputs compute from the taken observation
    before the noise, with the same functions (the installed raw_observation_to_observation, the server's
    preprocessor, the policy's _prepare_batch and its own prepare_images / prepare_state, P4's packing)."""

    def prepare(lazy, cancelled):
        import torch
        from lerobot.async_inference import policy_server as ps
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        t, t0 = {}, time.perf_counter()
        obs_t = lazy.unpickle()
        t["unpickle"] = time.perf_counter() - t0
        if cancelled():
            return None
        with torch.no_grad():
            t1 = time.perf_counter()
            observation = ps.raw_observation_to_observation(
                obs_t.get_observation(), server.lerobot_features, server.policy_image_features
            )
            t["raw_to_obs"] = time.perf_counter() - t1
            if cancelled():
                return None
            t1 = time.perf_counter()
            # LeRobot's ProcessorSteps keep the transition being processed on the step object itself
            # (_current_transition; the tokenizer step reads the task from it), so a job pre-processing at the
            # same time (claim None) must not interleave with this call: one lock, the server's
            with server._fpga_pre_lock:
                observation = server.preprocessor(observation)
            t["preprocessor"] = time.perf_counter() - t1
            if cancelled():
                return None
            if orig_prepare_images is None:  # (install_prepared_hooks found no SmolVLA interface)
                return Prepared(obs_t=obs_t, observation=observation, batch={}, images=[], img_masks=[], state=None,
                                lang_tokens=None, lang_masks=None, packed=None, t=t)  # fmt: skip
            t1 = time.perf_counter()
            b = policy._prepare_batch(dict(observation))
            images, img_masks = orig_prepare_images(b)
            state = orig_prepare_state(b)
            t["prepare_images_state"] = time.perf_counter() - t1
            if cancelled():
                return None
            lt, lm = b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK]
            packed = None
            if rt is not None and getattr(type(rt)._write_inputs, "_fast_pre", False):
                t1 = time.perf_counter()
                packed = pack_inputs(rt.arenas[0].prog, images, lt, lm, state)
                t["pack"] = time.perf_counter() - t1
        return Prepared(obs_t=obs_t, observation=observation, batch=dict(b), images=images, img_masks=img_masks,
                        state=state, lang_tokens=lt, lang_masks=lm, packed=packed, t=t)  # fmt: skip

    return prepare


class SpecPre:
    """The speculator: one worker thread pre-processing the newest offered observation (offer), handing the
    result to the job that takes it (claim). Clock: the jit scheduler's (perf_counter).

    take_time(): the jit's expected take time of the next observation (JitCore.take_time); mode "jit" starts
    the newest observation at take_time() - est - guard (est: the EMA of completed speculations), "eager"
    at once. A newer offer cancels the speculation in progress between steps, unless a job has claimed it.
    A claim takes a finished result ("hit"), or makes the observation urgent and waits for it: "waited" (it
    was in progress) or "cold" (not started: started at once; any other work is cancelled). Urgent work is
    never cancelled and its result goes to that claim only (results), never to the speculative slot (done)."""

    claim_timeout_s: float | None = None  # a claim's longest wait for the worker (None: no limit)

    def __init__(self, prepare, *, take_time=None, mode: str = "jit", guard_s: float = 0.010, est_s: float = 0.036,
                 alpha: float = 0.3, thread_init=None, nthreads: int | None = None, deliver=None, log=None,
                 log_every: int = 20, clock=time.perf_counter, start: bool = True):  # fmt: skip
        assert mode in ("jit", "eager"), mode
        self.prepare, self.take_time, self.mode, self.guard = prepare, take_time, mode, guard_s
        self.est, self.alpha, self.n_est = est_s, alpha, 0
        self.thread_init, self.nthreads, self.deliver, self.log = thread_init, nthreads, deliver, log
        self.log_every, self.clock = log_every, clock
        self.cv = threading.Condition()
        self.target = self.working = None
        self.urgent: list = []  # claimed, not finished (oldest first)
        self.results: dict = {}  # id(claimed obs) -> (prep, error, t_done, duration)
        self.done = None  # the newest unclaimed finished speculation: (obs, prep, t_done, duration)
        self.failed = None  # an unclaimed speculation that raised: (obs, error)
        self.hits_only = False  # --split-start: claim takes only a finished speculation, never waits
        # self.claim_timeout_s: class attribute (None: a claim waits while the worker lives; serve_guarded.py
        # --spec-claim-timeout-s sets it)
        self.stopped = False
        self.n = dict.fromkeys(("offered", "started", "completed", "cancelled", "failed", "unclaimed", "claims",
                                "hit", "waited", "cold", "none"), 0)  # fmt: skip
        self.busy_s = self.wasted_s = 0.0
        self.init_error = None
        self.thread = threading.Thread(target=self._loop, name="spec-pre", daemon=True)
        if start:
            self.thread.start()

    # ------------------------------------------------------------ server side
    def offer(self, obs) -> None:
        with self.cv:
            if self.stopped or getattr(obs, "claimed", False):
                return
            t = self.target
            if t is not None and obs.get_timestep() < t.get_timestep():
                return  # JitCore keeps the newer one too
            self.target = obs
            self.n["offered"] += 1
            self.cv.notify_all()

    def reset(self) -> None:
        with self.cv:
            self.target = None
            self.done = self.failed = None
            self.cv.notify_all()

    def stop(self) -> None:
        with self.cv:
            self.stopped = True
            self.cv.notify_all()
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(5)

    # ------------------------------------------------------------ job side
    def claim(self, obs):
        """The Prepared of obs (the job that took it, after the take), or None (stopped / failed: the job then
        computes it itself, as without --spec-pre)."""
        prep = None
        with self.cv:
            t_claim = self.clock()
            obs.claimed = True
            self.n["claims"] += 1
            n = self.n["claims"]
            if self.stopped:
                self.n["none"] += 1
                return None
            if self.done is not None and self.done[0] is obs:
                _, prep, t_done, dur = self.done
                self.done = None
                kind = "hit"
            elif self.failed is not None and self.failed[0] is obs:
                self.failed = None
                kind, err = "none", "failed"
            elif self.hits_only:  # --split-start: no wait; the job pre-processes it split per camera itself
                if self.target is obs:
                    self.target = None  # not started: never started; in progress: cancelled between steps
                self.cv.notify_all()
                kind = "none"
            else:
                kind = "waited" if self.working is obs else "cold"
                self.urgent.append(obs)
                self.cv.notify_all()
                limit = self.claim_timeout_s  # None (default): wait as long as the worker lives
                deadline = None if limit is None else time.monotonic() + limit
                while not self.stopped and id(obs) not in self.results:
                    if deadline is None:
                        self.cv.wait(0.5)
                        continue
                    left = deadline - time.monotonic()
                    if left <= 0:  # a hung (not dead) worker: this job pre-processes it itself (same values)
                        self.n["timeout"] = self.n.get("timeout", 0) + 1
                        if self.log is not None:
                            try:
                                self.log(f"spec-pre #{obs.get_timestep()}: claim waited {limit:g} s"
                                         " (--spec-claim-timeout-s); the job pre-processes it itself")  # fmt: skip
                            except Exception:  # noqa: BLE001 - logging only
                                pass
                        break
                    self.cv.wait(min(0.5, left))
                if obs in self.urgent:  # (a timed-out claim: the worker's late result goes to done, never results)
                    self.urgent.remove(obs)
                r = self.results.pop(id(obs), None)
                if r is not None and r[0] is not None:
                    prep, _, t_done, dur = r
                else:
                    kind = "none"
                self.cv.notify_all()
            if prep is not None:
                self.n[kind] += 1
                prep.info = {
                    "kind": kind,
                    "wait_ms": 1e3 * (self.clock() - t_claim),
                    "spec_ms": 1e3 * dur,
                    "ready_before_take_ms": 1e3 * (t_claim - t_done) if kind == "hit" else 0.0,
                }
            else:
                self.n["none"] += 1
        if prep is not None and self.deliver is not None:
            self.deliver(prep)
        if self.log is not None:
            try:
                self.log(self.claim_line(obs, prep))
                if self.log_every and n % self.log_every == 0:
                    self.log("spec-pre totals: " + self.stats_line())
            except Exception:  # noqa: BLE001 - logging only
                pass
        return prep

    def claim_line(self, obs, prep) -> str:
        if prep is None:
            return f"spec-pre #{obs.get_timestep()}: none (computed by the job)"
        i = prep.info
        what = {
            "hit": f"hit, ready {i['ready_before_take_ms']:.1f} ms before the take",
            "waited": f"waited {i['wait_ms']:.1f} ms for it",
            "cold": f"not started, ready {i['wait_ms']:.1f} ms after the take",
        }[i["kind"]]
        steps = ", ".join(f"{k} {1e3 * v:.1f}" for k, v in prep.t.items())
        return (
            f"spec-pre #{obs.get_timestep()}: {what} (speculation {i['spec_ms']:.1f} ms: {steps});"
            f" est {1e3 * self.est:.1f} ms"
        )

    def stats_line(self) -> str:
        n = self.n
        return (
            f"offered {n['offered']}, started {n['started']}, completed {n['completed']}, cancelled"
            f" {n['cancelled']}, never claimed {n['unclaimed']}, failed {n['failed']}; claims {n['claims']}: hit"
            f" {n['hit']}, waited {n['waited']}, cold {n['cold']}, none {n['none']}; worker busy {self.busy_s:.1f}"
            f" s, of it wasted {self.wasted_s:.1f} s"
        )

    # ------------------------------------------------------------ worker
    def _cancelled(self, obs) -> bool:
        if self.stopped:
            return True
        if obs in self.urgent:
            return False
        return bool(self.urgent) or self.target is not obs

    def _start_at(self) -> float:
        if self.mode == "eager" or self.take_time is None:
            return float("-inf")
        return self.take_time() - self.est - self.guard  # lock order: self.cv, then the scheduler's

    def _next(self):
        """(with self.cv) the observation to pre-process now, waiting as needed; None when stopped."""
        while True:
            if self.stopped:
                return None
            todo = [u for u in self.urgent if id(u) not in self.results]  # (finished: its claim takes it)
            if todo:
                return todo[0]
            obs = self.target
            if (
                obs is not None
                and not self.urgent
                and not obs.claimed
                and not (self.done is not None and self.done[0] is obs)
                and not (self.failed is not None and self.failed[0] is obs)
            ):
                now = self.clock()
                at = self._start_at()
                if at <= now:
                    return obs
                self.cv.wait(min(at - now, 0.05))
                continue
            self.cv.wait()

    def _loop(self) -> None:
        """The worker; if it ever dies (a bug outside prepare), the speculator stops, so that every claim,
        waiting or later, returns None and its job computes the pre-processing itself (else that job would
        wait forever and the jit would stall once k jobs hung)."""
        try:
            self._work()
        except BaseException as e:  # noqa: BLE001 - reported, then the jobs go on without the speculator
            self.init_error = f"worker died: {type(e).__name__}: {e}"
            if self.log is not None:
                try:
                    self.log(f"spec-pre: {self.init_error}; speculation off, the jobs pre-process themselves")
                except Exception:  # noqa: BLE001 - logging only
                    pass
        finally:
            with self.cv:
                self.stopped = True
                self.cv.notify_all()

    def _work(self) -> None:
        try:
            if self.thread_init is not None:
                self.thread_init()
        except Exception as e:  # noqa: BLE001 - placement only
            self.init_error = f"{type(e).__name__}: {e}"
        if self.nthreads:  # this thread's OpenMP team = the jobs' (pick_threads); not skipped by a placement error
            import torch

            torch.set_num_threads(self.nthreads)
        while True:
            with self.cv:
                obs = self._next()
                if obs is None:
                    return
                self.working = obs
                self.n["started"] += 1
                t0 = self.clock()
            prep = err = None
            try:
                prep = self.prepare(obs, lambda o=obs: self._cancelled(o))
            except BaseException as e:  # noqa: BLE001 - the job computes it itself (and fails as it would)
                err = e
            with self.cv:
                t1 = self.clock()
                dur = t1 - t0
                self.working = None
                self.busy_s += dur
                if prep is None and err is None:
                    self.n["cancelled"] += 1
                    self.wasted_s += dur
                elif err is not None:
                    self.n["failed"] += 1
                else:
                    self.n["completed"] += 1
                    self.est = dur if self.n_est == 0 else (1 - self.alpha) * self.est + self.alpha * dur
                    self.n_est += 1
                if obs in self.urgent:  # a job waits for exactly this one
                    if prep is not None or err is not None:
                        self.results[id(obs)] = (prep, err, t1, dur)
                elif prep is not None:
                    if self.done is not None:  # finished but never claimed (a newer one came, or a reset)
                        self.n["unclaimed"] += 1
                        self.wasted_s += self.done[3]
                    self.done = (obs, prep, t1, dur)
                elif err is not None:
                    self.failed = (obs, err)
                self.cv.notify_all()


def install_spec_pre(server, rt, *, mode: str = "jit", guard_s: float = 0.010, thread_init=None,
                     nthreads: int | None = None) -> SpecPre:  # fmt: skip
    """S on a jit-patched LeRobot PolicyServer whose policy (and list runtime rt) was just loaded: the policy
    hooks, a new SpecPre (the previous one stopped), and once per server the scheduler's offer / reset
    wrapped so that every LazyObservation the jit accepts is offered to the speculator too."""
    from fpga.board import fast_host as FH

    old = getattr(server, "_fpga_spec", None)
    if old is not None:
        old.stop()
    if getattr(server, "_fpga_pre_lock", None) is None:  # make_spec_prepare / fast_host._predict_action_chunk
        server._fpga_pre_lock = threading.Lock()
    policy = server.policy
    orig_pi, orig_ps = install_prepared_hooks(policy)
    jit = server._jit

    def take_time() -> float:
        with jit.cv:
            return jit.core.take_time(jit.clock())

    log = getattr(server, "logger", None)
    spec = SpecPre(make_spec_prepare(server, policy, rt, orig_pi, orig_ps), take_time=take_time, mode=mode,
                   guard_s=guard_s, est_s=jit.core.pre_est, thread_init=thread_init, nthreads=nthreads,
                   deliver=FH.deliver_prepared, log=log.info if log else None, clock=jit.clock)  # fmt: skip
    server._fpga_spec = spec
    if not getattr(jit, "_fpga_spec_wrapped", False):
        real_offer, real_reset = jit.offer, jit.reset

        def offer(obs):
            sp = getattr(server, "_fpga_spec", None)
            lazy = sp is not None and isinstance(obs, LazyObservation)
            if lazy:
                obs.spec = sp  # before the jit sees it: its job may take it at once
            ok = real_offer(obs)
            if ok and lazy:
                sp.offer(obs)
            return ok

        def reset():
            real_reset()
            sp = getattr(server, "_fpga_spec", None)
            if sp is not None:
                sp.reset()

        jit.offer, jit.reset = offer, reset
        jit._fpga_spec_wrapped = True
    return spec
