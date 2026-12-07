"""--copy-cuts (serve_policy_fpga.py, with --fast-host --fast-pre): fewer copies and fewer FRESH allocations of the
observation's camera frames and their intermediate tensors on the board's ARM, with the same bytes in the arena.

Why allocations: on the A53 + glibc a fresh multi-MB tensor is usually new pages (mmap, or a heap top that glibc
trimmed back to the kernel), so its first write takes a page fault per 4 KB plus the kernel's zero fill: an extra
write pass over DDR while the FPGA runs (build/brief/l10/board_qos_probes.md section 3: ARM copy traffic inflates
F by ~24 M cycles per GB/s) and time on the pre-processing's critical path. The board's own micro numbers show
it: `img * 2.0 - 1.0` on one 0.79 MB camera image costs 0.69 ms on the board vs 0.018 ms on the laptop (38x),
against 7-14x for the compute-bound steps (build/brief/board/results/host_micro.log, build/brief/ovh/results).

The trace, final server (--obs-socket --lazy-obs --fast-host --fast-pre --spec-pre jit [--split-start K]); frames
480x640x3 and 640x480x3 uint8 (921,600 B each), pickled TimedObservation 1,843,782 B:

  every RECEIVED observation (most are dropped by the jit's newest slot)
    R0  sshd: NIC -> sshd -> AES-GCM -> loopback write          another process: not here
    R1  fast_host.serve_obs_socket: sock.recv(n, MSG_WAITALL) into a NEW 1.84 MB bytes      -> L1 "recv"
    R2  lazy_obs.peek_header: memoryview reads, no copy
  the TAKEN observation (one per chunk; --spec-pre: in the speculator thread while the FPGA runs)
    T1  pickle.loads: each frame's in-band BINBYTES payload -> a new bytes (0.92 MB each)   not cut (needs an
        out-of-band protocol-5 wire format from the client)
    T2  P1 lazy_obs.unit_float_chw: HWC -> CHW uint8 copy (new 0.92 MB per camera)          -> L2 "frames"
    T3  P1 torch.div(u8, 255, out=a NEW float32 3.69 MB per camera)                         -> L2 "frames"
    T4  preprocessor: no image copy (rename / batch / device / IDENTITY normalizer pass the tensors on)
    T5  SmolVLA prepare_images -> resize_with_pad: F.interpolate -> new [1,3,192,256] (0.59 MB) -> L3 "images"
    T6    F.pad -> new [1,3,256,256] (0.79 MB): zero fill + copy                            -> L3 "images"
    T7    img * 2.0 -> new 0.79 MB;  T8  - 1.0 -> new 0.79 MB                               -> L3 "images"
    T9  P4 lazy_obs.im2col: torch.stack of the permuted views -> new [2,256,768] f32 1.57 MB -> L4 "im2col"
    T10 P4 lazy_obs.quant_rows_f: x.abs() -> new 1.57 MB temporary for the row amax         -> L5 "amax"
    T11   div_ / round_ / clamp_ in place                                                    kept
    T12 --spec-pre pack_inputs(int16=True): q.to(int16) -> new 0.79 MB                      -> L6 "pack"
    T13 write_packed: int16 rows into the CMA arena at the slot pitch (what the FPGA reads)  kept (the input)
    T14 the cache flush of the arena's 841 KB of inputs                                      kept

Pieces (each installed only if the function it stands in for is the version mirrored here: lazy_obs.DIGESTS
style source digests, plus a value self-check at install; else left alone and the reason printed):
  L1 recv    the observation socket's payload recv_into a pooled bytearray (same bytes; only with --lazy-obs,
             whose SendObservations keeps it as LazyObservation.data until the unpickle or the drop)
  L2 frames  P1's CHW uint8 copy and its float32 quotient into pooled tensors (the same copy_ / div kernels)
  L3 images  prepare_images: interpolate into a pooled tensor (the out= overload of the very
             upsample_bilinear2d F.interpolate calls), then the padded image written as (interp * 2.0) - 1.0 into
             its region of a pooled [1,3,256,256] and the pad as -1.0 (= (0 * 2.0) - 1.0 exactly): the same IEEE
             ops per element as F.pad -> * 2.0 -> - 1.0, no F.pad copy, three fewer allocations per camera
  L4 im2col  torch.stack(out=pooled): the same copy into a reused buffer
  L5 amax    the row amax |x| as max(|max x|, |min x|) from an amax and an amin pass (exact: the element of
             largest magnitude is the row's max or its min; +0.0 for a zero row as abs gives), no |x| temporary;
             any non-finite row maximum -> the original x.abs().amax (bit for bit in every case)
  L6 pack    --spec-pre's pack_inputs keeps the rounded float32 rows (as --fast-pre's own writer does): the
             arena copy converts them to int16 (exact: integral values in +-32767), no int16 temporary
  L7 malloc  (opt-in by name, not in "all"; Linux glibc) after each policy load: malloc_trim(0), then
             M_MMAP_THRESHOLD 32 MB / M_TRIM_THRESHOLD 64 MB so freed blocks stay mapped for the next chunk
             (every allocation in the process, not just the pooled ones); before a reload: back to 128 KB /
             128 KB (the load's 2.4 GB peak must return its memory). Allocation policy only.

Pool rule (TensorPool / BytesPool): a buffer is handed out again only when NOTHING else uses it: for a tensor, no
Python reference to the pooled object but the pool's, and its storage's use count back at its baseline (every
view, e.g. the unsqueeze(0) the observation dict holds, or a numpy array of it counts); for a bytearray, no
reference but the pool's (a memoryview export counts). Every hand-out is a NEW view object (identity checks such
as --spec-pre's `is` matching never see an old result). A busy pool allocates a fresh buffer (today's behaviour),
so no timing can make a result change under its owner: only the allocation is reused, never live data.

Default (no --copy-cuts): nothing here is installed. fpga/board/test_lean_pre.py checks every piece bit for bit
against the current path, the whole server chain's arena bytes, and the pool's ownership rule;
build/brief/l15/copycuts/copy_cuts_bench.py times every copy (laptop or board) and runs the same byte checks."""

from __future__ import annotations

import sys
import threading

PIECES = ("recv", "frames", "images", "im2col", "amax", "pack")  # "all"
OPTIONAL = ("malloc",)  # only by name

# source digests (lazy_obs.source_digest) of the functions each piece stands in for, as mirrored here
DIGESTS = {
    "fast_host._recv_exact": "7e88943b1ea73bcf",
    "fast_host.serve_obs_socket": "1270f497c3ab68f1",
    "lazy_obs.unit_float_chw": "94cce63129053ca9",
    "lazy_obs.im2col": "7aae0224085b9fe0",
    "lazy_obs.quant_rows_f": "345c226fa9646394",
    "lazy_obs.pack_inputs": "0d2237dd1fecea7f",
    "SmolVLAPolicy.prepare_images": "8f2824a60e65f702",  # LeRobot 0.6.2 (psamin's fork)
    "vla_utils.resize_with_pad": "c1714aa355d0d294",
}

RECV_MIN = 64 * 1024  # payloads below this keep fast_host's _recv_exact (magic, lengths, acks)


def parse_pieces(spec: str | None) -> tuple[str, ...]:
    """'all' / 'all,malloc' / 'frames,images' -> the pieces, in PIECES + OPTIONAL order; ValueError otherwise."""
    if not spec:
        return ()
    want = set()
    for it in filter(None, (s.strip() for s in spec.split(","))):
        if it == "all":
            want |= set(PIECES)
        elif it in PIECES or it in OPTIONAL:
            want.add(it)
        else:
            raise ValueError(f"--copy-cuts: unknown piece {it!r} (all, {', '.join(PIECES + OPTIONAL)})")
    return tuple(p for p in PIECES + OPTIONAL if p in want)


def _same(name: str, fn) -> bool:
    from fpga.board.lazy_obs import source_digest

    try:
        return bool(DIGESTS.get(name)) and source_digest(fn) == DIGESTS[name]
    except (OSError, TypeError):
        return False


# ================================================================ pools
def _storage_use_count():
    import torch

    return getattr(torch._C, "_storage_Use_Count", None)


class TensorPool:
    """Contiguous tensors reused by (shape, dtype), handed out only while nothing else uses them (module doc)."""

    log_every = 0  # print stats_line() every this many hand-outs (install_server sets ~20 chunks' worth)

    def __init__(self, depth: int = 6):  # both cameras share a key: 2 per chain, 3 chains (2 in flight + a speculation)
        self.depth = depth
        self.lock = threading.Lock()
        self.slots: dict = {}  # (numel, dtype) -> [[1-D tensor, its _counts baseline], ...]
        self.n = {"reused": 0, "fresh": 0, "busy_fresh": 0}
        self.usecount = _storage_use_count()

    def _counts(self, ent) -> tuple:
        """(Python references to the pooled tensor, Python references to its storage object, the storage's use
        count), each measured the same way every time (the baselines come from this very function at insertion,
        so the interpreter's own temporaries and torch's preserved storage wrapper are in both)."""
        r0 = sys.getrefcount(ent[0])
        w = ent[0].untyped_storage()
        return (r0, sys.getrefcount(w), self.usecount(w._cdata))

    def _free(self, ent) -> bool:
        """Nothing but the pool uses ent's tensor: (1) no Python reference to it but the slot (a view's _base is
        one), (2) no Python reference to its storage object but ours, (3) the storage's use count (every
        TensorImpl on it: views, numpy-backed tensors, ...) at its baseline. Any other value: busy."""
        if sys.getrefcount(ent[0]) != ent[1][0]:  # the cheap test first (a live view holds its _base)
            return False
        return self._counts(ent) == ent[1]

    takes = 0

    def take(self, shape, dtype):
        """A contiguous tensor of this shape / dtype: a new view of a free pooled 1-D buffer of the same element
        count (same-size temporaries share one, e.g. both cameras' uint8 copies: on the laptop that buffer stays
        cache-hot and the pooled path beats fresh allocations; separate buffers per shape lost to them), else
        a new tensor."""
        import math

        import torch

        shape = tuple(shape)
        key = (math.prod(shape), dtype)
        if self.log_every:
            self.takes += 1
            if self.takes % self.log_every == 0:
                try:
                    print(stats_line(), flush=True)
                except Exception:  # noqa: BLE001 - logging only
                    pass
        with self.lock:
            lst = self.slots.setdefault(key, [])
            if self.usecount is not None:
                for ent in lst:
                    if self._free(ent):
                        self.n["reused"] += 1
                        return ent[0].view(shape)
            if self.usecount is None or len(lst) >= self.depth:
                self.n["busy_fresh" if lst else "fresh"] += 1
                return torch.empty(shape, dtype=dtype)
            ent = [torch.empty(key[0], dtype=dtype), None]
            ent[1] = self._counts(ent)  # nothing but the pool holds it yet: the baseline
            lst.append(ent)
            self.n["fresh"] += 1
            return ent[0].view(shape)

    def held_bytes(self) -> int:
        with self.lock:
            return sum(e[0].numel() * e[0].element_size() for lst in self.slots.values() for e in lst)


class BytesPool:
    """bytearrays reused by exact size, handed out only while nothing but the pool references them."""

    def __init__(self, depth: int = 8):
        self.depth = depth
        self.lock = threading.Lock()
        self.slots: dict = {}  # n -> [bytearray, ...]
        self.n = {"reused": 0, "fresh": 0, "busy_fresh": 0}
        probe = [bytearray(1)]
        i = 0
        # the free count (the list + getrefcount's argument: 2 on CPython 3.12), measured as take() measures
        # it, not assumed: an interpreter that counts one less would otherwise hand out a held buffer
        self.free_refs = sys.getrefcount(probe[i])

    def take(self, n: int) -> bytearray:
        with self.lock:
            lst = self.slots.setdefault(n, [])
            for i in range(len(lst)):
                if sys.getrefcount(lst[i]) == self.free_refs:
                    self.n["reused"] += 1
                    return lst[i]
            b = bytearray(n)
            if len(lst) >= self.depth:
                self.n["busy_fresh"] += 1
                return b
            lst.append(b)
            self.n["fresh"] += 1
            return b


TPOOL = TensorPool()
BPOOL = BytesPool()
STATE = {"pieces": (), "installed": [], "skipped": {}, "orig": {}}
ENABLED = [True]  # --copy-cuts-toggle: False -> every installed piece calls the function it stands in for


def start_toggle(flag_path: str, log_path: str | None = None, poll_s: float = 0.25, stop=None) -> threading.Thread:
    """--copy-cuts-toggle FLAGFILE: the installed pieces are on while FLAGFILE exists, off (the current code)
    while it does not; every switch is printed and appended to log_path as "YYYY-mm-dd HH:MM:SS cuts|nocuts"
    (the board's local time, build/brief/l10/jit_stats.py --toggles format). Each piece is bit-exact by itself,
    so a chunk that spans a switch is too. For an in-process A/B (same load, no policy reload)."""
    import os
    import time

    def loop():
        last = None
        while stop is None or not stop.is_set():
            on = os.path.exists(flag_path)
            if on != last:
                ENABLED[0], last = on, on
                line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {'cuts' if on else 'nocuts'}"
                print(f"--copy-cuts-toggle: {line}", flush=True)
                if log_path:
                    try:
                        with open(log_path, "a", encoding="utf-8") as f:
                            print(line, file=f)
                    except OSError:
                        pass
            time.sleep(poll_s)

    ENABLED[0] = os.path.exists(flag_path)
    th = threading.Thread(target=loop, name="copy-cuts-toggle", daemon=True)
    th.start()
    return th


# ================================================================ L1 recv
def _recv_exact_lean(orig):
    def _recv_exact(sock, n: int):
        """fast_host._recv_exact's n bytes, into a pooled bytearray for observation payloads (same bytes)."""
        if n < RECV_MIN or not ENABLED[0]:
            return orig(sock, n)
        import socket

        buf = BPOOL.take(n)
        flags = getattr(socket, "MSG_WAITALL", 0) if sock.gettimeout() is None else 0
        with memoryview(buf) as mv:
            got = 0
            while got < n:
                k = sock.recv_into(mv[got:], n - got, flags)
                if not k:
                    raise ConnectionError("observation socket closed")
                got += k
        return buf

    _recv_exact._lean = True
    _recv_exact._orig = orig
    return _recv_exact


# ================================================================ L2 frames
def unit_float_chw(a):
    """lazy_obs.unit_float_chw(a): the HWC -> CHW uint8 copy and float32(x) / 255 in one pass, into pooled
    tensors (the uint8 one is free again as soon as the quotient is written)."""
    o = STATE["orig"].get("unit_float_chw")
    if o is not None and not ENABLED[0]:
        return o(a)
    import torch

    src = torch.from_numpy(a).permute(2, 0, 1)
    u8 = TPOOL.take(src.shape, torch.uint8)
    u8.copy_(src)
    f = TPOOL.take(u8.shape, torch.float32)
    torch.div(u8, 255, out=f)
    return f


# ================================================================ L3 images
def resize_pad_affine(img, height: int, width: int):
    """resize_with_pad(img, height, width, pad_value=0) * 2.0 - 1.0 (SmolVLA's prepare_images per image) for a
    contiguous float32 (b, c, h, w) CPU tensor, into pooled tensors."""
    import torch

    if img.ndim != 4:
        raise ValueError(f"(b,c,h,w) expected, but got {img.shape}")
    b, c, current_height, current_width = img.shape
    out_dtype = torch.float32
    if current_height == height and current_width == width:  # resize_with_pad returns img itself
        out = TPOOL.take(img.shape, out_dtype)
        torch.mul(img, 2.0, out=out)
        out.sub_(1.0)
        return out
    ratio = max(current_width / width, current_height / height)
    resized_height = int(current_height / ratio)
    resized_width = int(current_width / ratio)
    interp = TPOOL.take((b, c, resized_height, resized_width), out_dtype)
    # F.interpolate(img, size=(rh, rw), mode="bilinear", align_corners=False) is this call without out=
    torch._C._nn.upsample_bilinear2d(img, [resized_height, resized_width], False, None, None, out=interp)
    pad_height = max(0, height - resized_height)
    pad_width = max(0, width - resized_width)
    out = TPOOL.take((b, c, resized_height + pad_height, resized_width + pad_width), out_dtype)
    if pad_height:
        out[:, :, :pad_height, :].fill_(-1.0)  # F.pad's 0.0, then * 2.0 - 1.0
    if pad_width:
        out[:, :, pad_height:, :pad_width].fill_(-1.0)
    region = out[:, :, pad_height:, pad_width:]
    torch.mul(interp, 2.0, out=region)
    region.sub_(1.0)
    return out


def _lean_image_ok(img) -> bool:
    import torch

    return (
        type(img) is torch.Tensor
        and img.dtype == torch.float32
        and img.device.type == "cpu"
        and img.layout == torch.strided
        and img.ndim == 4
        and not img.requires_grad
        and img.is_contiguous()
        and img.numel() > 0
    )


def _prepare_images_lean(policy, orig):
    def prepare_images(batch):
        """The cut while ENABLED (--copy-cuts-toggle), else the policy's own."""
        return cut(batch) if ENABLED[0] else orig(batch)

    def cut(batch):
        """SmolVLAPolicy.prepare_images with resize_pad_affine per present image; anything it does not cover
        (empty cameras to add, padding masks, other dtypes / layouts, no resize config) is the policy's own."""
        import torch

        cfg = policy.config
        rs = cfg.resize_imgs_with_padding
        present = [key for key in cfg.image_features if key in batch]
        missing = [key for key in cfg.image_features if key not in batch]
        if not present or rs is None or (missing and cfg.empty_cameras > 0):
            return orig(batch)
        imgs = []
        for key in present:
            if f"{key}_padding_mask" in batch:
                return orig(batch)
            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]
            if not _lean_image_ok(img):
                return orig(batch)
            imgs.append(img)
        images, img_masks = [], []
        for img in imgs:
            out = resize_pad_affine(img, rs[1], rs[0])  # (width, height) stored; (height, width) passed
            images.append(out)
            img_masks.append(torch.ones(out.shape[0], dtype=torch.bool, device=out.device))
        return images, img_masks

    prepare_images._lean = True
    prepare_images._orig = orig
    prepare_images._cut = cut  # the self-check tests this even while the toggle has the cuts off
    return prepare_images


def images_self_check(policy, orig, lean, seeds=(0, 1)) -> bool:
    """lean vs the policy's own prepare_images on random [0, 1] frames of every configured image feature shape
    (and with the last one missing), bit for bit, same dtype / shape / strides; masks equal. The cut itself
    (lean._cut) is tested whatever ENABLED is: a policy loaded while --copy-cuts-toggle has the cuts off
    (board_ab.sh serve starts so) must not install an unchecked cut that the toggle turns on later."""
    import torch

    lean = getattr(lean, "_cut", lean)
    ok = True
    feats = policy.config.image_features
    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        full = {k: torch.rand((1, *f.shape), generator=g) for k, f in feats.items()}
        full[next(iter(full))][0, 0, 0, :3] = torch.tensor([0.0, 1.0, 0.5])
        cases = [full]
        if len(full) > 1:
            cases.append({k: v for i, (k, v) in enumerate(full.items()) if i < len(full) - 1})
        for batch in cases:
            with torch.no_grad():
                a_i, a_m = orig(dict(batch))
                b_i, b_m = lean(dict(batch))
            ok &= len(a_i) == len(b_i) and len(a_m) == len(b_m)
            for x, y in zip(a_i, b_i):
                ok &= x.dtype == y.dtype and x.shape == y.shape and x.stride() == y.stride()
                ok &= bool(torch.equal(x, y)) and x.numpy().tobytes() == y.numpy().tobytes()
            for x, y in zip(a_m, b_m):
                ok &= x.dtype == y.dtype and bool(torch.equal(x, y))
    return bool(ok)


def install_policy(policy) -> str:
    """L3 on a loaded policy (an instance attribute, under any --spec-pre / --split-start hook installed later;
    idempotent on a kept policy). Returns what happened."""
    if "images" not in STATE["pieces"]:
        return "images: off"
    if "images" in STATE["skipped"]:
        return f"images: not installed ({STATE['skipped']['images']})"
    cur = vars(policy).get("prepare_images")
    c = cur
    while c is not None and (getattr(c, "_spec_pre", False) or getattr(c, "_split_start", False)):
        c = c._orig
    if c is not None and getattr(c, "_lean", False):
        return "images: installed (kept policy)"
    if cur is not None:
        return "images: not installed (prepare_images already wrapped by something else)"
    if not all(hasattr(policy, n) for n in ("config", "prepare_images")) or not hasattr(policy.config, "image_features"):
        return "images: not installed (not SmolVLA's interface)"
    orig = policy.prepare_images
    lean = _prepare_images_lean(policy, orig)
    try:
        ok = images_self_check(policy, orig, lean)
    except Exception as e:  # noqa: BLE001 - never risk the values
        return f"images: not installed (self-check raised {type(e).__name__}: {e})"
    if not ok:
        return "images: not installed (self-check: not bit-equal on this torch)"
    policy.prepare_images = lean
    return "images: installed (self-check bit-equal)"


# ================================================================ L4 im2col, L5 amax, L6 pack
def im2col(images):
    """lazy_obs.im2col(images) into a pooled buffer."""
    o = STATE["orig"].get("im2col")
    if o is not None and not ENABLED[0]:
        return o(images)
    import torch

    v = [im[0].float().reshape(3, 16, 16, 16, 16).permute(1, 3, 0, 2, 4) for im in images]
    out = TPOOL.take((len(v), 16, 16, 3, 16, 16), torch.float32)
    torch.stack(v, out=out)
    return out.reshape(len(images), 256, 768)


def quant_rows_f(x, inplace: bool = False):
    """lazy_obs.quant_rows_f(x, inplace) with the row amax |x| from row max and min reads (no |x| temporary)."""
    o = STATE["orig"].get("quant_rows_f")
    if o is not None and not ENABLED[0]:
        return o(x, inplace)
    import torch

    from fpga.board.lazy_obs import _contract

    K = _contract()

    x = x.float()
    tiny = torch.tensor(float(K.TINY), dtype=torch.float32)
    qmax = torch.tensor(float(K.C.QMAX), dtype=torch.float32)
    # two read passes, no write: torch.aminmax gives the same values but is ~3x slower (unvectorized on x86)
    a = torch.maximum(x.amax(dim=-1, keepdim=True).abs(), x.amin(dim=-1, keepdim=True).abs())
    if not bool(torch.isfinite(a).all()):  # inf / NaN rows: the original computation, bit for bit
        a = x.abs().amax(dim=-1, keepdim=True)
    s = torch.maximum(a, tiny) / qmax
    s = torch.where(a == 0, torch.ones_like(s), s)
    t = x.div_(s) if inplace else x / s
    t.round_()
    t.clamp_(-qmax, qmax)
    return t, s[..., 0]


def _pack_inputs_lean(orig):
    def pack_inputs(prog, images, lang_tokens, lang_masks, state, int16: bool = True) -> dict:
        """lazy_obs.pack_inputs with the patch rows kept as rounded float32 (write_packed converts them)."""
        return orig(prog, images, lang_tokens, lang_masks, state, int16=int16 if not ENABLED[0] else False)

    pack_inputs._lean = True
    pack_inputs._orig = orig
    return pack_inputs


# ================================================================ L7 malloc
M_TRIM_THRESHOLD, M_MMAP_THRESHOLD = -1, -3
MALLOC_SERVE = {"mmap_threshold": 32 << 20, "trim_threshold": 64 << 20}
MALLOC_LOAD = {"mmap_threshold": 128 << 10, "trim_threshold": 128 << 10}


def malloc_mode(mode: str) -> str:
    """'serve' (after a policy load: trim, then keep freed blocks) or 'load' (before a reload: glibc's initial
    thresholds, static). Linux glibc only; no-op elsewhere."""
    if "malloc" not in STATE["pieces"]:
        return "malloc: off"
    if not sys.platform.startswith("linux"):
        return "malloc: not Linux (off)"
    if mode == "load" and STATE.get("malloc") != "serve":
        return "malloc: glibc's own thresholds for this load (nothing set yet)"
    import ctypes

    try:
        libc = ctypes.CDLL("libc.so.6")
    except OSError as e:
        return f"malloc: no glibc ({e})"
    v = MALLOC_SERVE if mode == "serve" else MALLOC_LOAD
    trimmed = libc.malloc_trim(0) if mode == "serve" else None
    r1 = libc.mallopt(M_MMAP_THRESHOLD, v["mmap_threshold"])
    r2 = libc.mallopt(M_TRIM_THRESHOLD, v["trim_threshold"])
    STATE["malloc"] = mode
    return (f"malloc: {mode} (M_MMAP_THRESHOLD {v['mmap_threshold']} -> {r1}, M_TRIM_THRESHOLD"
            f" {v['trim_threshold']} -> {r2}{'' if trimmed is None else f', malloc_trim {trimmed}'})")  # fmt: skip


# ================================================================ install (module-level pieces)
def _check_frames_quick() -> bool:
    import numpy as np
    import torch

    from fpga.board import lazy_obs as L

    orig = STATE["orig"].get("unit_float_chw", L.unit_float_chw)
    ok = True
    for h, w in ((480, 640), (640, 480)):
        base = np.arange(h * w * 3, dtype=np.int64)
        for o in (0, 85, 170, 255):
            a = ((base + o) % 256).astype(np.uint8).reshape(h, w, 3)
            x, y = orig(a), unit_float_chw(a)
            ok &= x.dtype == y.dtype and x.shape == y.shape and x.stride() == y.stride() and bool(torch.equal(x, y))
    return bool(ok)


def _check_quant_quick() -> bool:
    import torch

    from fpga.board import fast_host as FH
    from fpga.board import lazy_obs as L

    orig = STATE["orig"].get("quant_rows_f", L.quant_rows_f)
    g = torch.Generator().manual_seed(3)
    ok = True
    for c in (torch.rand(2, 256, 768, generator=g) * 2 - 1, FH._edge_rows(torch).reshape(1, -1, 768)):
        for inplace in (False, True):
            (qa, sa), (qb, sb) = orig(c.clone(), inplace), quant_rows_f(c.clone(), inplace)
            ok &= bool(torch.equal(qa, qb)) and qa.numpy().tobytes() == qb.numpy().tobytes()
            ok &= sa.numpy().tobytes() == sb.numpy().tobytes()
    return bool(ok)


def _check_im2col_quick() -> bool:
    import torch

    from fpga.board import lazy_obs as L

    orig = STATE["orig"].get("im2col", L.im2col)
    g = torch.Generator().manual_seed(4)
    ims = [torch.rand(1, 3, 256, 256, generator=g) * 2 - 1 for _ in range(2)]
    x, y = orig(ims), im2col(ims)
    return bool(x.shape == y.shape and x.stride() == y.stride() and torch.equal(x, y))


def install_server(pieces, ps=None, lazy_obs_on: bool = True) -> list[str]:
    """L1 (fast_host._recv_exact), L2 / L4 / L5 / L6 (lazy_obs module functions, looked up at call time by
    --fast-pre's P1 / P4, the speculator and split_start) for the pieces asked; L3 is per policy
    (install_policy), L7 per load (malloc_mode). Returns what was installed / skipped."""
    from fpga.board import fast_host as FH
    from fpga.board import lazy_obs as L

    STATE["pieces"] = tuple(pieces)
    if ps is not None:  # the server: the pools' counters in its log every ~30 chunks (9 hand-outs per chunk)
        TPOOL.log_every = 300
    done = []

    def skip(name, why):
        STATE["skipped"][name] = why
        done.append(f"{name}: not installed ({why})")

    if _storage_use_count() is None and any(p in pieces for p in ("frames", "images", "im2col")):
        for p in ("frames", "images", "im2col"):
            if p in pieces:
                skip(p, "torch has no _storage_Use_Count: the pool cannot prove a buffer is free")
    if "recv" in pieces:
        f = FH._recv_exact
        if getattr(f, "_lean", False):
            done.append("recv: installed")
        elif not lazy_obs_on:
            skip("recv", "needs --lazy-obs (its SendObservations owns the payload)")
        elif not (_same("fast_host._recv_exact", f) and _same("fast_host.serve_obs_socket", FH.serve_obs_socket)):
            skip("recv", "fast_host's observation socket changed")
        else:
            FH._recv_exact = _recv_exact_lean(f)
            done.append("recv: payload recv_into a pooled buffer")
    table = (
        ("frames", "unit_float_chw", unit_float_chw, "lazy_obs.unit_float_chw", _check_frames_quick,
         "camera frames: CHW copy + float32 quotient into pooled tensors"),
        ("im2col", "im2col", im2col, "lazy_obs.im2col", _check_im2col_quick, "im2col into a pooled tensor"),
        ("amax", "quant_rows_f", quant_rows_f, "lazy_obs.quant_rows_f", _check_quant_quick,
         "row amax from max / min reads (no |x| temporary)"),
    )  # fmt: skip
    for piece, attr, lean, dname, check, what in table:
        if piece not in pieces or piece in STATE["skipped"]:
            continue
        cur = getattr(L, attr)
        if cur is lean:
            done.append(f"{piece}: installed")
            continue
        if not _same(dname, cur):
            skip(piece, f"{dname} changed")
            continue
        STATE["orig"][attr] = cur
        setattr(L, attr, lean)
        try:
            ok = check()
        except Exception as e:  # noqa: BLE001
            ok, what = False, f"self-check raised {type(e).__name__}: {e}"
        if not ok:
            setattr(L, attr, cur)
            skip(piece, "self-check: not bit-equal on this torch")
            continue
        done.append(f"{piece}: {what} (self-check bit-equal)")
    if "pack" in pieces:
        cur = L.pack_inputs
        if getattr(cur, "_lean", False):
            done.append("pack: installed")
        elif not _same("lazy_obs.pack_inputs", cur):
            skip("pack", "lazy_obs.pack_inputs changed")
        else:
            STATE["orig"]["pack_inputs"] = cur
            L.pack_inputs = _pack_inputs_lean(cur)
            done.append("pack: speculated patch rows kept float32 (the arena copy converts)")
    if "images" in pieces and "images" not in STATE["skipped"]:
        try:
            from lerobot.policies.common import vla_utils as V
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        except ImportError as e:
            skip("images", f"no SmolVLA ({e})")
        else:
            if not (_same("SmolVLAPolicy.prepare_images", SmolVLAPolicy.prepare_images)
                    and _same("vla_utils.resize_with_pad", V.resize_with_pad)):  # fmt: skip
                skip("images", "LeRobot's prepare_images / resize_with_pad changed")
            else:
                done.append("images: per policy load (resize into a pooled tensor, pad + x2-1 in one buffer)")
    if "malloc" in pieces:
        done.append("malloc: after each policy load" if sys.platform.startswith("linux") else "malloc: not Linux (off)")
    STATE["installed"] = done
    return done


def uninstall() -> None:
    """Undo install_server (tests); policies keep their instance hook (drop the policy)."""
    from fpga.board import fast_host as FH
    from fpga.board import lazy_obs as L

    if getattr(FH._recv_exact, "_lean", False):
        FH._recv_exact = FH._recv_exact._orig
    for attr in ("unit_float_chw", "im2col", "quant_rows_f", "pack_inputs"):
        if attr in STATE["orig"]:
            setattr(L, attr, STATE["orig"].pop(attr))
    STATE["pieces"], STATE["installed"], STATE["skipped"] = (), [], {}


def stats_line() -> str:
    t, b = TPOOL.n, BPOOL.n
    return (f"copy-cuts pools: tensors reused {t['reused']}, fresh {t['fresh']}, busy {t['busy_fresh']}"
            f" ({TPOOL.held_bytes() / 1e6:.1f} MB held); receive buffers reused {b['reused']}, fresh {b['fresh']},"
            f" busy {b['busy_fresh']}")  # fmt: skip
