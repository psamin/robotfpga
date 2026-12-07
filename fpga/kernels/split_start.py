"""Split-camera start (contract_plan OPT["split_start"] = K, default 0 = off): the vision encoder's patch embedding
and its first K layers per camera, so the FPGA can start as soon as camera 1's inputs are in the arena.

The default list runs every vision record on both images at once: the patch GEMM and the V^T quantizer with B = 2
(item b = image b), the attention GEMM / SOFTMAX with B = 24 (item b = head b // 2 of image b % 2), and every
row record (NORM, QUANT_X, QUANT_W, the weight GEMMs) on N = 512 rows (rows 256 i .. 256 i + 255 = image i).
Every one of those records computes each item / row independently of the others (per-row quantizer scales,
per-row norms, per-row softmax, integer GEMM accumulation with a per-element FP32 epilogue), so it is the same
bytes as one record per image on that image's items / rows. split() therefore rewrites the patch record and
the records of vision layers 0..K-1 as

    camera 0's copies (patch, layers 0..K-1, with pv0)  |  NOP + F_YIELD  |  camera 1's copies (with pv1)

followed by the rest of the list unchanged (vision layers K..11 on both images, post_ln, connector, ...). The
host writes camera 0's patch rows, starts the list, writes camera 1's patch rows (and the state, language rows
and noise) while camera 0's records run, and restarts the list at the record after the yield. Nothing is
allocated or moved: every copy addresses exactly the bytes of its camera inside the default list's buffers
(the same arena layout), and every record after camera 1's last copy is the default list's record. A camera
copy keeps its source record's slot strides where the copy has B = 1 (they are not used), so the host's input
writers (Program._put_qin, lazy_obs.write_packed: item b at A + b x stride) write the same addresses.

Notes: a copy is "vision:<name>@c<camera>" (build_smolvla._identify counts each camera's layers on its own),
the yield is "vision:split_yield". Tags are renumbered (tag = index, as the default list's).

fpga/kernels/test_split_start.py checks it: off is the default list byte for byte; on, the list is valid and
every record past the split is the default one; and the golden executor (sequencer/exec_ref.py, the kernels'
emulators) leaves the same memory image after the first joint vision layer as the default list on random
weights and inputs."""

from __future__ import annotations

from contract import C, Cmd, Slot

IMGS, V_T = 2, 256  # contract_plan: images per chunk, tokens per image
NV = IMGS * V_T
YIELD_NOTE = "vision:split_yield"
ITEM_SPLIT = {"patch", "v", "qk", "softmax"}  # B = IMGS x heads, item b belongs to image b % IMGS
ROW_SPLIT = {"ln1", "qkv", "q", "k", "o.in", "o", "ln2", "fc1", "gelu.qx", "gelu", "fc2"}  # N = 512 rows
PER_IMAGE = {"pv0": 0, "pv1": 1}  # already one record per image (B = heads)


def camera_of(note: str) -> int | None:
    """The camera of a split copy's note ("vision:qkv@c1" -> 1), None for any other record."""
    base, sep, cam = note.partition("@c")
    return int(cam) if sep and base.startswith("vision:") else None


def base_name(note: str) -> str:
    """The note's record name without the camera suffix ("vision:qkv@c1" -> "qkv")."""
    return note.split(":", 1)[1].partition("@c")[0]


def _moved(s: Slot, by: int) -> Slot:
    return Slot(s.addr + by, s.pitch, s.stride)


def item_copy(c: Cmd, cam: int) -> Cmd:
    """Camera cam's items of a record whose item b belongs to image b % IMGS: B / IMGS items from item cam, every
    strided slot moved by cam items and its stride x IMGS (a copy with B = 1 keeps the stride, unused)."""
    assert c.B % IMGS == 0, (c.note, c.B)
    b = c.B // IMGS
    s = {}
    for n, sl in c.s.items():
        if sl.stride == 0:  # shared by every item (weights, the position table)
            s[n] = sl
        else:
            s[n] = Slot(sl.addr + cam * sl.stride, sl.pitch, sl.stride * IMGS if b > 1 else sl.stride)
    return Cmd(c.op, c.flags, 0, c.M, c.K, c.N, b, s, dict(c.p), c.note, c.hpr)


def row_copy(c: Cmd, cam: int) -> Cmd:
    """Camera cam's rows (N / IMGS from row cam x N / IMGS) of a B = 1 record on both images' rows."""
    assert c.B == 1 and c.N == NV, (c.note, c.B, c.N)
    n0 = cam * V_T
    p = dict(c.p)
    if p.get(C.P_NP):
        assert p[C.P_NP] == c.N, (c.note, p[C.P_NP])
        p[C.P_NP] = V_T
    s = {}
    for n, sl in c.s.items():
        if c.op == C.OP_GEMM:
            assert not c.par(C.P_SEGC), c.note  # no C row groups in the vision records
            if n in ("B", "E", "G"):  # weights, s_row, bias: every row
                s[n] = sl
            elif n == "F":  # s_tok, one FP32 per row
                s[n] = _moved(sl, 4 * n0)
            else:  # A (X rows), C (Y rows), D (addend rows)
                assert sl.pitch, (c.note, n)
                s[n] = _moved(sl, n0 * sl.pitch)
        elif n == "E":  # NORM gamma | beta
            assert c.op == C.OP_NORM, c.note
            s[n] = sl
        elif n == "F":  # per-row scales (+ j x P_SEGF per segment)
            s[n] = _moved(sl, 4 * n0)
        elif n == "C" and c.op == C.OP_QUANT_W:  # KW tiling: rows of 32-row group g at + g x seg x 16
            seg = c.par(C.P_SEG) or c.K
            assert n0 % 32 == 0
            s[n] = _moved(sl, (n0 // 32) * seg * 16)
        else:  # A / C rows (QUANT_X's per-head C segments at + j x P_SEGC keep it)
            assert sl.pitch, (c.note, n)
            s[n] = _moved(sl, n0 * sl.pitch)
    return Cmd(c.op, c.flags, 0, c.M, c.K, c.N // IMGS, c.B, s, p, c.note, c.hpr)


def camera_copy(c: Cmd, cam: int) -> Cmd | None:
    """Camera cam's copy of one vision record (None: a per-image record of the other camera)."""
    name = base_name(c.note)
    if name in PER_IMAGE:
        if PER_IMAGE[name] != cam:
            return None
        out = Cmd(c.op, c.flags, 0, c.M, c.K, c.N, c.B, dict(c.s), dict(c.p), c.note, c.hpr)
    elif name in ITEM_SPLIT:
        out = item_copy(c, cam)
    elif name in ROW_SPLIT:
        out = row_copy(c, cam)
    else:
        raise ValueError(f"split_start: no camera rule for {c.note}")
    out.note = f"{c.note}@c{cam}"
    return out


def split_range(cmds: list[Cmd], k: int) -> int:
    """The number of leading records split_start(cmds, k) replaces: the patch GEMM and vision layers 0..k-1."""
    assert cmds[0].note == "vision:patch" and cmds[0].op == C.OP_GEMM and cmds[0].B == IMGS, cmds[0].note
    ln1 = [i for i, c in enumerate(cmds) if c.note == "vision:ln1"]
    assert 1 <= k <= len(ln1), (k, len(ln1))
    if k < len(ln1):
        return ln1[k]
    return next(i for i, c in enumerate(cmds) if c.note == "vision:post_ln")


def split(cmds: list[Cmd], k: int) -> list[Cmd]:
    """The split-start list (see the module docstring); cmds: contract_plan's default list (before fuse_list)."""
    n = split_range(cmds, k)
    head = cmds[:n]
    assert all(c.note.startswith("vision:") for c in head)
    out = [x for c in head if (x := camera_copy(c, 0)) is not None]
    out.append(Cmd(C.OP_NOP, C.F_YIELD, 0, note=YIELD_NOTE))
    out += [x for c in head if (x := camera_copy(c, 1)) is not None]
    out += cmds[n:]
    for j, c in enumerate(out):
        c.tag = j
    return out


def yield_index(cmds: list[Cmd]) -> int:
    """The index of the split's NOP + F_YIELD (the list resumes at yield_index + 1 = camera 1's patch)."""
    return next(i for i, c in enumerate(cmds) if c.note == YIELD_NOTE)
