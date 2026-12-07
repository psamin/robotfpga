"""Cheaper LOCAL observation handoff, client -> policy server on the same machine (opt-in; default: nothing here
is installed). For the onboard client (fpga/board/onboard_client.py --obs-handoff scatter|shm) and
build/brief/ovh/fast_client_ovh.py; server side: serve_policy_fpga.py --obs-shm PORT. build/brief/l19/handoff.md
has the measurements; fpga/board/test_obs_handoff.py the checks.

Today (fast_host.py section T, --obs-socket) every SENT observation (two camera frames, 1.84 MB pickled) is copied
four times on the ARM, although the jit takes only about one in nine:
    1. pickle.dumps: ndarray.__reduce__ -> tobytes(), a new bytes per frame            1.84 MB
    2. pickle.dumps: those bytes memcpy'd into the pickler's output buffer             1.84 MB
    3. sock.sendall: user -> kernel socket buffers                                     1.84 MB
    4. server recv(n, MSG_WAITALL): kernel -> a new bytes                              1.84 MB
(+ pickle.loads' copy of each frame for the one observation the jit takes.)

Two levers here. Both hand the server's INSTALLED SendObservations (LeRobot's, or --lazy-obs) exactly the bytes
of the client's pickle.dumps(obs), so the server-side code and the TimedObservation it unpickles are the ones of
today's path:

  S. scatter (ScatterDumper; client only, the wire format of --obs-socket is unchanged, so it works against the
     server as it runs today): pickle.dumps(obs) as a LIST of chunks whose concatenation is byte for byte
     pickle.dumps(obs), with each large C-contiguous ndarray's payload being the array's own memory (no tobytes,
     no pickler buffer). How: a pickle.Pickler subclass writing to a collector; reducer_override gives numpy's
     own reduce tuple of the array (built from numpy's __reduce__ of an empty view of it, so the function, class
     and state layout are numpy's) with a placeholder bytes of the payload's length instead of tobytes(); the C
     pickler streams a bytes payload >= 64 KiB to the file object by reference (it never reads it), and the
     collector swaps the placeholder for the array's memory. Arrays that are small, non-contiguous, object-typed
     or subclasses take numpy's normal path (in-band copy, still the same bytes). The stream is compared with
     pickle.dumps(obs) on the first observations of every layout (verify_first); any difference or error
     switches the lever off for the rest of the run (the existing path from then on).
     The chunks then go to the --obs-socket connection in order (one sendmsg where the platform has it).
     Copies per sent observation: 3 and 4 only.
  M. shm (ObsShmClient / serve_obs_shm; needs the server flag): the chunks are written once into a slot of a
     shared-memory file the CLIENT creates (/dev/shm/fpgaobs-<pid>-<random>, mode 0600; the server runs as root
     and opens it read-only; a server that cannot open it refuses and the client falls back), and a 16-byte
     record (slot, sequence, length) goes over a small control connection. The server hands SendObservations a
     read-only bytes-like view of the slot (--lazy-obs: no copy; it unpickles from the slot only if the jit
     takes the observation) or a bytes copy of it (LeRobot's own SendObservations). Slot ownership: a slot the
     server still references (the jit's newest observation until it is taken or replaced) is listed in the
     "held" bitmap of every reply, and the client writes only slots that are not held (if none is, it asks for
     the bitmap again first); with no free slot, or on any error, that observation goes the next path.
     Copy per sent observation: one (frames -> slot). The name is unlinked once the server has mapped it, so a
     crash leaves no file (Linux); the memory goes when both ends unmap. The jit holds one observation (plus the
     one being unpickled), and the lowest free slot is used, so 4 slots (7.5 MB, touched once at the start) are
     plenty; the others stay cold.

Fallback chain per observation: shm -> scatter over --obs-socket -> the previously installed send_observation
(fast_host.patch_obs_socket: pickle.dumps + socket, then LeRobot's gRPC). The wire format of M is versioned
(SHM_MAGIC, SHM_VERSION in the hello); a server without --obs-shm, another version, a wrong port or a refused
segment all end in the fallback. A missing listener or a broken exchange is retried after retry_s (doubling to
60 s; SHM_GIVE_UP_AFTER failures in a row end the retries); a refusal or a hello nobody answers within
HELLO_TIMEOUT_S is not retried in the run. A scatter send that raises anything unexpected, or fails
SCATTER_GIVE_UP_AFTER times in a row with a transport error, is switched off for the run (today's send from then
on, that observation included): the new paths never stand between an observation and the path that worked.

Assumption (as for pickle.dumps today, only the window is longer by the send): a frame is not modified in place
while its observation is being sent. LeRobot's cameras and the emulated ones hand out a new array per frame.

The client side imports pickle / numpy / LeRobot only (no FPGA code)."""

from __future__ import annotations

import json
import os
import pickle  # nosec - LeRobot's transport is pickle already (localhost only)
import re
import struct
import sys
import threading
import time

FRAME_SIZE_TARGET = 64 * 1024  # pickle's own constant: a bytes payload >= this is streamed to the file by reference
SHM_MAGIC = b"FPGAOSH1"  # both directions once per connection (the --obs-socket magic is FPGAOBS1)
SHM_VERSION = 1
SHM_NAME = re.compile(r"fpgaobs-[0-9A-Za-z_.-]{1,80}\Z")
SHM_MAX_SLOTS = 64  # the reply's held bitmap is one u64
SHM_MAX_SLOT = 64 * 1024 * 1024  # bytes per slot (fast_host.OBS_SOCKET_MAX)
OP_OBS, OP_HELD = 1, 2  # an observation is in a slot / which slots does the server still reference?
ST_ACK, ST_NAK, ST_BAD = ord("k"), ord("e"), ord("x")  # SendObservations returned / raised / protocol error
_REC = struct.Struct("<BxHIQ")  # request: op, slot, seq, length; reply: status, slot, seq, held bitmap
ZERO_COPY_OK = sys.version_info >= (3, 12)  # SlotData is a PEP 688 buffer exporter (__buffer__)
HELLO_TIMEOUT_S = 3.0  # the shm hello's answer (the per-observation exchange keeps the client's timeout)
SHM_GIVE_UP_AFTER = 10  # failures in a row with no successful exchange between them (about 6 min of retries at
# the default retry_s: longer than a server restart): shm is off for the rest of the run
SCATTER_GIVE_UP_AFTER = 3  # transport errors of the scatter send in a row: the previous send path for the run
MAX_PLACEHOLDER_SIZES = 8  # distinct array sizes the scatter pickler keeps zero placeholders for

_NP = None


def _numpy():
    global _NP
    if _NP is None:
        import numpy

        _NP = numpy
    return _NP


def _fh():
    from fpga.board import fast_host

    return fast_host


# ================================================================ S. pickle.dumps(obj) as a scatter list
class _Sink:
    """The pickler's file object: keeps every write by reference (the pickler's own buffer flushes are new bytes
    objects; a large bytes payload is the payload object itself)."""

    __slots__ = ("chunks",)

    def __init__(self):
        self.chunks = []

    def write(self, b):
        self.chunks.append(b)


class _ScatterPickler(pickle.Pickler):
    def __init__(self, sink, owner):
        super().__init__(sink)  # the default protocol, as robot_client's pickle.dumps(obs)
        self.owner = owner
        self.plan = {}  # id(placeholder) -> the array's memory as a 1-D uint8 view
        self.used = {}  # payload size -> placeholders used in this dump

    def reducer_override(self, obj):
        np = _NP
        if type(obj) is not np.ndarray:
            return NotImplemented
        n = obj.nbytes
        if n < self.owner.min_bytes or obj.ndim < 1 or not obj.flags.c_contiguous or obj.dtype.hasobject:
            return NotImplemented  # numpy's own __reduce__ (tobytes): the same bytes, with the copies
        r = obj[:0].__reduce__()  # numpy's reduce of an empty view: (function, (class, (0,), b"b"), state)
        st = r[2] if len(r) == 3 else ()
        if len(st) != 5 or st[4] != b"" or st[3] is not False or r[1][0] is not np.ndarray:
            return NotImplemented  # another numpy layout: leave it to numpy
        k = self.used.get(n, 0)
        self.used[n] = k + 1
        pool = self.owner.placeholders.setdefault(n, [])
        while len(pool) <= k:  # one distinct object per array of a dump (the pickler memoizes bytes by identity)
            pool.append(bytes(n))
        self.plan[id(pool[k])] = obj.reshape(-1).view(np.uint8)
        # numpy's state: (version, shape, dtype, is_fortran, raw bytes); a C-contiguous array is never "fortran"
        return (r[0], r[1], (st[0], obj.shape, obj.dtype, False, pool[k]))


class ScatterDumper:
    """dumps(obj) -> (chunks, total): b"".join(chunks) == pickle.dumps(obj), len == total; a chunk is a bytes or
    the 1-D uint8 view of an ndarray's own memory (kept alive by obj; valid while obj's arrays are unchanged)."""

    def __init__(self, min_bytes: int = FRAME_SIZE_TARGET):
        _numpy()
        if pickle.DEFAULT_PROTOCOL >= 5:  # numpy's protocol-5 reduce is a PickleBuffer: not the layout mirrored here
            raise RuntimeError(f"pickle.DEFAULT_PROTOCOL {pickle.DEFAULT_PROTOCOL}: the scatter pickler mirrors protocol 4")
        self.min_bytes = max(int(min_bytes), FRAME_SIZE_TARGET)  # below it the pickler copies the payload itself
        self.placeholders: dict[int, list[bytes]] = {}
        self.arrays = 0  # arrays streamed from their own memory, all dumps

    def dumps(self, obj):
        sink = _Sink()
        p = _ScatterPickler(sink, self)
        p.dump(obj)
        chunks, plan = sink.chunks, p.plan
        total = hit = 0
        for i, c in enumerate(chunks):
            v = plan.get(id(c)) if type(c) is bytes else None
            if v is None:
                total += len(c)
            else:
                chunks[i] = v
                total += v.nbytes
                hit += 1
        if hit != len(plan):  # a payload the pickler copied into its buffer: the placeholder's zeros are in it
            raise RuntimeError(f"scatter pickle: {len(plan) - hit} of {len(plan)} array payloads were not streamed")
        self.arrays += hit
        if len(self.placeholders) > MAX_PLACEHOLDER_SIZES:  # ever-changing array sizes: do not keep a zero bytes of
            self.placeholders = {}  # each (review: 200 sizes held 95 MB); they are made again when needed
        return chunks, total


def chunk_layout(chunks) -> tuple:
    """What identifies a stream's layout for the self-check: the sizes of the zero-copy chunks, in order."""
    return tuple(c.nbytes for c in chunks if type(c) is not bytes)


def send_all(sock, bufs) -> None:
    """Every buffer of bufs, in order, on a connected stream socket: sendmsg (one system call per pass; a
    socket with a timeout sends what fits and is called again) where the platform has it, else sendall per
    buffer with the small ones joined."""
    if hasattr(sock, "sendmsg"):
        views = [memoryview(b) for b in bufs if len(b)]
        i = 0
        while i < len(views):
            n = sock.sendmsg(views[i : i + 64])
            if n <= 0:
                raise ConnectionError("observation socket closed")
            while n:
                ln = views[i].nbytes
                if n >= ln:
                    n -= ln
                    i += 1
                else:
                    views[i] = views[i][n:]
                    n = 0
        return
    small = []
    for b in bufs:
        if len(b) < 4096:
            small.append(b)
            continue
        if small:
            sock.sendall(b"".join(small))
            small = []
        sock.sendall(b)
    if small:
        sock.sendall(b"".join(small))


# ================================================================ M. shared-memory slots
def default_shm_dir() -> str:
    if os.path.isdir("/dev/shm"):
        return "/dev/shm"
    import tempfile

    return tempfile.gettempdir()


class ObsShmRefused(ConnectionError):
    """The server answered the hello with a refusal (another version, a segment it cannot map, ...)."""


def _open_flags(extra: int) -> int:
    return extra | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)


def sweep_stale(directory: str) -> int:
    """Remove segment files left by a client that died between creating its file and the server mapping it.
    Linux: files of this user whose creating PID is gone; elsewhere: any that can be removed (a mapped file on
    Windows cannot). Returns how many were removed."""
    n = 0
    try:
        names = [x for x in os.listdir(directory) if SHM_NAME.match(x)]
    except OSError:
        return 0
    linux = os.path.isdir("/proc/self")
    for name in names:
        path = os.path.join(directory, name)
        try:
            if linux:
                pid = name.split("-")[1]
                if not pid.isdigit() or os.path.exists(f"/proc/{pid}") or os.stat(path).st_uid != os.getuid():
                    continue
            os.unlink(path)
            n += 1
        except (OSError, IndexError):
            continue
    return n


_PENDING_UNLINK: list[str] = []  # Windows only: segment files that were still mapped when their client closed


def retry_unlinks() -> int:
    """Try again to remove the files a close() could not remove; returns how many are still there."""
    for path in list(_PENDING_UNLINK):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            continue
        _PENDING_UNLINK.remove(path)
    return len(_PENDING_UNLINK)


class _ClientSegment:
    """The client's file of slots x slot_size bytes, mapped read-write, every page touched once at creation."""

    def __init__(self, directory: str, slots: int, slot_size: int):
        import mmap
        import secrets

        np = _numpy()
        self.slots, self.slot_size = slots, slot_size
        self.name = f"fpgaobs-{os.getpid()}-{secrets.token_hex(6)}"
        self.path = os.path.join(directory, self.name)
        size = slots * slot_size
        fd = os.open(self.path, _open_flags(os.O_CREAT | os.O_EXCL | os.O_RDWR), 0o600)
        self.linked = True
        try:
            os.ftruncate(fd, size)
            reserve = getattr(os, "posix_fallocate", None)
            if reserve is not None:  # Linux (review): reserve the pages now, so that a full /dev/shm is an OSError
                reserve(fd, 0, size)  # here (-> the next path) and not a SIGBUS at the first write into the mapping
            self.mm = mmap.mmap(fd, size)
        except BaseException:
            os.close(fd)
            self.unlink()
            raise
        os.close(fd)
        self.arr = np.frombuffer(self.mm, dtype=np.uint8)
        self.arr[::4096] = 0  # allocate the pages now, not on the first sends

    def write(self, slot: int, chunks) -> None:
        np = _NP
        o = slot * self.slot_size
        arr, mm = self.arr, self.mm
        for c in chunks:
            if type(c) is bytes:
                n = len(c)
                mm[o : o + n] = c
            else:  # an array's memory: numpy's copy releases the GIL
                n = c.nbytes
                np.copyto(arr[o : o + n], c)
            o += n

    def unlink(self) -> None:
        if self.linked:
            try:
                os.unlink(self.path)
                self.linked = False
            except FileNotFoundError:
                self.linked = False
            except OSError:  # Windows: a mapped file cannot be removed; close() tries again
                pass

    def close(self) -> None:
        self.arr = None
        try:
            self.mm.close()
        except (BufferError, ValueError):
            pass
        self.unlink()
        if self.linked and self.path not in _PENDING_UNLINK:  # still mapped by the server (Windows): later
            if not _PENDING_UNLINK:
                import atexit

                atexit.register(retry_unlinks)
            _PENDING_UNLINK.append(self.path)


class ObsShmClient:
    """send(chunks, total) -> True (the server's SendObservations returned), False (it raised), None (not sent
    this way: the caller uses its next path). One control connection + one segment, opened at the first send
    (slot size from that observation) and again after any failure, at the earliest retry_s later."""

    def __init__(self, address: str, slots: int = 4, timeout: float = 30.0, retry_s: float = 5.0,
                 shm_dir: str | None = None, log=None, log_info=None):  # fmt: skip
        host, _, port = address.rpartition(":")
        self.addr = (host or "127.0.0.1", int(port))
        if not 1 <= slots <= SHM_MAX_SLOTS:
            raise ValueError(f"observation shm: 1..{SHM_MAX_SLOTS} slots, not {slots}")
        self.slots, self.timeout, self.retry_s = slots, timeout, retry_s
        self.dir = shm_dir or default_shm_dir()
        self.log, self.log_info = log, log_info or log  # failures / the connection made
        self.lock = threading.Lock()
        self.sock = self.seg = None
        self.held = 0
        self.seq = 0
        self.down_until = 0.0
        self.why = ""
        self.swept = False
        self.fails_in_a_row = 0
        self.n = {"sent": 0, "nak": 0, "no_slot": 0, "down": 0, "connects": 0, "failures": 0}
        self.t = {"copy": 0.0, "ack": 0.0}

    def _open(self, total: int) -> None:
        import socket

        FH = _fh()
        slot_size = -(-(total + total // 64 + 4096) // 4096) * 4096
        if slot_size > SHM_MAX_SLOT:
            raise ValueError(f"observation of {total} bytes: above the slot limit {SHM_MAX_SLOT}")
        # the connection first: with no --obs-shm on the server it is refused at once and no segment is made
        s = socket.create_connection(self.addr, timeout=min(1.0, self.timeout))
        seg = None
        try:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            # the hello has its own short timeout: something that accepts on the port and never answers (not an
            # --obs-shm server) must not hold the sender for the whole exchange timeout (review: 30 s measured)
            s.settimeout(min(HELLO_TIMEOUT_S, self.timeout))
            if _PENDING_UNLINK:
                retry_unlinks()
            if not self.swept:
                self.swept = True
                sweep_stale(self.dir)
            seg = _ClientSegment(self.dir, self.slots, slot_size)
            hello = json.dumps({"v": SHM_VERSION, "name": seg.name, "slots": seg.slots, "slot_size": seg.slot_size,
                                "pid": os.getpid()}).encode()  # fmt: skip
            try:
                s.sendall(SHM_MAGIC + struct.pack("<I", len(hello)) + hello)
                if FH._recv_exact(s, len(SHM_MAGIC)) != SHM_MAGIC:
                    raise ConnectionError("not an observation shm socket")
                status, n = struct.unpack("<BH", FH._recv_exact(s, 3))
                msg = FH._recv_exact(s, n).decode("utf-8", "replace")
            except TimeoutError as e:  # socket.timeout: an open port that does not speak this protocol
                raise ObsShmRefused(f"no answer to the hello within {min(HELLO_TIMEOUT_S, self.timeout):g} s") from e
            if status != ST_ACK:
                raise ObsShmRefused(msg or "refused")
            s.settimeout(self.timeout)
        except BaseException:
            s.close()
            if seg is not None:
                seg.close()
            raise
        seg.unlink()  # the server has it mapped: the name is not needed any more
        self.sock, self.seg, self.held = s, seg, 0
        self.n["connects"] += 1
        if self.log_info:
            self.log_info(f"observation shm: {self.slots} slots x {slot_size} bytes ({seg.path}) -> {self.addr[0]}:{self.addr[1]}")

    def _close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        if self.seg is not None:
            self.seg.close()
            self.seg = None
        self.held = 0

    def _down(self, e) -> None:
        self.n["failures"] += 1
        self.fails_in_a_row += 1
        wait = min(60.0, self.retry_s * 2 ** min(self.fails_in_a_row - 1, 4))  # 5, 10, 20, 40, 60 s
        why = f"{type(e).__name__}: {e}"
        if isinstance(e, ObsShmRefused) or self.fails_in_a_row >= SHM_GIVE_UP_AFTER:
            # a refusal (version, a segment the server cannot map, a port that is not ours) does not heal by itself,
            # and every further try costs the sender a segment creation or a hello wait: not retried in this run.
            # The same after SHM_GIVE_UP_AFTER failures with no successful exchange between them
            wait = float("inf")
            why += " (not retried in this run)"
        if self.log and (why != self.why or self.n["failures"] % 20 == 0):
            self.log(f"observation shm unavailable ({why}); the next path is used, retry in {wait:g} s")
        self.why = why
        self.down_until = time.monotonic() + wait

    def send(self, chunks, total: int):
        with self.lock:
            if time.monotonic() < self.down_until:
                self.n["down"] += 1
                return None
            try:
                if self.seg is not None and total > self.seg.slot_size:  # a bigger observation: new slots
                    self._close()
                if self.sock is None:
                    self._open(total)
            except Exception as e:  # noqa: BLE001 - whatever it is, the next path sends this observation
                self._close()
                self._down(e)
                return None
            seg = self.seg
            t0 = time.perf_counter()
            try:
                slot = self._free_slot()
                if slot is None:  # every slot was referenced at the last reply: ask what is free now
                    self.seq = (self.seq + 1) & 0xFFFFFFFF
                    self.sock.sendall(_REC.pack(OP_HELD, 0, self.seq, 0))
                    st, _, rseq, rheld = _REC.unpack(_fh()._recv_exact(self.sock, _REC.size))
                    if rseq != self.seq or st != ST_ACK:
                        raise ConnectionError(f"bad reply to the slot query (status {st}, seq {rseq}/{self.seq})")
                    self.held = rheld
                    slot = self._free_slot()
                    if slot is None:  # the server references every slot: nothing may be overwritten
                        self.n["no_slot"] += 1
                        return None
                seg.write(slot, chunks)
                t1 = time.perf_counter()
                self.seq = (self.seq + 1) & 0xFFFFFFFF
                self.sock.sendall(_REC.pack(OP_OBS, slot, self.seq, total))
                st, rslot, rseq, rheld = _REC.unpack(_fh()._recv_exact(self.sock, _REC.size))
                if rslot != slot or rseq != self.seq or st not in (ST_ACK, ST_NAK):
                    raise ConnectionError(f"bad reply (status {st}, slot {rslot}/{slot}, seq {rseq}/{self.seq})")
            except Exception as e:  # noqa: BLE001 - the exchange broke: this segment is not trusted any more
                self._close()
                self._down(e)
                return None
            except BaseException:
                self._close()
                raise
            self.held = rheld
            self.fails_in_a_row = 0  # only a whole exchange counts (a hello that works before a send that never does: no)
            self.t["copy"] += t1 - t0
            self.t["ack"] += time.perf_counter() - t1
            self.n["sent" if st == ST_ACK else "nak"] += 1
            return st == ST_ACK

    def _free_slot(self):
        held = self.held
        return next((i for i in range(self.seg.slots) if not (held >> i) & 1), None)

    def close(self) -> None:
        """Called at the client's stop. A send blocked on a server that stopped answering holds the lock for up
        to the exchange timeout (review: stop() waited the whole 10 s of the test, 30 s on the board): break its
        socket instead, the send then cleans up itself."""
        if not self.lock.acquire(timeout=1.0):
            s = self.sock
            if s is not None:
                try:
                    s.shutdown(2)  # SHUT_RDWR: the blocked recv returns
                except OSError:
                    pass
            if not self.lock.acquire(timeout=2.0):
                return  # still inside the exchange: its own error path closes the socket and the segment
        try:
            self._close()
        finally:
            self.lock.release()

    def stats(self) -> str:
        n = max(1, self.n["sent"] + self.n["nak"])
        return (f"shm sent {self.n['sent']}, server errors {self.n['nak']}, no free slot {self.n['no_slot']}, down"
                f" {self.n['down']}, connects {self.n['connects']}, failures {self.n['failures']}"
                f"{' (' + self.why + ')' if self.why else ''}; copy {1e3 * self.t['copy'] / n:.2f} ms + ack"
                f" {1e3 * self.t['ack'] / n:.2f} ms each")  # fmt: skip


# ---------------------------------------------------------------- server side
class _ServerSegment:
    """The client's file mapped read-only; held[i] is 1 while a SlotData of slot i is alive (plain item
    assignments: no lock, a finalizer may run in any thread)."""

    def __init__(self, path: str, slots: int, slot_size: int):
        import mmap
        import stat

        self.slots, self.slot_size = slots, slot_size
        fd = os.open(path, _open_flags(os.O_RDONLY))
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size != slots * slot_size:
                raise OSError(f"{path}: not a regular file of {slots} x {slot_size} bytes")
            self.mm = mmap.mmap(fd, slots * slot_size, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
        self.held = [0] * slots
        self.released = 0

    def view(self, slot: int, n: int) -> memoryview:
        o = slot * self.slot_size
        return memoryview(self.mm)[o : o + n]

    def bitmap(self) -> int:
        b = 0
        for i, h in enumerate(self.held):
            if h:
                b |= 1 << i
        return b


class SlotData:
    """The bytes of one observation in its slot, as a read-only bytes-like object (PEP 688): what
    SendObservations gets as the message's data with --lazy-obs. peek_header and pickle.loads read the slot
    directly; when the last reference goes (LazyObservation drops its data after the unpickle, or the jit
    replaces the observation) the slot is free for the client again."""

    __slots__ = ("_seg", "_slot", "_n")

    def __init__(self, seg: _ServerSegment, slot: int, n: int):
        self._seg, self._slot, self._n = seg, slot, n

    def __buffer__(self, flags):
        return self._seg.view(self._slot, self._n)

    def __len__(self) -> int:
        return self._n

    def __del__(self):
        seg = self._seg
        seg.held[self._slot] = 0
        seg.released += 1


def _attach(info, shm_dir: str) -> _ServerSegment:
    if not isinstance(info, dict) or info.get("v") != SHM_VERSION:
        raise ValueError(f"wire version {info.get('v') if isinstance(info, dict) else '?'}; this server speaks {SHM_VERSION}")
    name, slots, slot_size = info.get("name"), info.get("slots"), info.get("slot_size")
    if not isinstance(name, str) or not SHM_NAME.match(name):
        raise ValueError("bad segment name")
    if not (isinstance(slots, int) and isinstance(slot_size, int) and 1 <= slots <= SHM_MAX_SLOTS
            and 4096 <= slot_size <= SHM_MAX_SLOT and slot_size % 4096 == 0):  # fmt: skip
        raise ValueError(f"bad geometry ({slots} x {slot_size})")
    return _ServerSegment(os.path.join(shm_dir, name), slots, slot_size)


def serve_obs_shm(server, host: str, port: int, end_state, zero_copy: bool = False, shm_dir: str | None = None):
    """Listen on host:port (the policy server's own --host: localhost) for ObsShmClient connections; every
    observation announced is passed to server.SendObservations (whatever is installed) as a one-message
    TRANSFER_END stream whose data is the slot's bytes: a SlotData view (zero_copy: for --lazy-obs) or a bytes
    copy. Returns the stats dict."""
    import socket

    FH = _fh()
    shm_dir = shm_dir or default_shm_dir()
    zero_copy = bool(zero_copy) and ZERO_COPY_OK
    lst = socket.create_server((host, port))  # fails loudly at start-up if the port is taken
    stats = {"connections": 0, "segments": 0, "refused": 0, "received": 0, "failed": 0, "bad": 0, "bytes": 0,
             "recv_s": 0.0, "handler_s": 0.0, "zero_copy": zero_copy, "dir": shm_dir}  # fmt: skip

    def reply_hello(conn, status: int, msg: str) -> None:
        m = msg.encode("utf-8", "replace")[:1000]
        conn.sendall(SHM_MAGIC + struct.pack("<BH", status, len(m)) + m)

    def handle(conn, addr):
        peer = f"obs-shm:ipv4:{addr[0]}:{addr[1]}"
        seg = None
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if FH._recv_exact(conn, len(SHM_MAGIC)) != SHM_MAGIC:
                return
            (n,) = struct.unpack("<I", FH._recv_exact(conn, 4))
            if not 0 < n <= 4096:
                return
            try:
                seg = _attach(json.loads(FH._recv_exact(conn, n)), shm_dir)
            except (ValueError, OSError, TypeError) as e:
                stats["refused"] += 1
                server.logger.error(f"observation shm {peer}: refused ({e})")
                reply_hello(conn, ST_NAK, str(e))
                return
            reply_hello(conn, ST_ACK, "")
            stats["segments"] += 1
            ctx = FH._ObsSocketContext(peer)
            while True:
                try:
                    op, slot, seq, n = _REC.unpack(FH._recv_exact(conn, _REC.size))
                except ConnectionError:
                    return
                if op == OP_HELD:  # the client found no free slot in its last reply's bitmap
                    conn.sendall(_REC.pack(ST_ACK, 0, seq, seg.bitmap()))
                    continue
                if op != OP_OBS or slot >= seg.slots or not 0 < n <= seg.slot_size or seg.held[slot]:
                    stats["bad"] += 1
                    server.logger.error(f"observation shm {peer}: bad record (op {op}, slot {slot}, {n} bytes,"
                                        f" held {seg.bitmap():#x}), closing")  # fmt: skip
                    conn.sendall(_REC.pack(ST_BAD, slot, seq, seg.bitmap()))
                    return
                t0 = time.perf_counter()
                if zero_copy:
                    seg.held[slot] = 1
                    item = FH._ObsItem(end_state, SlotData(seg, slot, n))
                else:
                    item = FH._ObsItem(end_state, bytes(seg.view(slot, n)))
                t1 = time.perf_counter()
                try:
                    server.SendObservations(iter((item,)), ctx)
                    ok = True
                except Exception as e:  # noqa: BLE001 - gRPC would turn it into an error status
                    server.logger.error(f"observation shm: SendObservations raised {e!r}")
                    ok = False
                item = None  # a SlotData nobody kept is released here, before the bitmap is read
                stats["received"] += ok
                stats["failed"] += not ok
                stats["bytes"] += n
                stats["recv_s"] += t1 - t0
                stats["handler_s"] += time.perf_counter() - t1
                conn.sendall(_REC.pack(ST_ACK if ok else ST_NAK, slot, seq, seg.bitmap()))
        except OSError:
            return
        finally:
            conn.close()

    def accept():
        while True:
            try:
                conn, addr = lst.accept()
            except OSError as e:
                if lst.fileno() == -1:  # the listener was closed: stop
                    return
                stats["accept_errors"] = stats.get("accept_errors", 0) + 1
                if stats["accept_errors"] <= 5 or stats["accept_errors"] % 100 == 0:
                    server.logger.error(f"observation shm: accept failed ({e!r}); listening on")
                time.sleep(0.05)
                continue
            stats["connections"] += 1
            threading.Thread(target=handle, args=(conn, addr), name="obs-shm", daemon=True).start()

    threading.Thread(target=accept, name="obs-shm-accept", daemon=True).start()
    stats["listener"] = lst
    return stats


def patch_obs_shm_server(ps, host: str, port: int, zero_copy: bool | None = None, shm_dir: str | None = None) -> None:
    """LeRobot 0.6.2's PolicyServer (in memory only): every PolicyServer also serves the observation shm
    control port (started in __init__, like fast_host.patch_obs_socket_server). zero_copy None: on when
    --lazy-obs's SendObservations is installed (it keeps the data until the unpickle) and Python >= 3.12."""
    from lerobot.transport import services_pb2

    end = services_pb2.TransferState.TRANSFER_END
    init = getattr(ps.PolicyServer.__init__, "_obs_shm_orig", ps.PolicyServer.__init__)

    def __init__(self, *a, **kw):  # noqa: N807
        init(self, *a, **kw)
        zc = zero_copy if zero_copy is not None else getattr(type(self), "_fpga_lazy_obs_stats", None) is not None
        self._fpga_obs_shm = serve_obs_shm(self, host, port, end, zero_copy=zc, shm_dir=shm_dir)
        st = self._fpga_obs_shm
        self.logger.info(f"observation shm on {host}:{port} (segments in {st['dir']}; SendObservations gets "
                         + ("the slot itself, no copy)" if st["zero_copy"] else "a bytes copy of the slot)"))  # fmt: skip

    __init__._obs_shm_orig = init
    ps.PolicyServer.__init__ = __init__


def obs_shm_stats(server) -> str:
    st = getattr(server, "_fpga_obs_shm", None)
    if not st:
        return "off"
    n = max(1, st["received"] + st["failed"])
    return (f"connections {st['connections']}, segments {st['segments']}, refused {st['refused']}, received"
            f" {st['received']}, failed {st['failed']}, bad {st['bad']}, {'zero-copy' if st['zero_copy'] else 'copy'}"
            f" {1e3 * st['recv_s'] / n:.3f} ms + SendObservations {1e3 * st['handler_s'] / n:.3f} ms each")  # fmt: skip


# ================================================================ the client patch
class _Handoff:
    def __init__(self, opt, log, log_info=None):
        self.enabled = True
        self.why_off = ""
        self.layouts: dict[tuple, int] = {}  # layout -> streams of it still to compare with pickle.dumps
        self.scatter_off = False  # the scatter send over the observation socket was switched off (why_scatter_off)
        self.why_scatter_off = ""
        self.scatter_fails = 0  # transport errors of the scatter send in a row
        self.n = {"shm": 0, "scatter": 0, "previous": 0, "verified": 0}
        self.t_dump = 0.0
        self.t_scatter = 0.0
        self.shm = None
        self.dumper = None
        try:
            self.dumper = ScatterDumper()
            if opt["mode"] == "shm":
                self.shm = ObsShmClient(opt["shm_address"], opt["slots"], opt["timeout"], opt["retry_s"],
                                        opt["shm_dir"], log, log_info)  # fmt: skip
        except Exception as e:  # noqa: BLE001 - the previous send path, never a broken sender
            self.enabled, self.why_off = False, repr(e)
            log(f"observation handoff OFF ({e!r}): the previous send path is used")


def handoff_stats(client) -> str:
    st = getattr(client, "_fpga_obs_handoff", None)
    if st is None:
        return "off (no observation sent)"
    done = max(1, st.n["shm"] + st.n["scatter"])
    txt = (f"shm {st.n['shm']}, scatter socket {st.n['scatter']}, previous path {st.n['previous']}; pickle stream"
           f" {1e3 * st.t_dump / done:.3f} ms each ({getattr(st.dumper, 'arrays', 0)} arrays from their own memory, {st.n['verified']}"
           f" streams compared with pickle.dumps)")  # fmt: skip
    if st.n["scatter"]:
        txt += f"; scatter send {1e3 * st.t_scatter / st.n['scatter']:.2f} ms each"
    if st.shm is not None:
        txt += "; " + st.shm.stats()
    if st.scatter_off:
        txt += f"; SCATTER SEND SWITCHED OFF ({st.why_scatter_off})"
    if not st.enabled:
        txt += f"; SWITCHED OFF ({st.why_off})"
    return txt


def _scatter_socket_send(self, rc, obs, chunks, total: int, st=None):
    """The chunks on the --obs-socket connection (fast_host.ObsSocketClient's framing: 8-byte length, the bytes,
    one status byte back). True / False as fast_host's send_observation; None: not sent (the socket is down and
    its gRPC fallback is on): the previous path sends it. st (_Handoff): its scatter_fails counts the transport
    errors (OSError while sending / waiting for the status byte) in a row; a delivered observation resets it."""
    FH = _fh()
    opt = rc._fpga_obs_socket
    ch = getattr(self, "_fpga_obs_socket_client", None)
    if ch is None:
        ch = self._fpga_obs_socket_client = FH.ObsSocketClient(opt["address"], opt["timeout"])
    if time.monotonic() < ch.down_until:
        return None
    try:
        with ch.lock:
            if ch.sock is None:
                ch._connect()
            try:
                send_all(ch.sock, [struct.pack(">Q", total), *chunks])
                ack = FH._recv_exact(ch.sock, 1)
            except BaseException:
                ch.close()
                raise
            ch.sent += 1
        if st is not None:
            st.scatter_fails = 0  # the status byte came back: the transport works (whatever the status)
        if ack != FH._ACK:
            raise FH.ObsSocketError("the policy server's SendObservations failed on this observation")
        return True
    except FH.ObsSocketUnavailable as e:  # fast_host's handling, without a second connect attempt by its send
        if not opt["fallback"]:
            self.logger.error(f"Error sending observation #{obs.get_timestep()}: {e}")
            return False
        retry = opt.get("retry_s", 5.0)
        if ch.down_until == 0.0 or ch.fallbacks % 100 == 0:
            self.logger.warning(f"observation socket unavailable ({e}); sending over gRPC, retry in {retry:g} s")
        ch.down_until = time.monotonic() + retry
        return None  # the previous send sees down_until: LeRobot's gRPC send of the same bytes
    except (OSError, FH.ObsSocketError) as e:
        self.logger.error(f"Error sending observation #{obs.get_timestep()}: {e!r}")
        if st is not None and isinstance(e, OSError):
            st.scatter_fails += 1
        return False


def patch_obs_handoff(rc=None, mode: str = "scatter", shm_address: str = "127.0.0.1:8082", slots: int = 4,
                      verify_first: int = 3, timeout: float = 30.0, retry_s: float = 5.0,
                      shm_dir: str | None = None) -> str:  # fmt: skip
    """LeRobot 0.6.2's RobotClient.send_observation (in memory only), on top of whatever is installed (call it
    after fast_host.patch_obs_socket): the same checks, the bytes of pickle.dumps(obs) built as a scatter list
    (ScatterDumper) and handed over through shared memory (mode "shm": ObsShmClient -> serve_policy_fpga.py
    --obs-shm) and / or the observation socket (mode "scatter", and "shm"'s second choice when --obs-socket is
    on); whenever neither takes an observation, the previously installed send_observation sends it.
    Returns a description of what was installed."""
    if rc is None:
        from lerobot.async_inference import robot_client as rc
    if mode not in ("scatter", "shm"):
        raise ValueError(f"observation handoff mode {mode!r}: scatter or shm")
    RC = rc.RobotClient
    prev = RC.send_observation
    if getattr(prev, "_fpga_obs_handoff", False):  # installed already: new options, the same wrapper
        prev = prev._prev
    have_socket = bool(getattr(prev, "_fpga_obs_socket", False))
    if mode == "scatter" and not have_socket:
        raise ValueError("observation handoff scatter rides on the observation socket: it needs --obs-socket HOST:PORT")
    if mode == "shm":  # a bad address or slot count stops the start, not the first send
        ObsShmClient(shm_address, slots)
    rc._fpga_obs_handoff = dict(mode=mode, shm_address=shm_address, slots=slots, verify_first=max(1, verify_first),
                                timeout=timeout, retry_s=retry_s, shm_dir=shm_dir, socket=have_socket)  # fmt: skip
    what = (f"shared memory via {shm_address} ({slots} slots)" + (", then scatter over the observation socket" if have_socket else "")
            if mode == "shm" else "scatter over the observation socket")  # fmt: skip
    if getattr(RC.send_observation, "_fpga_obs_handoff", False):
        return f"observation handoff: {what}"
    real_stop = RC.stop

    def _state(self) -> _Handoff:
        st = getattr(self, "_fpga_obs_handoff", None)
        if st is None:
            st = self._fpga_obs_handoff = _Handoff(rc._fpga_obs_handoff, self.logger.warning, self.logger.info)
        return st

    def send_observation(self, obs) -> bool:
        if not self.running:
            raise RuntimeError("Client not running. Run RobotClient.start() before sending observations.")
        if not isinstance(obs, rc.TimedObservation):
            raise ValueError("Input observation needs to be a TimedObservation!")
        st = _state(self)
        if not st.enabled:
            st.n["previous"] += 1
            return prev(self, obs)
        opt = rc._fpga_obs_handoff
        t0 = time.perf_counter()
        try:
            chunks, total = st.dumper.dumps(obs)
            layout = chunk_layout(chunks)
            left = st.layouts.get(layout)
            if left is None:  # the first observation, or other frames than any before: compare its first streams
                if len(st.layouts) >= 16:  # ever-changing layouts: forget (and compare again), never grow
                    st.layouts.clear()
                left = st.layouts[layout] = opt["verify_first"]
            if left > 0:  # per layout (review: two alternating layouts were compared on every observation)
                ref = rc.pickle.dumps(obs)
                if total != len(ref) or b"".join(chunks) != ref:
                    raise RuntimeError("the scatter stream is not pickle.dumps(obs)")
                st.layouts[layout] = left - 1
                st.n["verified"] += 1
        except Exception as e:  # noqa: BLE001 - never send a stream that was not proven: the existing path
            st.enabled, st.why_off = False, repr(e)
            self.logger.error(f"observation handoff OFF ({e!r}): the previous send path from here on")
            st.n["previous"] += 1
            return prev(self, obs)
        t1 = time.perf_counter()
        st.t_dump += t1 - t0
        if st.shm is not None:
            r = st.shm.send(chunks, total)
            if r is not None:
                st.n["shm"] += 1
                if not r:
                    self.logger.error(f"Error sending observation #{obs.get_timestep()}: the policy server's"
                                      " SendObservations failed on this observation")  # fmt: skip
                return r
            t1 = time.perf_counter()
        if opt["socket"] and not st.scatter_off:
            why = ""
            try:
                r = _scatter_socket_send(self, rc, obs, chunks, total, st)
                if r is False and st.scatter_fails >= SCATTER_GIVE_UP_AFTER:
                    why = f"{st.scatter_fails} transport errors in a row"
            except Exception as e:  # noqa: BLE001 - e.g. a platform surprise in sendmsg: never a broken sender
                why = repr(e)  # (review: it was raised out of every send, no observation arrived any more)
            if why:  # the scatter send itself does not work here: today's send from now on, this observation too
                st.scatter_off, st.why_scatter_off = True, why
                if st.shm is None:  # nothing else uses the stream: no scatter pickle either
                    st.enabled, st.why_off = False, "scatter send: " + why
                self.logger.error(f"observation handoff: scatter send OFF ({why}): the previous send path from here on")
            elif r is not None:
                st.n["scatter"] += 1
                st.t_scatter += time.perf_counter() - t1
                return r
        st.n["previous"] += 1
        return prev(self, obs)

    def stop(self):
        try:
            return real_stop(self)
        finally:
            st = getattr(self, "_fpga_obs_handoff", None)
            if st is not None:
                try:
                    self.logger.info("observation handoff: " + handoff_stats(self))
                    if st.shm is not None:
                        st.shm.close()
                except Exception:  # noqa: BLE001 - never in the way of the disconnect
                    pass

    send_observation._fpga_obs_handoff = True
    send_observation._prev = prev
    if have_socket:
        send_observation._fpga_obs_socket = True  # fast_host.patch_obs_socket is installed underneath
    RC.send_observation = send_observation
    RC.stop = stop
    return f"observation handoff: {what}"
