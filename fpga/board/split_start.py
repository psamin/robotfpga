"""--split-start K (serve_policy_fpga.py; --path list with --fast-host --fast-pre): the FPGA starts on camera 1.

Today a chunk's job does all of the pre-processing (both cameras' frame conversion, LeRobot's preprocessor, the
policy's prepare_images / prepare_state, the im2col + patch quantizer, the arena writes) before its one list
start. The split-camera list (fpga/kernels/split_start.py; cmdlist.ListRuntime(split_start=K)) runs the patch
embedding and vision layers 0..K-1 per camera, camera 1 (the policy's first image feature, list rows 0..255)
first, then yields before camera 2's first record. Here the job:

  phase 1 (critical path): converts camera 1's frame (lazy_obs.unit_float_chw, what --fast-pre's
     raw_observation_to_observation computes for it), resizes / pads it (the policy's own prepare_images on that
     one image), im2cols + quantizes it (lazy_obs.quant_rows_f, per row) and writes patch item 0 into the
     arena; the list starts (ListRuntime.split_begin: the "submit" event the jit schedule times its take by);
  phase 2 (overlapped with camera 1's records on float_top): converts camera 2's frame, builds the observation
     dict --fast-pre would have returned (the same tensors), runs LeRobot's preprocessor and the policy's
     _prepare_batch on it, the policy's prepare_images on camera 2 only, prepare_state, the noise, and writes
     patch item 1, the state row, the language rows and x_t (ListRuntime.split_finish); the list resumes at
     camera 2's patch.

Every value is the one the default path computes (the same functions on the same operands, in the job's own
thread, so with the same torch thread count; per camera because each function treats each image on its own:
prepare_images loops over the images, the quantizer is per row), and every arena byte is the one
lazy_obs.write_packed writes. Checked per chunk: the preprocessor and _prepare_batch must hand camera 1's
tensor through as the very object phase 1 used (LeRobot 0.6.2's pipeline does: VISUAL is IDENTITY, the device
step keeps CPU tensors), both images present in the policy's order without padding masks, and the tensors that
reach sample_actions must be the ones computed here. If any of that fails the job still gives the default
chunk: it writes every input the default way and the engine runs the default list from record 0 (a "redo",
logged; costs the camera-1 records already run). Anything the split path does not handle (other frame types,
another camera set, a spec-pre hit: its observation is already pre-processed) runs the default path and the
default list, untouched.

Install per policy load (install_split_start, after the list runtime and any --spec-pre hooks); the wrapper of
PolicyServer._predict_action_chunk (patch_server_split, once) arms the split only inside a job, so the selftest /
thread-count checks that call the same functions elsewhere are unaffected."""

from __future__ import annotations

import threading
import time

_TLS = threading.local()


class SplitStart:
    """The per-policy split state: the runtime, the policy's hooks, the camera order, counters."""

    def __init__(self, rt, policy, log=None, log_every: int = 20):
        self.rt, self.policy, self.log, self.log_every = rt, policy, log, log_every
        self.keys = image_keys(policy)  # the policy's image features; a job's two present ones, in this order
        self.active = rt.split_start > 0 and len(self.keys) >= 2
        self.n = dict.fromkeys(("jobs", "split", "redo", "default", "aborted"), 0)
        self.why: dict[str, int] = {}  # reasons a job ran the default path
        self.orig_prepare_images = None
        self.orig_sample_actions = None
        self.lock = threading.Lock()

    def count(self, key: str, why: str | None = None) -> None:
        with self.lock:
            self.n[key] += 1
            if why:
                self.why[why] = self.why.get(why, 0) + 1
            n = self.n["jobs"]
        if self.log is not None and key in ("split", "redo", "default") and self.log_every and n % self.log_every == 0:
            try:
                self.log("split-start totals: " + self.stats_line())
            except Exception:  # noqa: BLE001 - logging only
                pass

    def stats_line(self) -> str:
        n = self.n
        why = ", ".join(f"{k} {v}" for k, v in sorted(self.why.items()))
        return (
            f"K {self.rt.split_start}: jobs {n['jobs']}, split {n['split']}, redo {n['redo']}, default {n['default']}"
            f"{f' ({why})' if why else ''}, aborted {n['aborted']}"
        )


class _Ctx:
    """One job's split, from phase 1 (raw_observation_to_observation) to sample_actions."""

    __slots__ = ("sp", "keys", "handle", "t1", "img1", "mask1", "images", "masks", "redo", "finished", "t", "ver")

    def __init__(self, sp, keys, handle, t1, img1, mask1, t):
        self.sp, self.keys, self.handle, self.t1, self.img1, self.mask1, self.t = sp, keys, handle, t1, img1, mask1, t
        self.images = self.masks = None
        self.redo, self.finished = None, False
        # the in-place version counters of camera 1's tensors as phase 1 used them: an in-place change later keeps
        # the object (the `is` checks pass) but not the values, so it must give a redo too
        self.ver = (_ver(t1), _ver(img1))


def _ver(t):
    """t._version (bumped by every in-place op on t or a view of it); None where torch keeps none (inference
    tensors): the identity checks alone then."""
    try:
        return t._version
    except Exception:  # noqa: BLE001 - RuntimeError for inference tensors
        return None


def image_keys(policy) -> list[str]:
    """The policy's image features in its prepare_images order (the list's image rows 0..255, 256..511)."""
    return list(getattr(policy.config, "image_features", {}) or {})


# ---------------------------------------------------------------- the arena writers (lazy_obs.write_packed, per part)
def write_patch_item(prog, mem, b: int, q, s) -> None:
    """Patch item b (camera b): the int16 rows (q: [256][768], rounded float32 or int16) at A + b x stride and the
    scales padded with 1.0 to pad4 at F + b x stride: write_packed's loop body for one b."""
    import numpy as np
    import torch

    from fpga.board.lazy_obs import _contract

    K = _contract()
    c = prog.find("vision", "patch", K.C.OP_GEMM)
    A, Fs = c.slot("A"), c.slot("F")
    prog.mem.view(A.addr + b * A.stride, q.shape, (A.pitch, 2), torch.int16).copy_(q)
    sb = s.numpy()
    prog.mem.write(Fs.addr + b * Fs.stride, np.concatenate([sb, np.ones(K.pad4(len(sb)) - len(sb), np.float32)]).tobytes())


def write_rest_inputs(prog, mem, state, lang_tokens, lang_masks, noise, x_t_addr: int) -> None:
    """write_packed's state row + language rows (pack_inputs' contract.quant_rows of the state, the program's
    lang_rows) and _write_inputs' x_t = noise."""
    import numpy as np
    import torch

    from fpga.board.lazy_obs import _contract

    K = _contract()
    with torch.no_grad():
        xs = state.float().reshape(1, 1, -1)
        st = [K.quant_rows(xs[b].numpy()) for b in range(xs.shape[0])]
        lang = prog.lang_rows(lang_tokens, lang_masks).numpy().tobytes()
    c = prog.find("connector", "state", K.C.OP_GEMM)
    A, Fs = c.slot("A"), c.slot("F")
    for b, (qs, ss) in enumerate(st):
        prog.mem.view(A.addr + b * A.stride, qs.shape, (A.pitch, 2), torch.int16).copy_(torch.from_numpy(qs))
        prog.mem.write(Fs.addr + b * Fs.stride, np.concatenate([ss, np.ones(K.pad4(len(ss)) - len(ss), np.float32)]).tobytes())
    mem.write(prog.find("connector", "lang", K.C.OP_COPY).slot("A").addr, lang)
    mem.write(x_t_addr, noise[0].float().contiguous().numpy().tobytes())


def pack_camera(img):
    """One camera's patch rows as pack_inputs packs both: quant_rows_f(im2col([img]), in place) -> ([256][768]
    rounded float32, [256] scales)."""
    import torch

    from fpga.board.lazy_obs import im2col, quant_rows_f

    with torch.no_grad():
        q, s = quant_rows_f(im2col([img]), inplace=True)
    return q[0], s[0]


def write_all_inputs(rt, a, images, lang_tokens, lang_masks, state, noise) -> None:
    """Every input of arena a the default way (the installed ListRuntime._write_inputs: --fast-pre's P4)."""
    type(rt)._write_inputs(rt, a, images, lang_tokens, lang_masks, state, noise)


# ---------------------------------------------------------------- phase 1: raw_observation_to_observation
def _raw_to_obs_split(inner):
    def raw_observation_to_observation(raw_observation, lerobot_features, policy_image_features):
        sp = getattr(_TLS, "armed", None)
        if sp is None or getattr(_TLS, "ctx", None) is not None:
            return inner(raw_observation, lerobot_features, policy_image_features)
        import torch
        from lerobot.async_inference import helpers as H
        from lerobot.utils.constants import OBS_STATE

        from fpga.board.lazy_obs import frame_ok, unit_float_chw

        _TLS.armed = None  # one split per job
        t0 = time.perf_counter()
        lerobot_obs = H.make_lerobot_observation(raw_observation, lerobot_features)
        image_keys_ = list(filter(H.is_image_key, lerobot_obs))
        present = [k for k in sp.keys if k in lerobot_obs]  # prepare_images' order (missing ones are skipped)
        why = None
        if len(present) != 2 or sorted(image_keys_) != sorted(present):
            why = "camera keys"
        elif not all(k in policy_image_features and frame_ok(lerobot_obs[k], policy_image_features[k].shape)
                     for k in image_keys_):  # fmt: skip
            why = "frame type"
        if why is not None:  # --fast-pre's function decides (it falls back to LeRobot's itself)
            _TLS.why = why  # counted by the job wrapper
            return inner(raw_observation, lerobot_features, policy_image_features)
        k1, k2 = present
        with torch.no_grad():
            t1 = unit_float_chw(lerobot_obs[k1]).unsqueeze(0)
            imgs, masks = sp.orig_prepare_images({k1: t1})  # the policy's own, on camera 1 alone
            q1, s1 = pack_camera(imgs[0])
        t = {"phase1_convert_pack": time.perf_counter() - t0}
        rt = sp.rt
        handle = rt.split_begin(lambda a: write_patch_item(a.prog, rt.mem, 0, q1, s1))
        ctx = _TLS.ctx = _Ctx(sp, (k1, k2), handle, t1, imgs[0], masks[0], t)
        t["phase1"] = time.perf_counter() - t0
        # phase 2 starts: the observation dict --fast-pre's raw_observation_to_observation returns
        with torch.no_grad():
            out = {OBS_STATE: H.extract_state_from_raw_observation(lerobot_obs)}
            if "task" in raw_observation:
                out["task"] = raw_observation["task"]
            for k in image_keys_:
                out[k] = ctx.t1 if k == k1 else unit_float_chw(lerobot_obs[k]).unsqueeze(0)
        return out

    raw_observation_to_observation._split_start = True
    raw_observation_to_observation._orig = inner
    return raw_observation_to_observation


# ---------------------------------------------------------------- phase 2: prepare_images, sample_actions
def _prepare_images_split(sp, prev):
    def prepare_images(batch):
        ctx = getattr(_TLS, "ctx", None)
        if ctx is None or ctx.sp is not sp or ctx.images is not None or ctx.finished:
            return prev(batch)
        k1, k2 = ctx.keys
        present = [k for k in sp.keys if k in batch]
        cfg = sp.policy.config
        if not (
            present == [k1, k2]
            and batch[k1] is ctx.t1  # the preprocessor and _prepare_batch handed camera 1's tensor through
            and _ver(ctx.t1) == ctx.ver[0]  # ... and changed nothing in it in place
            and not any(f"{k}_padding_mask" in batch for k in sp.keys)
            and not getattr(cfg, "empty_cameras", 0)
        ):
            ctx.redo = "camera 1 tensor not handed through"
            return prev(batch)  # the default computation; sample_actions then rewrites every input
        imgs, masks = sp.orig_prepare_images({k2: batch[k2]})  # camera 2 alone
        ctx.images, ctx.masks = [ctx.img1, imgs[0]], [ctx.mask1, masks[0]]
        return list(ctx.images), list(ctx.masks)

    prepare_images._split_start = True
    prepare_images._orig = prev
    return prepare_images


def _sample_actions_split(sp, prev):
    def sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=None):
        ctx = getattr(_TLS, "ctx", None)
        if ctx is None or ctx.sp is not sp or ctx.finished:
            return prev(images, img_masks, lang_tokens, lang_masks, state, noise)
        import torch

        from fpga.board.cmdlist import CP

        rt = sp.rt
        ctx.finished = True  # from here on this hook ends the begun chunk (split_finish or split_abort)
        try:  # ListRuntime.sample_actions' checks and noise, in its order
            if len(images) != 2 or not all(bool(mk.all()) for mk in img_masks):
                raise ValueError("the list is built for 2 present cameras")
            if state.shape[0] != 1:
                raise ValueError("batch size 1 only")
            if noise is None:
                noise = rt.policy.model.sample_noise((1, CP.TQ_E, rt.policy.config.max_action_dim), state.device)
        except BaseException as e:
            sp.count("aborted")
            rt.split_abort(ctx.handle, e)
            raise
        if ctx.redo is None and not (
            ctx.images is not None and images[0] is ctx.images[0] and images[1] is ctx.images[1]
            and _ver(ctx.img1) == ctx.ver[1]  # camera 1's rows were quantized from it in phase 1: unchanged since
        ):
            ctx.redo = "images not the split's"
        t0 = time.perf_counter()

        def write_rest(a):
            if ctx.redo is not None:
                write_all_inputs(rt, a, images, lang_tokens, lang_masks, state, noise)
                return True
            q2, s2 = pack_camera(images[1])
            write_patch_item(a.prog, rt.mem, 1, q2, s2)
            write_rest_inputs(a.prog, rt.mem, state, lang_tokens, lang_masks, noise, a.x_t[0])
            return False

        with torch.no_grad():
            x, t = rt.split_finish(ctx.handle, write_rest)
        t |= ctx.t
        t["phase2_finish"] = time.perf_counter() - t0
        t["split_redo_reason"] = ctx.redo
        sp.count("redo" if ctx.redo is not None else "split", ctx.redo)
        return x, t

    sample_actions._split_start = True
    sample_actions._orig = prev
    return sample_actions


# ---------------------------------------------------------------- selftest (board or mock)
def frame_inputs(policy, d):
    """What cmdlist.predict_action_chunk hands sample_actions for a replay frame (frame_*.pt: its batch, noise)."""
    import torch
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    with torch.no_grad():
        b = policy._prepare_batch(dict(d["batch"]))
        images, masks = policy.prepare_images(b)
        state = policy.prepare_state(b)
    return images, masks, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK], state, d["noise"]


def writers(rt, images, lt, lm, state, noise, delay_s: float = 0.0, redo: bool = False, fail: bool = False):
    """(write_first, write_rest) for ListRuntime.run_split: camera 1's patch item; camera 2's + state + language +
    noise (delay_s first: the engine then waits at the yield; redo: every input the default way; fail: raises)."""

    def first(a):
        q, s = pack_camera(images[0])
        write_patch_item(a.prog, rt.mem, 0, q, s)

    def rest(a):
        if delay_s:
            time.sleep(delay_s)
        if fail:
            raise RuntimeError("split_check: a failing write_rest")
        if redo:
            write_all_inputs(rt, a, images, lt, lm, state, noise)
            return True
        q, s = pack_camera(images[1])
        write_patch_item(a.prog, rt.mem, 1, q, s)
        write_rest_inputs(a.prog, rt.mem, state, lt, lm, noise, a.x_t[0])
        return False

    return first, rest


def arena_bytes_equal(rt, images, lt, lm, state, noise) -> bool:
    """The split writers leave the arena's input bytes the default writer leaves (type(rt)._write_inputs)."""
    a = rt._take_arena()
    try:
        ext = list(a.inputs)
        write_all_inputs(rt, a, images, lt, lm, state, noise)
        want = [rt.mem.read(addr, n) for addr, n in ext]
        for addr, n in ext:
            rt.mem.write(addr, b"\xa5" * n)
        first, rest = writers(rt, images, lt, lm, state, noise)
        first(a)
        rest(a)
        got = [rt.mem.read(addr, n) for addr, n in ext]
        # and the split's two flush sets cover exactly the bytes of the default's input extents
        return got == want and _merged(a.split_inputs[0] + a.split_inputs[1]) == _merged(ext)
    finally:
        rt.free.put(a)


def _merged(extents) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for lo, n in sorted(extents):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], lo + n)
        else:
            out.append([lo, lo + n])
    return [tuple(x) for x in out]


def split_check(policy, frames: list[dict], expect: list) -> dict:
    """The split list on the installed runtime (ListRuntime(split_start=K)) against the default list, per replay
    frame: the chunk bit-equal to the default chunk (expect), also when camera 2's inputs come late (the engine
    waits at the yield), after a redo (every input rewritten: the default list from record 0) and after a failed
    write_rest (the next chunk still bit-equal); the split writers' arena bytes equal the default writer's; and the
    cycles of both parts against the default list's one start (status word 2 per start)."""
    import torch

    from fpga.board.cmdlist import last_timings

    rt = policy._fpga_list_runtime
    nact = policy.config.action_feature.shape[0]
    rows, ok = [], rt.split_start > 0
    for i, d in enumerate(frames):
        images, masks, lt, lm, state, noise = frame_inputs(policy, d)
        policy.predict_action_chunk(dict(d["batch"]), noise=noise)  # the default list once more: its cycles
        td = dict(last_timings(policy))
        row = {"frame": int(d["frame"]), "default_cycles": (td.get("status") or {}).get("cycles"),
               "default_fpga_ms": round(1e3 * td.get("fpga", 0.0), 3),
               "writer_bytes_equal": arena_bytes_equal(rt, images, lt, lm, state, noise)}  # fmt: skip
        for name, kw in (("split", {}), ("stall", {"delay_s": 0.06}), ("redo", {"redo": True})):
            x, t = rt.run_split(*writers(rt, images, lt, lm, state, noise, **kw))
            row[f"{name}_bit_equal"] = bool(torch.equal(x[:, :, :nact], expect[i]))
            st = t.get("status") or {}
            row[f"{name}_ms"] = {k: round(1e3 * t[k], 3) for k in ("fpga", "split_first", "gate_wait", "split_gap",
                                                                    "inputs_first", "inputs_rest") if k in t}  # fmt: skip
            if name == "split":
                row["split_cycles"] = [t.get("split_first_cycles"), st.get("cycles")]
                if row["default_cycles"] and all(row["split_cycles"]):
                    row["split_extra_cycles"] = sum(row["split_cycles"]) - row["default_cycles"]
            row[f"{name}_starts"] = st.get("list_starts")
            row[f"{name}_redo"] = bool(t.get("split_redo", False))
        try:
            rt.run_split(*writers(rt, images, lt, lm, state, noise, fail=True))
            row["fail_raised"] = False
        except RuntimeError:
            row["fail_raised"] = True
        x, _ = rt.run_split(*writers(rt, images, lt, lm, state, noise))
        row["after_fail_bit_equal"] = bool(torch.equal(x[:, :, :nact], expect[i]))
        good = (row["writer_bytes_equal"] and row["split_bit_equal"] and row["stall_bit_equal"]
                and row["redo_bit_equal"] and row["redo_redo"] and row["fail_raised"] and row["after_fail_bit_equal"]
                and row["split_starts"] == 2)  # fmt: skip
        row["ok"] = bool(good)
        ok = ok and good
        rows.append(row)
        print(f"split_check {row}", flush=True)
    return {"k": rt.split_start, "frames": rows, "ok": bool(ok)}


# ---------------------------------------------------------------- install
def _predict_split(inner):
    def _predict_action_chunk(self, observation_t):
        sp = getattr(self, "_fpga_split", None)
        if (
            sp is None
            or not sp.active
            or sp.policy is not getattr(self, "policy", None)
            or sp.rt is not getattr(sp.policy, "_fpga_list_runtime", None)
        ):
            return inner(self, observation_t)
        sp.count("jobs")
        _TLS.armed, _TLS.ctx, _TLS.why = sp, None, None
        err = None
        try:
            return inner(self, observation_t)
        except BaseException as e:
            err = e
            raise
        finally:
            ctx, why = _TLS.ctx, _TLS.why
            _TLS.armed = _TLS.ctx = _TLS.why = None
            if ctx is None:
                if err is None:  # raw_observation_to_observation not called (a --spec-pre hit) or not split
                    sp.count("default", why or "pre-processed by --spec-pre")
            elif not ctx.finished:  # list A started, sample_actions never came: stop it at the yield
                sp.count("aborted")
                sp.rt.split_abort(ctx.handle, err or RuntimeError("the job ended before sample_actions"))

    _predict_action_chunk._split_start = True
    _predict_action_chunk._orig = inner
    return _predict_action_chunk


def patch_server_split(ps) -> list[str]:
    """Once per process, after --fast-host / --fast-pre: wrap PolicyServer._predict_action_chunk (arms the split for
    the job's thread) and raw_observation_to_observation (phase 1). Without an installed SplitStart on the server
    both pass straight through."""
    done = []
    if not getattr(ps.PolicyServer._predict_action_chunk, "_split_start", False):
        ps.PolicyServer._predict_action_chunk = _predict_split(ps.PolicyServer._predict_action_chunk)
    done.append("job wrapper")
    f = ps.raw_observation_to_observation
    if not getattr(f, "_fast_pre", False) and not getattr(f, "_split_start", False):
        raise RuntimeError("--split-start needs --fast-pre's raw_observation_to_observation installed first")
    if not getattr(f, "_split_start", False):
        ps.raw_observation_to_observation = _raw_to_obs_split(f)
    done.append("camera 1 first")
    return done


def install_split_start(server, rt, log=None) -> SplitStart | None:
    """A new SplitStart for the policy just loaded (server.policy, its ListRuntime rt with split_start > 0): the
    policy's prepare_images and the runtime's sample_actions hooks (instance attributes, matched per job by the
    thread-local split). None (and the reason printed) if the split cannot run on this policy / runtime."""
    policy = server.policy
    why = None
    if rt is None or not getattr(rt, "split_start", 0):
        why = "the list runtime has no split list"
    elif len(image_keys(policy)) < 2:
        why = f"the policy has {len(image_keys(policy))} image feature(s), the list is built for 2"
    elif not getattr(type(rt)._write_inputs, "_fast_pre", False):
        why = "--fast-pre's list-input writer is not installed (the arena bytes are mirrored from it)"
    elif getattr(policy.config, "adapt_to_pi_aloha", False):
        why = "adapt_to_pi_aloha"
    if why is not None:
        print(f"--split-start: off for this policy ({why})", flush=True)
        server._fpga_split = None
        return None
    sp = SplitStart(rt, policy, log=log)
    cur = policy.prepare_images
    while getattr(cur, "_split_start", False):  # a previous install on this policy object
        cur = cur._orig
    base = cur
    while getattr(base, "_spec_pre", False) or getattr(base, "_split_start", False):  # --spec-pre's hook
        base = base._orig
    sp.orig_prepare_images = base  # the policy's own (per-camera calls)
    policy.prepare_images = _prepare_images_split(sp, cur)  # chained in front of any --spec-pre hook
    cur_sa = rt.sample_actions
    while getattr(cur_sa, "_split_start", False):
        cur_sa = cur_sa._orig
    rt.sample_actions = _sample_actions_split(sp, cur_sa)
    sp.orig_sample_actions = cur_sa
    server._fpga_split = sp
    print(f"--split-start {rt.split_start}: image features {sp.keys}; the FPGA starts after the first of the two present",
          flush=True)
    return sp
