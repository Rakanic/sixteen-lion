"""Browser-streamed real-time viewer for the deferred renderer (sixteen.render).

    pixi run python tools/viewer/server.py --port 8765 --fit out/bistro-v2 --size 1280x720 --scene BistroInterior

Then tunnel the port from your machine (the command is printed at startup) and open the printed URL.

Threads:
  IOLoop (tornado)  HTTP for the static client, one WebSocket per browser tab. Clients send their camera pose and
                    settings as JSON; the server merges them into one shared state (last writer wins) and remembers
                    each connection's newest input (seq, client timestamp) for the latency echo.
  render thread     owns the CUDA work: scene upload, source builds, the frame (sixteen.render.realtime: raster on its
                    own stream, one CUDA-graph replay per side for texture / shading / TAA / 8-bit display image;
                    Renderer.render + TAA.resolve for sources without sample_dense), and an async copy of the
                    images into pinned host buffers. It records CUDA events
                    instead of synchronizing per stage, hands the frame to the encoder and starts the next one.
                    It starts a frame only while some client has room for it (frames in the pipeline + unacked
                    frames < --inflight), so stale frames are never queued.
  encoder thread    waits for the copy's event, JPEG-encodes the parts on a small thread pool (PIL releases the
                    GIL when it writes to a real file descriptor, see encode_jpeg) and hands the message to the
                    IOLoop. One pending frame at most: a newer frame replaces it (latest wins).
  flip thread       FLIP view while sixteen.flip_torch is unavailable: feeds the CPU FLIP worker subprocess
                    (flip_worker.py; flip_evaluator holds the GIL for ~0.5 s, so it cannot run in this process).
  gpu poller        nvidia-smi every few seconds while clients are connected, for the busy-GPU note in the HUD.

Frame messages (protocol 2): one binary WebSocket message per frame,
    u32 little-endian header length | header JSON (UTF-8) | JPEG parts concatenated
The header lists the parts (name, offset, length, size, first column x0). Split view sends both side images ("left",
"right") and the browser composites them at its divider, so the divider follows the mouse without a round trip.
While the camera moves each side is cropped to divider +- --split-margin (the browser keeps older pixels outside);
frames before idling, frozen frames and frames after a source / view / camera jump carry both sides in full.
The FLIP view sends one image, "flip"; single-source views send "left" or "right".

Scoreboard (scoreboard.py, README "Scoreboard"): while a client has it open, the render thread measures each displayed
side against a reference source (FLIP on the GPU over fitted pixels and all pixels; the reference from the other side
when it shows that kind, else a hidden extra side with its own TAA, rendered every frame under TAA), after the frame's
copies, reads the sums back with a later event (polled with query(), no blocking wait) and sends a JSON "scoreboard"
message at most every SCORE_PERIOD s. Side / frame GPU ms of every frame feed the speed columns either way.
"""

import argparse
import asyncio
import collections
import concurrent.futures
import copy
import getpass
import hmac
import importlib
import io
import json
import math
import os
import pathlib
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import numpy as np
import tornado.ioloop
import tornado.web
import tornado.websocket
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # tools/, for render_bistro.CAMERAS

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from render_bistro import CAMERAS  # noqa: E402
from sixteen.render import decoders  # noqa: E402
from sixteen.render.gbuffer import Camera  # noqa: E402
from sixteen.render import renderer as renderer_mod  # noqa: E402
from sixteen.render.renderer import SKY, TAA, Renderer, jitter_at  # noqa: E402
from sixteen.render.scene import load_scene  # noqa: E402
from sixteen.render.shade import to_display  # noqa: E402

try:  # sync-free, CUDA-graph frame path (sources with sample_dense); Renderer.render for the others
    from sixteen.render.realtime import RealtimeRenderer, RealtimeTAA, supports_dense  # noqa: E402
except Exception:  # noqa: BLE001
    RealtimeRenderer = None

try:
    sys.path.insert(0, str(HERE))
    import fastjpeg  # noqa: E402
except Exception:  # noqa: BLE001
    fastjpeg = None
from scoreboard import BASELINE, Scoreboard  # noqa: E402

PROTO = 2
# render(timing="events"): per-stage CUDA events (texture / shade) without host syncs. Older renderers treat any truthy
# timing as "synchronize per stage", so use it only where the renderer has the events API.
RENDER_TIMING = "events" if hasattr(renderer_mod, "events_ms") else False
SETTLE_FRAMES = 64  # with nothing changing, keep rendering this many frames (TAA converges), then idle
SIZES = {"720p": (1280, 720), "1080p": (1920, 1080)}
VIEWS = ("split", "left", "right", "flip")
SIDES_OF = {"split": ("left", "right"), "left": ("left",), "right": ("right",), "flip": ("left", "right")}
SCALES = (1.0, 0.75, 0.5)  # stream scale: images are downscaled on the GPU and upscaled by the browser
FLIP_MAXES = (0.25, 0.5, 1.0)
NO_RENDER = {"seq", "t", "divider"}  # inputs that never need a new frame (the browser composites the divider)
AUTO_INFLIGHT_RATIO = 0.3  # auto inflight: 1 frame while send -> ack < this fraction of snapshot -> send
MCU = 16  # JPEG block size at 4:2:0: split crops start / end on it
NOT_VISUAL = ("quality", "scale", "divider", "flip_max",  # need a new frame, but no TAA reset / settle restart
              "scoreboard", "reference", "every", "reset_stats")
EVERIES = (1, 2, 4, 8, 16)  # scoreboard: FLIP measured on every Nth frame (choices offered by the page)
TAA_WARMUP = 32  # scoreboard: FLIP only once both images' TAA histories are this many frames old (0.9^32 = 3%)
SCORE_PERIOD = 0.25  # s between scoreboard messages (<= 4 Hz)


def preset_dict(cams):
    return {name: dict(eye=list(c.eye), target=list(c.target), fovy=c.fovy, near=c.near, far=c.far) for name, c in cams.items()}


def camera_from_pose(pose, preset):
    """pose: eye [3], yaw, pitch (radians; yaw 0 looks down -z, pitch clamped away from the poles)."""
    yaw, pitch = float(pose["yaw"]), max(-1.5, min(1.5, float(pose["pitch"])))
    d = (math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch))
    eye = tuple(float(x) for x in pose["eye"])
    return Camera(eye=eye, target=tuple(e + x for e, x in zip(eye, d)), fovy=preset.fovy, near=preset.near, far=preset.far)


def pose_from_camera(c):
    d = [t - e for t, e in zip(c.target, c.eye)]
    n = math.sqrt(sum(x * x for x in d)) or 1.0
    return dict(eye=list(c.eye), yaw=math.atan2(d[0], -d[2]), pitch=math.asin(max(-1.0, min(1.0, d[1] / n))))


def info_summary(kind, info):
    """The JSON-safe part of build_source's info (its `fits` may hold models and tensors)."""
    info = info or {}
    b = info.get("bytes") or {}
    num = lambda v: float(v) if isinstance(v, (int, float)) else None
    req = info.get("requantized") or []
    return dict(kind=kind, label=str(info.get("label") or kind), requantized=bool(req), requantized_n=len(req),
                fits=len(info.get("fits") or []), neural_bytes=num(b.get("neural")), bc_bytes=num(b.get("bc_top")))


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_state(msg, presets):
    """-> (clean fields, names of rejected fields). Unknown keys are ignored; out-of-range numbers are clamped."""
    good, bad = {}, []
    if not isinstance(msg, dict):
        return good, ["state"]
    clamp = lambda v, lo, hi: max(lo, min(hi, v))
    nearest = lambda v, opts: min(opts, key=lambda o: abs(o - float(v)))
    checks = {
        "seq": lambda v: int(v) if _num(v) and v >= 0 else None,
        "t": lambda v: float(v) if _num(v) else None,
        "teleport": lambda v: int(v) if _num(v) else None,
        "left": lambda v: v if isinstance(v, str) and v in decoders.SOURCE_KINDS else None,
        "right": lambda v: v if isinstance(v, str) and v in decoders.SOURCE_KINDS else None,
        "preset": lambda v: v if isinstance(v, str) and v in presets else None,
        "size": lambda v: v if isinstance(v, str) and v in SIZES else None,
        "view": lambda v: v if isinstance(v, str) and v in VIEWS else None,
        "taa": lambda v: v if isinstance(v, bool) else None,
        "freeze": lambda v: v if isinstance(v, bool) else None,
        "divider": lambda v: clamp(float(v), 0.0, 1.0) if _num(v) else None,
        "ambient": lambda v: clamp(float(v), 0.0, 2.0) if _num(v) else None,
        "quality": lambda v: int(clamp(round(v), 1, 95)) if _num(v) else None,
        "scale": lambda v: nearest(v, SCALES) if _num(v) else None,
        "flip_max": lambda v: nearest(v, FLIP_MAXES) if _num(v) else None,
        "scoreboard": lambda v: v if isinstance(v, bool) else None,
        "reference": lambda v: v if isinstance(v, str) and v in decoders.SOURCE_KINDS else None,
        "every": lambda v: int(clamp(round(v), 1, 64)) if _num(v) else None,
        "reset_stats": lambda v: int(v) if _num(v) else None,
        "pose": lambda v: dict(eye=[clamp(float(x), -1e4, 1e4) for x in v["eye"]], yaw=float(v["yaw"]), pitch=clamp(float(v["pitch"]), -1.5, 1.5))
        if isinstance(v, dict) and isinstance(v.get("eye"), list) and len(v["eye"]) == 3 and all(map(_num, v["eye"]))
        and _num(v.get("yaw")) and _num(v.get("pitch")) else None,
    }
    for k, check in checks.items():
        if k in msg:
            v = check(msg[k])
            if v is None:
                bad.append(k)
            else:
                good[k] = v
    return good, bad


# ---------------------------------------------------------------- JPEG, pinned buffers, FLIP backends

_tls = threading.local()


def encode_jpeg(arr, quality):
    """uint8 [h, w, 3] -> JPEG bytes (4:2:0, no Huffman optimization: it doubles the encode time for ~3% bytes).

    libturbojpeg through ctypes (fastjpeg.py) when it loads: ~25% faster than PIL and the GIL is released for the
    whole encode. Fallback PIL: it releases the GIL only while it encodes into a real file descriptor
    (ImageFile._save -> encode_to_file), never into a BytesIO, so each thread encodes into its own unlinked tmpfs
    file and reads the bytes back."""
    enc = getattr(_tls, "tj", None)
    if enc is None:
        try:
            enc = fastjpeg.Encoder() if fastjpeg is not None else False
        except Exception:  # noqa: BLE001 (no libturbojpeg: PIL)
            enc = False
        _tls.tj = enc
    if enc:
        return enc.encode(arr, quality)
    im = Image.fromarray(arr)
    f = getattr(_tls, "f", None)
    if f is None:
        try:
            f = tempfile.TemporaryFile(dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        except OSError:
            f = False
        _tls.f = f
    if not f:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, subsampling=2)
        return buf.getvalue()
    f.seek(0)
    im.save(f, format="JPEG", quality=quality, subsampling=2)
    return os.pread(f.fileno(), f.tell(), 0)  # stale bytes past the end (from a bigger frame) are not read


def jpeg_backend():
    try:
        fastjpeg.Encoder()
        return "libturbojpeg (ctypes)"
    except Exception:  # noqa: BLE001
        return "PIL"


class PinnedPool:
    """Page-locked host buffers for the async device-to-host copies, reused by shape."""

    def __init__(self):
        self.lock, self.free = threading.Lock(), {}

    def get(self, shape):
        shape = tuple(int(s) for s in shape)
        with self.lock:
            lst = self.free.get(shape)
            if lst:
                return lst.pop()
        return torch.empty(shape, dtype=torch.uint8, pin_memory=True)

    def put(self, t):
        with self.lock:
            if len(self.free) > 6:  # sizes changed a lot: forget the old shapes
                self.free.clear()
            lst = self.free.setdefault(tuple(t.shape), [])
            if len(lst) < 4:
                lst.append(t)


_flip_gpu = dict(mod=None, err="not tried")


def flip_gpu(retry=False):
    """sixteen.flip_torch (GPU FLIP + magma) if importable, else None. Retried when the FLIP view is entered, so a
    module that lands while the server runs is picked up without a restart."""
    if _flip_gpu["mod"] is None and retry:
        try:
            importlib.invalidate_caches()
            mod = importlib.import_module("sixteen.flip_torch")
            mod.flip_error, mod.magma_rgb  # noqa: B018 (the interface we code against)
            _flip_gpu.update(mod=mod, err=None)
            print("[viewer] FLIP view: using sixteen.flip_torch on the GPU", flush=True)
        except Exception as e:  # noqa: BLE001
            _flip_gpu["err"] = f"{type(e).__name__}: {e}"
            print(f"[viewer] FLIP view: sixteen.flip_torch unavailable ({_flip_gpu['err']}), using the CPU worker", flush=True)
    return _flip_gpu["mod"]


_magma = None


def magma_lut():
    global _magma
    if _magma is None:
        import matplotlib

        _magma = (matplotlib.colormaps["magma"](np.linspace(0, 1, 256))[:, :3] * 255 + 0.5).astype(np.uint8)
    return _magma


# ---------------------------------------------------------------- shared state, frame jobs



def unavailable_kinds(fit_dir):
    """{kind: reason} for source kinds that cannot build from `fit_dir`, judged from each fit's training config
    (read with mmap, so this costs well under a second), so the page can grey them out instead of failing on switch."""
    import glob

    cfgs = []
    for ck in sorted(glob.glob(str(pathlib.Path(fit_dir) / "bistro/*/m/shade4/nvfp4/model.pt"))):
        try:
            cfgs.append(torch.load(ck, weights_only=False, map_location="cpu", mmap=True)["cfg"])
        except Exception:  # noqa: BLE001 (an unreadable checkpoint makes build_source report it; don't guess here)
            pass
    out = {}
    neural = [k for k in decoders.SOURCE_KINDS if k.startswith("neural")]
    if not cfgs:
        return {k: f"no fits in {fit_dir}" for k in neural}
    filters = {c.get("filter", "bilinear") for c in cfgs}
    int8 = all(c.get("mlp_int8", False) for c in cfgs)
    for k in neural:
        if k == "neural-v1" and filters != {"bilinear"}:
            out[k] = f"decoder v1 needs bilinear fits; {fit_dir} has {', '.join(sorted(filters))}"
        elif k != "neural-ref" and k != "neural-v1" and not filters <= {"concat4", "bilerp4"}:
            out[k] = f"needs concat4/bilerp4 fits; {fit_dir} has {', '.join(sorted(filters))}"
        elif "int8mlp" in k and not int8:
            out[k] = f"needs fits trained with mlp_int8 (configs/final-int8.yaml); {fit_dir} has none or only some"
    return out

class Shared:
    """State shared between the IOLoop and the render thread; every field is guarded by `cond`."""

    def __init__(self, args, presets):
        self.presets = presets
        self.cond = threading.Condition()
        first = next(iter(presets))
        self.state = dict(
            pose=pose_from_camera(presets[first]), preset=first, teleport=0,
            left="original", right="neural-v2", view="split", divider=0.5,
            taa=True, ambient=0.3, freeze=False, size=args.size_name, quality=args.quality,
            scale=args.scale, flip_max=0.5,
            scoreboard=False, reference=args.reference, every=args.every, reset_stats=0,
        )
        self.max_inflight = args.inflight  # 0 = auto, per client (ViewerSocket.limit)
        self.frame_ms = None  # EMA of snapshot -> send, for the auto inflight limit
        self.dirty = True
        self.clients = set()  # ViewerSocket instances (inflight counts are read by the render thread)
        self.pipe = 0  # frames snapshotted but not yet handed to the clients (rendering / copying / encoding)
        self.split_full = False  # the newest split frame carried both sides in full: divider moves need no frame
        self.stop = False

    def update(self, msg, client):
        """Merge a client's partial state after validation. Returns the names of rejected fields (not stored)."""
        good, bad = validate_state(msg, self.presets)
        with self.cond:
            if "seq" in good:  # per connection: frames echo the newest input of *this* client they include
                client.in_seq, client.in_t = good["seq"], good.get("t")
            fields = {k: v for k, v in good.items() if k not in ("seq", "t")}
            self.state.update(fields)
            # a divider move needs a frame only if the newest split frame was cropped around the old position
            if any(k not in NO_RENDER for k in fields) or ("divider" in fields and not self.split_full):
                self.dirty = True
                self.cond.notify_all()
        return bad

    def want_frame(self):
        return any(c.inflight + self.pipe < c.limit() for c in self.clients)


class Job:
    """One frame between the state snapshot and its hand-off to the clients. finish() runs exactly once."""

    def __init__(self, sh, echo):
        self.sh, self.echo, self.done_once = sh, echo, False
        self.t0 = time.perf_counter()
        self.host = {}  # part name -> pinned uint8 tensor
        self.marks = []  # [(stage name, CUDA event)], in stream order
        self.dec_events = {}  # side -> [(e0, e1)] decoder launches (decode_ms without its synchronize)
        self.stage_events = {}  # side -> {stage: (start, end)} from render(timing="events")
        self.rt_events = None  # RealtimeRenderer: ({"raster"|"gbuffer": (start, end)}, [(start, end) per side], [side names])
        self.header, self.ms = {}, {}
        self.header_extra = {}
        self.x0 = {}  # part name -> first column (stream px) of a cropped split side
        self.t_ship = None  # perf_counter when the message was handed to the IOLoop (None: dropped)

    def release(self, pool):
        for t in self.host.values():
            pool.put(t)
        self.host = {}

    def finish(self):
        with self.sh.cond:
            if not self.done_once:
                self.done_once = True
                self.sh.pipe -= 1
                self.sh.cond.notify_all()

    def gpu_ms(self):
        """Per-stage GPU timeline ms from the events (call after the last event completed: no wait)."""
        out = {}
        for (_, a), (name, b) in zip(self.marks, self.marks[1:]):
            side, _, stage = name.rpartition(".")
            v = a.elapsed_time(b)
            (out.setdefault(side, {}) if side else out)[stage] = v
        if len(self.marks) > 1:
            out["gpu_total"] = self.marks[0][1].elapsed_time(self.marks[-1][1])
        if self.rt_events:
            ev, sides, names = self.rt_events
            try:
                for k, (a, b) in ev.items():
                    out[k] = a.elapsed_time(b)
                for name, (a, b) in zip(names, sides):
                    out.setdefault(name, {})["side"] = a.elapsed_time(b)
                if "raster" in ev and self.marks:
                    out["gpu_total"] = ev["raster"][0].elapsed_time(self.marks[-1][1])
            except RuntimeError:
                pass
        for side, evs in self.stage_events.items():
            for stage, (a, b) in evs.items():
                try:
                    out.setdefault(side, {})[stage] = a.elapsed_time(b)
                except RuntimeError:
                    pass
        for side, evs in self.dec_events.items():
            try:
                out.setdefault(side, {})["decode"] = float(sum(a.elapsed_time(b) for a, b in evs))
            except RuntimeError:  # events not recorded (e.g. empty pixel set)
                pass
        return out


class Encoder(threading.Thread):
    """Latest-wins JPEG stage between the render thread and the IOLoop."""

    def __init__(self, rt):
        super().__init__(name="encoder", daemon=True)
        self.rt, self.cond, self.job = rt, threading.Condition(), None
        self.pool = concurrent.futures.ThreadPoolExecutor(2, thread_name_prefix="jpeg")
        self.dropped = 0

    def submit(self, job):
        with self.cond:
            if self.job is not None:  # never started: a newer frame replaces it
                self.job.release(self.rt.pinned)
                self.job.finish()
                self.dropped += 1
            self.job = job
            self.cond.notify_all()

    def run(self):
        torch.cuda.set_device(self.rt.args.gpu)
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.job is not None)
                job, self.job = self.job, None
            try:
                self.process(job)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                job.release(self.rt.pinned)
                job.finish()
                self.rt.status(f"encode error: {type(e).__name__}: {e}", "error")

    def process(self, job):
        t = time.perf_counter()
        job.marks[-1][1].synchronize()  # the copies into the pinned buffers (releases the GIL)
        job.ms["wait"] = (time.perf_counter() - t) * 1e3
        job.ms.update(job.gpu_ms())
        names = list(job.host)
        t = time.perf_counter()
        q = int(job.header["quality"])
        parts = list(self.pool.map(lambda n: encode_jpeg(job.host[n].numpy(), q), names))
        job.ms["encode"] = (time.perf_counter() - t) * 1e3
        sizes = {n: tuple(job.host[n].shape[:2]) for n in names}
        job.release(self.rt.pinned)
        self.rt.ship(job, list(zip(names, parts)), sizes)


class FlipCPU(threading.Thread):
    """FLIP view without sixteen.flip_torch: one FLIP evaluation at a time in the flip_worker.py subprocess."""

    def __init__(self, rt):
        super().__init__(name="flip-cpu", daemon=True)
        self.rt, self.cond, self.job, self.proc = rt, threading.Condition(), None, None
        self.busy = False  # guarded by sh.cond: the render thread starts a FLIP frame only when this is False

    def submit(self, job):
        with self.cond:
            if self.job is not None:  # (the render thread waits for busy == False, so this should not happen)
                self.job.release(self.rt.pinned)
                self.job.finish()
            self.job = job
            self.cond.notify_all()

    def ensure_proc(self):
        if self.proc is None or self.proc.poll() is not None:
            self.proc = subprocess.Popen([sys.executable, str(HERE / "flip_worker.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        return self.proc

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()

    def run(self):
        torch.cuda.set_device(self.rt.args.gpu)
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.job is not None)
                job, self.job = self.job, None
            try:
                self.process(job)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                job.release(self.rt.pinned)
                job.finish()
                self.stop()
                self.proc = None
                self.rt.status(f"FLIP (CPU worker) error: {type(e).__name__}: {e}", "error")
            finally:
                with self.rt.sh.cond:
                    self.busy = False
                    self.rt.sh.cond.notify_all()

    def process(self, job):
        t = time.perf_counter()
        job.marks[-1][1].synchronize()
        job.ms["wait"] = (time.perf_counter() - t) * 1e3
        job.ms.update(job.gpu_ms())
        ref, test = job.host["flip_ref"], job.host["flip_test"]
        H, W = ref.shape[:2]
        proc = self.ensure_proc()
        t = time.perf_counter()
        proc.stdin.write(struct.pack("<II", H, W))
        proc.stdin.write(memoryview(ref.numpy()).cast("B"))
        proc.stdin.write(memoryview(test.numpy()).cast("B"))
        proc.stdin.flush()
        job.release(self.rt.pinned)
        head = proc.stdout.read(4)
        if len(head) < 4:
            raise RuntimeError("FLIP worker exited")
        if struct.unpack("<I", head)[0] != 0:
            n = struct.unpack("<I", proc.stdout.read(4))[0]
            raise RuntimeError(proc.stdout.read(n).decode(errors="replace"))
        mean, secs = struct.unpack("<ff", proc.stdout.read(8))
        raw = proc.stdout.read(H * W * 4)
        if len(raw) < H * W * 4:
            raise RuntimeError("FLIP worker exited")
        job.ms["flip_cpu"] = (time.perf_counter() - t) * 1e3
        err = np.frombuffer(raw, np.float32).reshape(H, W)
        vmax = float(job.header["flip_max"])
        img = magma_lut()[np.clip(err * (255.0 / vmax) + 0.5, 0, 255).astype(np.uint8)]
        w, h = job.header["stream"]
        if (w, h) != (W, H):
            img = np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))
        job.header["flip"] = dict(mean=float(mean), vmax=vmax, backend="cpu", worker_ms=secs * 1e3)
        t = time.perf_counter()
        jpeg = encode_jpeg(img, int(job.header["quality"]))
        job.ms["encode"] = (time.perf_counter() - t) * 1e3
        self.rt.ship(job, [("flip", jpeg)], {"flip": (h, w)})


# ---------------------------------------------------------------- render thread


class RenderThread(threading.Thread):
    def __init__(self, args, shared, presets, loop):
        super().__init__(name="render", daemon=True)
        self.args, self.sh, self.presets, self.loop = args, shared, presets, loop
        self.sources = {}  # kind -> (source, info summary); LRU order (most recent last)
        self.frame = 0
        self.taa = {"left": None, "right": None}  # Renderer.render path
        self.rtaa = {}  # RealtimeRenderer path: one RealtimeTAA per side, reset() (a new object means a new graph)
        self.rt = None
        self.prev_dense = None
        self.prev = None  # previous snapshot, to detect what changed
        self.static = 0
        self.frame_id = 0
        self.keep = ()  # kinds the current frame uses (never evicted)
        self.pinned = PinnedPool()
        self.encoder = Encoder(self)
        self.flip_cpu = FlipCPU(self)
        # scoreboard (render thread only): bookkeeping, frames whose metrics are still on the GPU, TAA ages
        self.score = Scoreboard()
        self.score_pending = collections.deque()
        self.score_ship = collections.deque()  # (job, kinds on screen) until the job is delivered or dropped: stream rate
        self.score_lut = {}  # (kind, fitted indices) -> bool [n_materials] on the GPU
        self.age = {"left": 0, "right": 0, "ref": 0}  # frames since each TAA history was reset ("ref": hidden reference)
        self.ref_last = None  # (kind, taa) of the hidden reference rendered in the previous frame, or None
        self.score_baseline_done = False

    # ---- messages to clients (always through the IOLoop)
    def broadcast(self, msg):
        self.loop.add_callback(Server.broadcast_json, self.sh, msg)

    def status(self, text, level="info"):
        print(f"[viewer] {level}: {text}", flush=True)
        self.broadcast(dict(type="status", level=level, text=text))

    def ship(self, job, parts, sizes):
        """Encoder / FLIP thread -> IOLoop: lay out the parts after the header and deliver."""
        off, meta = 0, []
        for name, data in parts:
            h, w = sizes[name]
            meta.append(dict(name=name, off=off, len=len(data), w=w, h=h, x0=job.x0.get(name, 0)))
            off += len(data)
        job.ms["server"] = (time.perf_counter() - job.t0) * 1e3  # snapshot -> ready to send
        job.header.update(parts=meta, bytes=off, ms=job.ms)
        job.t_ship = time.perf_counter()
        self.loop.add_callback(Server.deliver, self.sh, job, b"".join(d for _, d in parts))

    # ---- sources
    def get_source(self, kind):
        """-> ((source, info summary), None) or (None, error text). Builds on first use, then cached."""
        if kind in self.sources:
            self.sources[kind] = self.sources.pop(kind)  # mark most recently used
            return self.sources[kind], None
        self.status(f"loading {kind}…", "loading")
        t = time.perf_counter()
        try:
            if kind not in decoders.SOURCE_KINDS:
                raise ValueError(f"unknown source kind {kind!r}")
            src, info = decoders.build_source(self.r, self.scene, kind, self.args.fit)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001 (any failure becomes a message, not a crash)
            traceback.print_exc()
            return None, f"{kind}: {type(e).__name__}: {e}"
        self.sources[kind] = (src, info_summary(kind, info))
        self.score.set_info(kind, self.sources[kind][1], (info or {}).get("per_material"))
        self.evict()
        self.status(f"{kind} ready ({time.perf_counter() - t:.1f} s)", "ready")
        return self.sources[kind], None

    def evict(self):
        keep = set(self.keep)
        while len(self.sources) > self.args.cache:
            old = next((k for k in self.sources if k not in keep), None)
            if old is None:
                break
            del self.sources[old]
            torch.cuda.empty_cache()
            print(f"[viewer] evicted {old} from the source cache", flush=True)

    def resolve_side(self, snap, side, fallback):
        """Built source for snap[side]. On failure: revert that side to `fallback` (unless a client has asked for
        something else meanwhile), tell the clients (state first, then the error), and use the fallback."""
        got, err = self.get_source(snap[side])
        if got is not None:
            return got
        failed, snap[side] = snap[side], fallback if fallback != snap[side] else "original"
        with self.sh.cond:
            reverted = self.sh.state[side] == failed
            if reverted:
                self.sh.state[side] = snap[side]
        if reverted:
            self.broadcast(dict(type="state", state={side: snap[side]}))
        self.status(err, "error")
        got, err = self.get_source(snap[side])
        if err:
            self.status(err, "error")
        return got

    # ---- scoreboard (render thread; see scoreboard.py and README "Scoreboard")
    def score_baseline(self):
        """NVFP4 baseline bytes and the fit directory's fitted materials, from the checkpoints on the CPU (no decoders
        built; ~0.6 s for 14 fits). A built neural-v2's info bytes take precedence (same numbers)."""
        self.score_baseline_done = True
        try:
            from sixteen.render.neural_ref import load_all_fits

            fits = load_all_fits(self.scene, self.args.fit, "cpu", target=False, decode=False)
            if not fits:
                raise FileNotFoundError(f"no NVFP4 fits in {self.args.fit}")
            self.score.set_baseline_from_checkpoints(
                neural=sum(decoders._nvfp4_bytes(f["model"]) for f in fits), bc_top=sum(decoders.bc_top_bytes(f["stem"]) for f in fits),
                fits=len(fits), fitted=[i for f in fits for i in f["indices"]])
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            if self.score.baseline is None:
                self.score.baseline = dict(error=f"baseline bytes unavailable: {type(e).__name__}: {e}")

    def score_ref_source(self, snap):
        """Built reference source, or None after reverting the reference setting (build failed)."""
        ref = snap["reference"]
        got, err = self.get_source(ref)
        if got is not None:
            return got
        fallback = "original-stf" if ref != "original-stf" else "original"
        with self.sh.cond:
            reverted = self.sh.state["reference"] == ref
            if reverted:
                self.sh.state["reference"] = fallback
        if reverted:
            self.broadcast(dict(type="state", state={"reference": fallback}))
        self.status(f"scoreboard reference: {err}", "error")
        return None

    def score_mask(self, kind, gbuf):
        """[H, W] bool, rows top-down (as the display images): pixels of the materials counted as fitted for `kind`."""
        fitted = tuple(self.score.fitted(kind))
        lut = self.score_lut.get(fitted)
        if lut is None:
            lut = torch.zeros(len(self.scene.materials), dtype=torch.bool, device=gbuf["mat"].device)
            if fitted:
                lut[torch.tensor(fitted, device=lut.device)] = True
            self.score_lut[fitted] = lut
        return (lut[gbuf["mat"].clamp(min=0)] & gbuf["valid"]).flip(0)

    def score_plan(self, snap, prev, need, srcs, dense, reset_all, reset_sides):
        """Which displayed side is measured against which image this frame: the other displayed side when it shows the
        reference kind, else a hidden reference side (realtime path only). Also resets the hidden side's TAA in step
        with the measured sides, so both histories cover the same frames and jitter offsets."""
        ref = snap["reference"]
        if snap["reset_stats"] != self.score.reset_seen:
            self.score.reset_seen = snap["reset_stats"]
            self.score.reset_stats()
        kick = prev is None or not prev["scoreboard"] or prev["reference"] != ref or prev["reset_stats"] != snap["reset_stats"]
        if kick:
            # restart the settle count (not the TAA): a still view keeps rendering long enough to be measured
            self.static = 0
            if not self.score_baseline_done:
                self.status("scoreboard: reading the NVFP4 checkpoints for the baseline bytes…", "loading")
                self.score_baseline()
                self.status("scoreboard ready", "ready")
            if flip_gpu() is None:
                flip_gpu(retry=True)
        notes = []
        pairs = []
        if flip_gpu() is None:
            notes.append(f"sixteen.flip_torch unavailable ({_flip_gpu['err']}): no accuracy numbers")
        else:
            for s in need:
                other = next((o for o in need if o != s and snap[o] == ref), None)
                if other is not None:
                    pairs.append((s, other))
                elif not (snap[s] == ref and len(need) > 1):  # (the reference shown next to another source: not measured)
                    pairs.append((s, "ref"))
        hidden = any(rs == "ref" for _, rs in pairs)
        ref_src = None
        if hidden and not dense:
            notes.append("the hidden reference side needs the realtime render path: only on-screen pairs are measured")
            hidden = False
        if hidden:
            ref_src = self.score_ref_source(snap)
            if ref_src is not None and not supports_dense(ref_src[0]):
                notes.append(f"reference {ref} has no realtime path: pick another reference")
                ref_src = None
            hidden = ref_src is not None
        if not hidden:
            pairs = [p for p in pairs if p[1] != "ref"]
        else:
            key = (ref, bool(snap["taa"]))
            if reset_all or self.ref_last != key or any(s in reset_sides for s, rs in pairs if rs == "ref"):
                self.rtaa["ref"].reset()
                self.age["ref"] = 0
        self.score.notes = notes
        return dict(kick=kick, ref=ref, pairs=pairs, hidden=hidden, ref_src=ref_src, tick=self.frame_id % snap["every"] == 0)

    def score_frame(self, snap, job, plan, need, W, H, disp_f, view_err, gbuf):
        """Queue this frame's metric work after its copies; the numbers are folded by score_poll once complete."""
        on_screen = {s: snap[s] for s in need}
        for k in on_screen.values():
            self.score.mark_used(k)
        rec = dict(job=job, on_screen=on_screen, t=job.t0, captured=bool(job.header_extra.get("captured")), ref=None,
                   ref_ev=None, flip_ev=None, host=None, pairs=[], n_all=float(W * H))
        hdr = None
        if plan is None:
            self.ref_last = None
        else:
            ref, taa_on = plan["ref"], bool(snap["taa"])
            ref_img = None
            # with TAA the hidden reference renders every frame (its history must cover the same frames and jitter
            # offsets as the measured side's); without TAA only on measured frames
            if plan["hidden"] and (taa_on or plan["tick"]):
                cap = self.rt.captures
                ref_img = self.rt.side(plan["ref_src"][0], taa=self.rtaa["ref"] if taa_on else None)
                self.age["ref"] += 1
                rec["ref"] = ref
                # the side's own events (around its graph replay, as the displayed sides' "side" ms); a capture is no timing
                evs = getattr(self.rt, "_side_ev", None)
                rec["ref_ev"] = evs[-1] if evs and self.rt.captures == cap else None
                self.ref_last = (ref, taa_on)
            else:
                self.ref_last = None
            warm = lambda side: not taa_on or self.age[side] >= TAA_WARMUP
            ft = flip_gpu()
            measured, stats = [], []
            if ft is not None and (plan["tick"] or view_err is not None):
                f0 = torch.cuda.Event(enable_timing=True)
                f0.record()
                for s, rs in plan["pairs"]:
                    reuse = view_err is not None and (s, rs) == ("right", "left")  # the FLIP view's own map: free
                    if (rs == "ref" and ref_img is None) or not (warm(s) and warm(rs)) or not (plan["tick"] or reuse):
                        continue
                    if reuse:
                        err = view_err
                    else:
                        err = ft.flip_error(ref_img.float() / 255 if rs == "ref" else disp_f(rs), disp_f(s))
                    m = self.score_mask(snap[s], gbuf)
                    d = torch.float64
                    stats.append(torch.stack([(err * m).sum(dtype=d), m.sum(dtype=d), err.sum(dtype=d)]))
                    measured.append((snap[s], s, rs))
                if stats:
                    dev_stats = torch.stack(stats)
                    host = torch.empty(dev_stats.shape, dtype=torch.float64, pin_memory=True)
                    host.copy_(dev_stats, non_blocking=True)
                    f1 = torch.cuda.Event(enable_timing=True)
                    f1.record()
                    rec.update(host=host, flip_ev=(f0, f1), pairs=[(k, ref) for k, _, _ in measured])
            hdr = dict(reference=ref, hidden=rec["ref"], every=snap["every"], measured=[[s, rs] for _, s, rs in measured],
                       pairs=[list(p) for p in plan["pairs"]])
        rec["done"] = torch.cuda.Event()
        rec["done"].record()
        self.score_pending.append(rec)
        while len(self.score_pending) > 64:  # (cannot happen while frames complete; bounded anyway)
            self.score_pending.popleft()
        return hdr

    def score_poll(self):
        """Fold the metrics of completed frames (event.query(): never waits)."""
        el = lambda ev: ev[0].elapsed_time(ev[1]) if ev else None
        while self.score_pending and self.score_pending[0]["done"].query():
            rec = self.score_pending.popleft()
            try:
                m = rec["job"].gpu_ms()
            except RuntimeError:
                m = {}
            cap = rec["captured"]
            for side, kind in rec["on_screen"].items():
                sm = m.get(side) or {}
                side_ms = sm.get("side")
                if side_ms is None and any(k in sm for k in ("texshade", "taa")):  # Renderer.render path
                    side_ms = sm.get("texshade", 0.0) + sm.get("taa", 0.0)
                self.score.add_speed(kind, None if cap else side_ms, sm.get("decode"), None if cap else m.get("gpu_total"))
            ref_ms, flip_ms = el(rec["ref_ev"]), el(rec["flip_ev"])
            if ref_ms is not None:
                self.score.add_speed(rec["ref"], ref_ms, hidden=True)
            self.score.add_cost(ref_ms, flip_ms)
            if rec["host"] is not None:
                for (kind, ref), (sf, nf, sa) in zip(rec["pairs"], rec["host"].tolist()):
                    self.score.add_flip(kind, ref, sf, nf, sa, rec["n_all"])
            self.score_ship.append((rec["job"], list(rec["on_screen"].values())))
            rec["job"] = None
        # rate of frames actually handed to the clients (frames replaced by a newer one in the encoder do not count)
        while self.score_ship and self.score_ship[0][0].done_once:
            job, kinds = self.score_ship.popleft()
            if job.t_ship is not None:
                for kind in kinds:
                    self.score.add_speed(kind, t=job.t_ship)
        while len(self.score_ship) > 64:
            self.score_ship.popleft()

    def score_send(self, snap, force=False):
        """Scoreboard message to the clients, at most every SCORE_PERIOD s and only when something changed."""
        if not snap.get("scoreboard"):
            return
        now = time.time()
        if not force and (now - self.score.t_sent < SCORE_PERIOD or not self.score.changed):
            return
        self.score.t_sent, self.score.changed = now, False
        on_screen = {s: snap[s] for s in SIDES_OF[snap["view"]]}
        ft = flip_gpu()
        self.broadcast(self.score.message(snap["reference"], snap["every"], on_screen, self.ref_last[0] if self.ref_last else None,
                                          bool(snap["taa"]), "sixteen.flip_torch (GPU)" if ft is not None else None))

    # ---- main loop
    def ready(self):
        """Under sh.cond: should a frame start now?"""
        sh = self.sh
        if not (sh.clients and sh.want_frame() and (sh.dirty or self.animating())):
            return False
        return not (sh.state["view"] == "flip" and self.flip_cpu.busy)

    def run(self):
        try:
            torch.cuda.set_device(self.args.gpu)
            self.status(f"loading scene {self.args.scene}…", "loading")
            self.scene = load_scene(self.args.scene)
            self.r = Renderer(self.scene)
            if RealtimeRenderer is not None and not self.args.no_realtime:
                self.rt = RealtimeRenderer(self.r, graphs=True, max_graphs=8, fused_shade=True)
                self.rtaa = {"left": RealtimeTAA(alpha=0.1), "right": RealtimeTAA(alpha=0.1), "ref": RealtimeTAA(alpha=0.1)}
            props = torch.cuda.get_device_properties(self.args.gpu)
            self.gpu_uuid = str(getattr(props, "uuid", "") or "")
            self.loop.add_callback(Server.set_gpu, self.sh, props.name, self.gpu_uuid)
            self.status(f"scene {self.args.scene} ready", "ready")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.status(f"scene load failed: {type(e).__name__}: {e}", "error")
            return
        self.encoder.start()
        self.flip_cpu.start()
        while True:
            with self.sh.cond:
                self.sh.cond.wait_for(lambda: self.sh.stop or self.ready(), timeout=SCORE_PERIOD if (self.score_pending or self.score_ship) else 1.0)
                if self.sh.stop:
                    return
                idle = not self.ready()
                if not idle:
                    snap = copy.deepcopy(self.sh.state)
                    # the newest input of each connection that this snapshot includes, captured under the same lock
                    echo = {c: (c.in_seq, c.in_t) for c in self.sh.clients}
                    self.sh.dirty = False
                    self.sh.pipe += 1
            if idle:  # fold the metrics of the last frames and send them (no frame message carries them now)
                try:
                    self.score_poll()
                    if self.prev is not None:
                        self.score_send(self.prev)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
                continue
            job = Job(self.sh, echo)
            try:
                self.render_one(snap, job)
            except Exception as e:  # noqa: BLE001 (never let the render thread die)
                traceback.print_exc()
                job.release(self.pinned)
                job.finish()
                self.status(f"render error: {type(e).__name__}: {e}", "error")
                self.prev = None
                time.sleep(0.5)

    def animating(self):
        return self.prev is not None and not self.prev["freeze"] and self.static < SETTLE_FRAMES

    def render_one(self, snap, job):
        r, view = self.r, snap["view"]
        prev = self.prev
        need = SIDES_OF[view]
        self.score_poll()
        score_on = bool(snap["scoreboard"])
        self.keep = (tuple(snap[s] for s in need) + ((prev["left"], prev["right"]) if prev else ())
                     + ((snap["reference"],) if score_on else ()))
        srcs = {}
        for side in need:
            fallback = prev[side] if prev else "original"
            srcs[side] = self.resolve_side(snap, side, fallback)
            if srcs[side] is None:
                raise RuntimeError("no usable texture source")
        dense = self.rt is not None and all(supports_dense(srcs[s][0]) for s in need)
        use_gpu_flip = (view == "flip" and self.args.flip != "cpu"
                        and flip_gpu(retry=prev is None or prev["view"] != "flip") is not None)
        W, H = SIZES.get(snap["size"], SIZES["720p"])
        sw, sh_ = max(2, int(round(W * snap["scale"] / 2)) * 2), max(2, int(round(H * snap["scale"] / 2)) * 2)
        preset = self.presets.get(snap["preset"], next(iter(self.presets.values())))
        cam = camera_from_pose(snap["pose"], preset)

        # what changed since the previous frame
        visual = lambda s: {k: v for k, v in s.items() if k not in NOT_VISUAL}
        changed = prev is None or visual(snap) != visual(prev)
        reset_all = prev is None or any(snap[k] != prev[k] for k in ("size", "teleport", "taa", "preset")) or dense != self.prev_dense
        self.prev_dense = dense
        reset_sides = set()
        for side in ("left", "right"):
            rendered_last = prev is not None and side in SIDES_OF[prev["view"]]
            if reset_all or not rendered_last or snap[side] != prev[side] or self.taa[side] is None:
                self.taa[side] = TAA(alpha=0.1)
                if side in self.rtaa:
                    self.rtaa[side].reset()
                self.age[side] = 0
                reset_sides.add(side)
        self.static = 0 if changed else self.static + 1
        plan = self.score_plan(snap, prev, need, srcs, dense, reset_all, reset_sides) if score_on else None
        if not snap["freeze"] and prev is not None:
            self.frame += 1
        self.prev = snap
        jitter = jitter_at(self.frame) if snap["taa"] else (0.0, 0.0)

        def mark(name):  # CUDA event at a stage boundary: timing without synchronizing
            e = torch.cuda.Event(enable_timing=True, blocking=True)
            e.record()
            job.marks.append((name, e))

        def display(rgb):  # linear, rows bottom-up -> display sRGB in [0, 1], rows top-down
            return to_display(rgb).flip(0).clamp(0, 1)

        def to8(img, w, h):  # float [H, W, 3] in [0, 1] -> uint8 [h, w, 3] (antialiased downscale if smaller)
            if (w, h) != (img.shape[1], img.shape[0]):
                img = F.interpolate(img.permute(2, 0, 1)[None], size=(h, w), mode="bilinear", antialias=True, align_corners=False)[0].permute(1, 2, 0)
            return img.mul(255).add_(0.5).clamp_(0, 255).byte().contiguous()

        if dense:
            # RealtimeRenderer: raster on its own stream, then per side one CUDA-graph replay (texture, shading, TAA,
            # tone map, uint8). side() returns a static buffer, valid until the next side() of the same pair: the
            # copies below are queued on this stream before that.
            captures = self.rt.captures
            self.rt.begin(cam, W, H, frame=self.frame, jitter=jitter, ambient=float(snap["ambient"]))
            img8 = {side: self.rt.side(srcs[side][0], taa=self.rtaa[side] if snap["taa"] else None) for side in need}
            job.rt_events = (dict(getattr(self.rt, "_ev", {}) or {}), list(getattr(self.rt, "_side_ev", []) or []), list(need))
            mark("sides")
            job.header_extra["captured"] = self.rt.captures - captures  # one-off graph captures in this frame (a hitch)
            disp_f = lambda side: img8[side].float() / 255  # display sRGB in [0, 1], rows top-down
            disp_8 = lambda side, w, h: img8[side] if (w, h) == (W, H) else to8(disp_f(side), w, h)
        else:
            mark("start")
            gb = r.rasterize(cam, W, H, jitter)
            mark("raster")
            any_valid = bool(gb["valid"].any())  # one host sync; sources may not handle an empty pixel set (sky only)
            disp = {}
            for side in need:
                src, summ = srcs[side]
                if any_valid:
                    out = r.render(src, cam, W, H, frame=self.frame, jitter=jitter, gb=gb, timing=RENDER_TIMING, ambient=float(snap["ambient"]))
                    rgb = out["rgb"]
                    if isinstance(out.get("events"), dict):
                        job.stage_events[side] = {k: v for k, v in out["events"].items() if k in ("texture", "shade")}
                    evs = getattr(src, "_events", None)  # decoder launch events: reading decode_ms would synchronize
                    if isinstance(evs, list) and evs:
                        job.dec_events[side] = list(evs)
                else:
                    rgb = torch.tensor(SKY, device=gb["valid"].device).expand(H, W, 3).contiguous()
                mark(f"{side}.texshade")  # texture (incl. decode) + shading
                if snap["taa"]:
                    rgb = self.taa[side].resolve(rgb, gb, cam, W, H)
                    mark(f"{side}.taa")
                disp[side] = display(rgb)
            disp_f = lambda side: disp[side]
            disp_8 = lambda side, w, h: to8(disp[side], w, h)

        for side in need:
            self.age[side] += 1
        imgs, flip_info, view_err = {}, None, None
        if view == "flip":
            dl, dr = disp_f("left"), disp_f("right")
            if use_gpu_flip:
                ft = flip_gpu()
                err = view_err = ft.flip_error(dl, dr)
                vmax = float(snap["flip_max"])
                m8 = ft.magma_rgb(err, vmax)
                imgs["flip"] = to8(m8.float() / 255, sw, sh_) if (sw, sh_) != (W, H) else m8.contiguous()
                mark("flip")
                flip_info = dict(mean=err.mean(), vmax=vmax, backend="gpu")
            else:
                imgs["flip_ref"], imgs["flip_test"] = disp_8("left", W, H), disp_8("right", W, H)  # full res for the CPU worker
        else:
            for side in need:
                imgs[side] = disp_8(side, sw, sh_)
            if view == "split":
                # Both sides go to the browser, which composites them at its divider. Moving camera: each side only
                # around its visible part (divider +- margin; past the margin the browser shows that region from an
                # earlier frame for one round trip). Full sides when the image will hold still (TAA settled,
                # freeze) or the sides' content was replaced, so divider drags then never need the server.
                full = (self.args.split_margin >= 1 or snap["freeze"] or self.static >= SETTLE_FRAMES - 1 or prev is None
                        or prev["view"] != "split" or reset_all or snap["left"] != prev["left"] or snap["right"] != prev["right"]
                        or snap["scale"] != prev["scale"])
                if not full:
                    x, m = snap["divider"] * sw, self.args.split_margin * sw
                    xr = min(sw, max(MCU, int(math.ceil((x + m) / MCU)) * MCU))
                    xl = max(0, min(sw - MCU, int(math.floor((x - m) / MCU)) * MCU))
                    imgs["left"] = imgs["left"][:, :xr].contiguous()
                    imgs["right"] = imgs["right"][:, xl:].contiguous()
                    job.x0["right"] = xl
                with self.sh.cond:
                    self.sh.split_full = full
        mark("convert")
        for name, img in imgs.items():  # async copy into pinned buffers, same stream (ordered after the producers)
            job.host[name] = self.pinned.get(img.shape)
            job.host[name].copy_(img, non_blocking=True)  # as realtime.frame_to_host_uint8, own buffers
        if flip_info is not None:
            mean_host = torch.empty((), dtype=torch.float32, pin_memory=True)
            mean_host.copy_(flip_info.pop("mean"), non_blocking=True)
            flip_info["mean_host"] = mean_host
        mark("copy")  # the encoder waits for this event
        # scoreboard: hidden reference side, FLIP sums and their readback, queued after the frame's copies so the
        # encoder (which waits for "copy") never waits for them
        score_hdr = self.score_frame(snap, job, plan, need, W, H, disp_f, view_err, self.rt.gb() if dense else gb)

        self.frame_id += 1
        job.ms["submit"] = (time.perf_counter() - job.t0) * 1e3  # render thread CPU wall (incl. the host syncs)
        job.header = dict(
            type="frame", id=self.frame_id, frame=self.frame, W=W, H=H, stream=(sw, sh_), view=view, taa=snap["taa"],
            static=self.static, sources={side: summ for side, (src, summ) in srcs.items()}, quality=snap["quality"],
            flip_max=snap["flip_max"], t_server=time.time(), path="realtime" if dense else "render", **job.header_extra,
        )
        if flip_info is not None:
            job.header["flip_pending"] = flip_info
        if score_hdr is not None:
            job.header["score"] = score_hdr
        if view != "split":
            with self.sh.cond:
                self.sh.split_full = False
        if view == "flip" and not use_gpu_flip:
            with self.sh.cond:
                self.flip_cpu.busy = True
            self.flip_cpu.submit(job)
        else:
            self.encoder.submit(job)
        self.score_send(snap, force=bool(plan and plan["kick"]))


class Server:
    """IOLoop-side helpers (static methods so the other threads can schedule them with add_callback)."""

    gpu = dict(name=None, uuid=None, util=None, all=None, t=None)

    @staticmethod
    def broadcast_json(sh, msg):
        for c in list(sh.clients):
            c.send_json(msg)

    @staticmethod
    def deliver(sh, job, payload):
        h = job.header
        fp = h.pop("flip_pending", None)
        if fp is not None:  # GPU FLIP mean: copied with the frame, complete now
            h["flip"] = dict(mean=float(fp["mean_host"]), vmax=fp["vmax"], backend=fp["backend"])
        srv = job.ms.get("server")
        if isinstance(srv, float):
            sh.frame_ms = srv if sh.frame_ms is None else 0.9 * sh.frame_ms + 0.1 * srv
        try:
            for c in list(sh.clients):
                seq, t = job.echo.get(c, (0, None))
                c.push(dict(h, seq=seq, t=t, inflight=c.limit()), payload)
        finally:
            job.finish()

    @staticmethod
    def set_gpu(sh, name, uuid):
        Server.gpu.update(name=name, uuid=uuid)
        Server.broadcast_json(sh, Server.gpu_msg())

    @staticmethod
    def gpu_msg():
        return dict(type="gpu", **Server.gpu)


def query_gpus():
    """[(index, uuid, util %, mem used MiB, mem total MiB)] from nvidia-smi, or [] if it fails."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        rows = [[x.strip() for x in line.split(",")] for line in out.strip().splitlines()]
        return [(int(r[0]), r[1], float(r[2]), float(r[3]), float(r[4])) for r in rows if len(r) == 5]
    except Exception:  # noqa: BLE001
        return []


async def gpu_poller(sh, every):
    loop = asyncio.get_running_loop()
    while True:
        if sh.clients:
            rows = await loop.run_in_executor(None, query_gpus)  # off the IOLoop and the render thread
            if rows:
                mine = next((r for r in rows if Server.gpu["uuid"] and Server.gpu["uuid"] in r[1]), None)
                Server.gpu.update(util=mine[2] if mine else None, all=[dict(index=r[0], util=r[2], mem=r[3], total=r[4]) for r in rows], t=time.time())
                Server.broadcast_json(sh, Server.gpu_msg())
        await asyncio.sleep(every)


class ViewerSocket(tornado.websocket.WebSocketHandler):
    def initialize(self, sh, token, hello):
        self.sh, self.token, self.hello = sh, token, hello
        self.inflight = 0
        self.sent_at = collections.deque()  # send times of unacked frames
        self.ack_ms = None  # EMA of send -> ack (network both ways + browser decode / draw)
        self.held = None  # newest frame skipped because the client had no room; sent on its next ack
        self.authed = False
        self.in_seq, self.in_t = 0, None  # this connection's newest input (guarded by sh.cond)

    def limit(self):
        """Frames this client may have outstanding (pipeline + unacked); read under sh.cond.

        Auto (--inflight 0): 1 while a round trip to the browser is short next to a frame (the next frame then
        starts from fresher input and costs little throughput), else 2, so rendering overlaps the network."""
        if self.sh.max_inflight:
            return self.sh.max_inflight
        if self.ack_ms is None or self.sh.frame_ms is None:
            return 2
        return 1 if self.ack_ms < AUTO_INFLIGHT_RATIO * self.sh.frame_ms else 2

    def get_compression_options(self):
        return None  # JPEG does not compress further

    async def get(self, *args, **kwargs):
        # check the token before the WebSocket upgrade: a refused client never gets a connection
        if self.token and not hmac.compare_digest(self.get_argument("t", ""), self.token):
            raise tornado.web.HTTPError(403)
        self.authed = True
        await super().get(*args, **kwargs)

    def push(self, header, payload):
        """Send a frame if the client has room, else hold it (latest wins) until the next ack. IOLoop only."""
        with self.sh.cond:
            if self.inflight >= self.limit():
                self.held = (header, payload)
                return
            self.inflight += 1
        self.held = None
        self.sent_at.append(time.perf_counter())
        hb = json.dumps(header).encode()
        try:
            self.write_message(struct.pack("<I", len(hb)) + hb + payload, binary=True)
        except tornado.websocket.WebSocketClosedError:
            pass

    def open(self):
        if not self.authed:
            self.close()
            return
        self.set_nodelay(True)
        with self.sh.cond:
            self.sh.clients.add(self)
            self.sh.dirty = True
            state = copy.deepcopy(self.sh.state)
            self.sh.cond.notify_all()
        self.send_json(dict(self.hello, state=state))
        if Server.gpu["name"]:
            self.send_json(Server.gpu_msg())
        print(f"[viewer] client connected ({len(self.sh.clients)} total)", flush=True)

    def on_message(self, message):
        if not self.authed or isinstance(message, bytes):
            return
        try:
            msg = json.loads(message)
        except ValueError:
            return
        if not isinstance(msg, dict):
            return
        kind = msg.get("type")
        if kind == "ack":
            with self.sh.cond:
                self.inflight = max(0, self.inflight - 1)
                if self.sent_at:
                    ms = (time.perf_counter() - self.sent_at.popleft()) * 1e3
                    self.ack_ms = ms if self.ack_ms is None else 0.8 * self.ack_ms + 0.2 * ms
                self.sh.cond.notify_all()
            if self.held is not None:
                self.push(*self.held)
        elif kind == "ping":
            t = msg.get("t")
            self.send_json(dict(type="pong", t=t if _num(t) else None))
        elif kind == "state":
            raw = msg.get("state", {})
            bad = self.sh.update(raw, self)
            if bad:  # tell this client, and put its controls back to the current values
                shown = ", ".join(f"{k}={str(raw.get(k))[:40]!r}" for k in bad) if isinstance(raw, dict) else "state"
                self.send_json(dict(type="status", level="error", text=f"ignored invalid setting(s): {shown}"))
                with self.sh.cond:
                    cur = {k: copy.deepcopy(self.sh.state[k]) for k in bad if k in self.sh.state}
                self.send_json(dict(type="state", state=cur))

    def on_close(self):
        with self.sh.cond:
            self.sh.clients.discard(self)
            self.sh.cond.notify_all()
        print(f"[viewer] client disconnected ({len(self.sh.clients)} left)", flush=True)

    def send_json(self, msg):
        try:
            self.write_message(json.dumps(msg))
        except tornado.websocket.WebSocketClosedError:
            pass


class NoCacheStatic(tornado.web.StaticFileHandler):
    def set_extra_headers(self, path):
        self.set_header("Cache-Control", "no-cache")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="bind address; keep 127.0.0.1 on a shared machine and tunnel")
    ap.add_argument("--scene", default="BistroInterior")
    ap.add_argument("--fit", default="out/bistro-v2", help="fit directory passed to build_source")
    ap.add_argument("--size", default="1280x720", choices=["1280x720", "1920x1080"])
    ap.add_argument("--quality", type=int, default=80, help="JPEG quality (also adjustable in the page)")
    ap.add_argument("--scale", type=float, default=1.0, choices=SCALES, help="stream scale (also adjustable in the page)")
    ap.add_argument("--inflight", type=int, default=0, help="frames a client may have outstanding (rendering, encoding, "
                    "in the network or being decoded): 1 = lowest latency on a fast link, 2 = overlaps the network, "
                    "0 = auto per client (1 while its round trip is < 0.3 of a frame, else 2)")
    ap.add_argument("--split-margin", type=float, default=0.15, help="split view with a moving camera: each side is sent "
                    "only up to this fraction of the width past the divider (1 = always both full sides)")
    ap.add_argument("--flip", default="auto", choices=["auto", "cpu"], help="FLIP view backend: sixteen.flip_torch on the GPU "
                    "when importable (auto), or always the flip_evaluator worker process (cpu, ~2 maps/s)")
    ap.add_argument("--no-realtime", action="store_true", help="always Renderer.render (not sixteen.render.realtime)")
    ap.add_argument("--left", default="original", choices=decoders.SOURCE_KINDS)
    ap.add_argument("--right", default="neural-v2", choices=decoders.SOURCE_KINDS)
    ap.add_argument("--reference", default="original-stf", choices=decoders.SOURCE_KINDS,
                    help="scoreboard: initial reference source for FLIP (also in the page)")
    ap.add_argument("--every", type=int, default=4, help="scoreboard: FLIP on every Nth frame (also in the page)")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index (after CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--cache", type=int, default=4, help="built sources kept on the GPU (LRU)")
    ap.add_argument("--token", default=None, help="WebSocket access token (default: random; '' disables)")
    ap.add_argument("--gpu-poll", type=float, default=5.0, help="seconds between nvidia-smi queries")
    args = ap.parse_args()
    args.size_name = {"1280x720": "720p", "1920x1080": "1080p"}[args.size]
    args.inflight = max(0, args.inflight)
    args.every = max(1, min(64, args.every))
    token = secrets.token_urlsafe(9) if args.token is None else args.token
    # threads hand the GIL over every 1 ms instead of 5: the IOLoop and the encoder wait less behind the render thread
    sys.setswitchinterval(0.001)

    presets = CAMERAS.get(args.scene)
    if not presets:
        sys.exit(f"no camera presets for scene {args.scene!r} in tools/render_bistro.py CAMERAS")
    sh = Shared(args, presets)
    sh.state.update(left=args.left, right=args.right)
    hello = dict(type="hello", proto=PROTO, kinds=list(decoders.SOURCE_KINDS), cameras=preset_dict(presets), sizes=list(SIZES),
                 views=list(VIEWS), scales=list(SCALES), flip_maxes=list(FLIP_MAXES), scene=args.scene, fit=args.fit,
                 max_inflight=args.inflight, unavailable=unavailable_kinds(args.fit), everies=list(EVERIES), baseline=BASELINE)

    static = HERE / "static"
    app = tornado.web.Application([
        (r"/ws", ViewerSocket, dict(sh=sh, token=token, hello=hello)),
        (r"/(.*)", NoCacheStatic, dict(path=str(static), default_filename="index.html")),
    ], websocket_max_message_size=1 << 20)
    app.listen(args.port, address=args.host)
    loop = tornado.ioloop.IOLoop.current()
    rt = RenderThread(args, sh, presets, loop)
    rt.start()
    loop.add_callback(lambda: asyncio.ensure_future(gpu_poller(sh, args.gpu_poll)))

    host, user = socket.getfqdn(), getpass.getuser()
    q = f"?t={token}" if token else ""
    print(f"[viewer] listening on http://{args.host}:{args.port}/  (scene {args.scene}, fit {args.fit}, GPU {args.gpu}, "
          f"inflight {args.inflight or 'auto'}, JPEG {jpeg_backend()}, pid {os.getpid()})")
    print("[viewer] from your machine, tunnel and open:")
    print(f"    ssh -N -L {args.port}:localhost:{args.port} {user}@{host}")
    print(f"    http://localhost:{args.port}/{q}", flush=True)
    try:
        loop.start()
    except KeyboardInterrupt:
        pass
    finally:
        with sh.cond:
            sh.stop = True
            sh.cond.notify_all()
        rt.join(timeout=5)
        rt.flip_cpu.stop()


if __name__ == "__main__":
    main()
