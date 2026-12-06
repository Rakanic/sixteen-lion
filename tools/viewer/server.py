"""Browser-streamed real-time viewer for the deferred renderer (sixteen.render).

    pixi run python tools/viewer/server.py --port 8765 --fit out/bistro-v2 --size 1280x720 --scene BistroInterior

Then tunnel the port from your machine (the command is printed at startup) and open the printed URL.

Threads:
  IOLoop (tornado)  HTTP for the static client, one WebSocket per browser tab. Clients send their camera pose and
                    settings as JSON; the server merges them into one shared state (last writer wins).
  render thread     owns ALL CUDA work (scene upload, source builds, raster, shading, TAA, readback) and JPEG
                    encoding. It renders the latest state whenever a client has room for a frame (acks; at most
                    MAX_INFLIGHT unacked frames per client), so stale frames are never queued.
  gpu poller        nvidia-smi every few seconds while clients are connected, for the busy-GPU note in the HUD.
"""

import argparse
import asyncio
import copy
import getpass
import hmac
import io
import json
import math
import os
import pathlib
import secrets
import socket
import subprocess
import sys
import threading
import time
import traceback

import tornado.ioloop
import tornado.web
import tornado.websocket
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # tools/, for render_bistro.CAMERAS

import torch  # noqa: E402

from render_bistro import CAMERAS  # noqa: E402
from sixteen.render import decoders  # noqa: E402
from sixteen.render.gbuffer import Camera  # noqa: E402
from sixteen.render.renderer import SKY, TAA, Renderer, jitter_at  # noqa: E402
from sixteen.render.scene import load_scene  # noqa: E402
from sixteen.render.shade import to_display  # noqa: E402

MAX_INFLIGHT = 2  # unacked frames per client before the server stops sending to it
SETTLE_FRAMES = 64  # with nothing changing, keep rendering this many frames (TAA converges), then idle
SIZES = {"720p": (1280, 720), "1080p": (1920, 1080)}
DIVIDER_PX = 2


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
    checks = {
        "seq": lambda v: int(v) if _num(v) and v >= 0 else None,
        "teleport": lambda v: int(v) if _num(v) else None,
        "left": lambda v: v if isinstance(v, str) and v in decoders.SOURCE_KINDS else None,
        "right": lambda v: v if isinstance(v, str) and v in decoders.SOURCE_KINDS else None,
        "preset": lambda v: v if isinstance(v, str) and v in presets else None,
        "size": lambda v: v if isinstance(v, str) and v in SIZES else None,
        "split": lambda v: v if isinstance(v, bool) else None,
        "taa": lambda v: v if isinstance(v, bool) else None,
        "freeze": lambda v: v if isinstance(v, bool) else None,
        "divider": lambda v: clamp(float(v), 0.0, 1.0) if _num(v) else None,
        "ambient": lambda v: clamp(float(v), 0.0, 2.0) if _num(v) else None,
        "quality": lambda v: int(clamp(round(v), 1, 95)) if _num(v) else None,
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


class Shared:
    """State shared between the IOLoop and the render thread; every field is guarded by `cond`."""

    def __init__(self, args, presets):
        self.presets = presets
        self.cond = threading.Condition()
        first = next(iter(presets))
        self.state = dict(
            seq=0, pose=pose_from_camera(presets[first]), preset=first, teleport=0,
            left="original", right="neural-v2", split=True, divider=0.5,
            taa=True, ambient=0.3, freeze=False, size=args.size_name, quality=args.quality,
        )
        self.dirty = True
        self.clients = set()  # ViewerSocket instances (inflight counts are read by the render thread)
        self.stop = False

    def update(self, msg):
        """Merge a client's partial state after validation. Returns the names of rejected fields (not stored)."""
        good, bad = validate_state(msg, self.presets)
        with self.cond:
            self.state.update(good)
            self.dirty = True
            self.cond.notify_all()
        return bad

    def want_frame(self):
        return any(c.inflight < MAX_INFLIGHT for c in self.clients)


class RenderThread(threading.Thread):
    def __init__(self, args, shared, presets, loop):
        super().__init__(name="render", daemon=True)
        self.args, self.sh, self.presets, self.loop = args, shared, presets, loop
        self.sources = {}  # kind -> (source, info summary); LRU order (most recent last)
        self.frame = 0
        self.taa = {"left": None, "right": None}
        self.prev = None  # previous snapshot, to detect what changed
        self.static = 0
        self.frame_id = 0
        self.keep = ()  # kinds the current frame uses (never evicted)

    # ---- messages to clients (always through the IOLoop)
    def broadcast(self, msg):
        self.loop.add_callback(Server.broadcast_json, self.sh, msg)

    def status(self, text, level="info"):
        print(f"[viewer] {level}: {text}", flush=True)
        self.broadcast(dict(type="status", level=level, text=text))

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

    # ---- main loop
    def run(self):
        try:
            torch.cuda.set_device(self.args.gpu)
            self.status(f"loading scene {self.args.scene}…", "loading")
            self.scene = load_scene(self.args.scene)
            self.r = Renderer(self.scene)
            props = torch.cuda.get_device_properties(self.args.gpu)
            self.gpu_uuid = str(getattr(props, "uuid", "") or "")
            self.loop.add_callback(Server.set_gpu, self.sh, props.name, self.gpu_uuid)
            self.status(f"scene {self.args.scene} ready", "ready")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.status(f"scene load failed: {type(e).__name__}: {e}", "error")
            return
        while True:
            with self.sh.cond:
                self.sh.cond.wait_for(lambda: self.sh.stop or (self.sh.clients and self.sh.want_frame() and (self.sh.dirty or self.animating())), timeout=1.0)
                if self.sh.stop:
                    return
                if not (self.sh.clients and self.sh.want_frame() and (self.sh.dirty or self.animating())):
                    continue
                snap = copy.deepcopy(self.sh.state)
                self.sh.dirty = False
            try:
                self.render_one(snap)
            except Exception as e:  # noqa: BLE001 (never let the render thread die)
                traceback.print_exc()
                self.status(f"render error: {type(e).__name__}: {e}", "error")
                self.prev = None
                time.sleep(0.5)

    def animating(self):
        return self.prev is not None and not self.prev["freeze"] and self.static < SETTLE_FRAMES

    def render_one(self, snap):
        args, r = self.args, self.r
        prev = self.prev
        self.keep = (snap["left"], snap["right"]) + ((prev["left"], prev["right"]) if prev else ())
        left = self.resolve_side(snap, "left", prev["left"] if prev else "original")
        right = self.resolve_side(snap, "right", prev["right"] if prev else "original") if snap["split"] else None
        if left is None or (snap["split"] and right is None):
            raise RuntimeError("no usable texture source")
        W, H = SIZES.get(snap["size"], SIZES["720p"])
        preset = self.presets.get(snap["preset"], next(iter(self.presets.values())))
        cam = camera_from_pose(snap["pose"], preset)

        # what changed since the previous frame
        visual = lambda s: {k: v for k, v in s.items() if k not in ("seq", "quality")}
        changed = prev is None or visual(snap) != visual(prev)
        reset_all = prev is None or any(snap[k] != prev[k] for k in ("size", "teleport", "split", "taa", "preset"))
        for side in ("left", "right"):
            if reset_all or snap[side] != prev[side] or self.taa[side] is None:
                self.taa[side] = TAA(alpha=0.1)
        self.static = 0 if changed else self.static + 1
        if not snap["freeze"] and prev is not None:
            self.frame += 1
        self.prev = snap
        jitter = jitter_at(self.frame) if snap["taa"] else (0.0, 0.0)

        torch.cuda.synchronize()
        t = time.perf_counter()
        gb = r.rasterize(cam, W, H, jitter)
        torch.cuda.synchronize()
        ms = dict(raster=(time.perf_counter() - t) * 1e3)
        any_valid = bool(gb["valid"].any())  # sources may not handle an empty pixel set (e.g. looking at the sky)

        sides = [("left", left)] + ([("right", right)] if snap["split"] else [])
        disp = {}
        for side, (src, summ) in sides:
            m = dict(texture=0.0, decode=0.0, shade=0.0, taa=0.0)
            if any_valid:
                out = r.render(src, cam, W, H, frame=self.frame, jitter=jitter, gb=gb, timing=True, ambient=float(snap["ambient"]))
                m["texture"], m["shade"] = out["ms"]["texture"], out["ms"]["shade"]
                m["decode"] = float(getattr(src, "decode_ms", 0.0) or 0.0)
                rgb = out["rgb"]
            else:
                rgb = torch.tensor(SKY, device=gb["valid"].device).expand(H, W, 3).contiguous()
            if snap["taa"]:
                t = time.perf_counter()
                rgb = self.taa[side].resolve(rgb, gb, cam, W, H)
                torch.cuda.synchronize()
                m["taa"] = (time.perf_counter() - t) * 1e3
            ms[side] = m
            disp[side] = rgb

        t = time.perf_counter()
        img = disp["left"]
        x = None
        if snap["split"]:
            x = int(round(max(0.0, min(1.0, float(snap["divider"]))) * W))
            img = torch.cat([disp["left"][:, :x], disp["right"][:, x:]], 1)
        img8 = (to_display(img).flip(0).clamp(0, 1) * 255).round().byte()  # rows top-down for the image
        if x is not None and 0 < x < W:
            img8[:, max(x - DIVIDER_PX // 2, 0) : x + DIVIDER_PX // 2] = 255
        arr = img8.cpu().numpy()
        ms["readback"] = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=int(snap["quality"]))
        jpeg = buf.getvalue()
        ms["encode"] = (time.perf_counter() - t) * 1e3

        self.frame_id += 1
        stats = dict(
            type="frame", id=self.frame_id, seq=snap["seq"], frame=self.frame, W=W, H=H, bytes=len(jpeg), ms=ms,
            split=snap["split"], divider=snap["divider"], taa=snap["taa"], static=self.static,
            sources={side: summ for side, (src, summ) in sides}, t_server=time.time(),
        )
        self.loop.add_callback(Server.deliver, self.sh, stats, jpeg)


class Server:
    """IOLoop-side helpers (static methods so the render thread can schedule them with add_callback)."""

    gpu = dict(name=None, uuid=None, util=None, all=None, t=None)

    @staticmethod
    def broadcast_json(sh, msg):
        for c in list(sh.clients):
            c.send_json(msg)

    @staticmethod
    def deliver(sh, stats, jpeg):
        for c in list(sh.clients):
            c.push(stats, jpeg)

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
        self.held = None  # newest frame skipped because the client had no room; sent on its next ack
        self.authed = False

    def get_compression_options(self):
        return None  # JPEG does not compress further

    async def get(self, *args, **kwargs):
        # check the token before the WebSocket upgrade: a refused client never gets a connection
        if self.token and not hmac.compare_digest(self.get_argument("t", ""), self.token):
            raise tornado.web.HTTPError(403)
        self.authed = True
        await super().get(*args, **kwargs)

    def push(self, stats, jpeg):
        """Send a frame if the client has room, else hold it (latest wins) until the next ack. IOLoop only."""
        with self.sh.cond:
            if self.inflight >= MAX_INFLIGHT:
                self.held = (stats, jpeg)
                return
            self.inflight += 1
        self.held = None
        self.send_json(stats)
        try:
            self.write_message(jpeg, binary=True)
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
                self.sh.cond.notify_all()
            if self.held is not None:
                self.push(*self.held)
        elif kind == "ping":
            t = msg.get("t")
            self.send_json(dict(type="pong", t=t if _num(t) else None))
        elif kind == "state":
            raw = msg.get("state", {})
            bad = self.sh.update(raw)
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
    ap.add_argument("--quality", type=int, default=85, help="JPEG quality (also adjustable in the page)")
    ap.add_argument("--left", default="original", choices=decoders.SOURCE_KINDS)
    ap.add_argument("--right", default="neural-v2", choices=decoders.SOURCE_KINDS)
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index (after CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--cache", type=int, default=4, help="built sources kept on the GPU (LRU)")
    ap.add_argument("--token", default=None, help="WebSocket access token (default: random; '' disables)")
    ap.add_argument("--gpu-poll", type=float, default=5.0, help="seconds between nvidia-smi queries")
    args = ap.parse_args()
    args.size_name = {"1280x720": "720p", "1920x1080": "1080p"}[args.size]
    token = secrets.token_urlsafe(9) if args.token is None else args.token

    presets = CAMERAS.get(args.scene)
    if not presets:
        sys.exit(f"no camera presets for scene {args.scene!r} in tools/render_bistro.py CAMERAS")
    sh = Shared(args, presets)
    sh.state.update(left=args.left, right=args.right)
    hello = dict(type="hello", kinds=list(decoders.SOURCE_KINDS), cameras=preset_dict(presets), sizes=list(SIZES),
                 scene=args.scene, fit=args.fit, max_inflight=MAX_INFLIGHT)

    static = HERE / "static"
    app = tornado.web.Application([
        (r"/ws", ViewerSocket, dict(sh=sh, token=token, hello=hello)),
        (r"/(.*)", NoCacheStatic, dict(path=str(static), default_filename="index.html")),
    ])
    app.listen(args.port, address=args.host)
    loop = tornado.ioloop.IOLoop.current()
    rt = RenderThread(args, sh, presets, loop)
    rt.start()
    loop.add_callback(lambda: asyncio.ensure_future(gpu_poller(sh, args.gpu_poll)))

    host, user = socket.getfqdn(), getpass.getuser()
    q = f"?t={token}" if token else ""
    print(f"[viewer] listening on http://{args.host}:{args.port}/  (scene {args.scene}, fit {args.fit}, GPU {args.gpu}, pid {os.getpid()})")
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


if __name__ == "__main__":
    main()
