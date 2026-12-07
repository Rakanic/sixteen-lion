"""Headless smoke test for tools/viewer/server.py: drives it over the WebSocket like the browser does.

    pixi run python tools/viewer/smoke_client.py --port 8765 --token TOKEN [--kinds original,neural-v2] [--out DIR]

Cycles through the texture sources (default: every kind the server lists) in single-source view while moving the
camera, then split checks (the two side images composited at the divider exactly as viewer.js does it, cropped
sides while moving), the FLIP view, stream scale, a 1080p resize, invalid values (must come back as an error message
and reverted controls, not a crash), a held frame for a client without a free slot, the per-connection latency echo
and a view with no geometry. Saves the composited frames into --out and prints per-source stats.

A kind that fails to build (e.g. needs fits that are not in --fit) is reported as "unavailable", not as a failure.
Exits non-zero on: timeouts, a dropped connection, unexpected error messages, undecodable / wrong-sized / flat frames,
or no source producing frames at all.
"""

import argparse
import asyncio
import io
import json
import math
import pathlib
import statistics
import struct
import sys
import time

import numpy as np
from PIL import Image
from tornado.websocket import websocket_connect

SIZES = {"720p": (1280, 720), "1080p": (1920, 1080)}
TAA_WARMUP = 32  # server.py: the scoreboard measures only once both TAA histories are this many frames old


def _no_nan(c):
    raise ValueError(f"non-finite number {c} in a JSON message (the browser's JSON.parse would reject it)")


def loads(text):
    """json.loads that rejects NaN / Infinity, like the browser."""
    return json.loads(text, parse_constant=_no_nan)


def parse_frame(msg):
    """Binary frame message -> (header, {part name: (part meta, uint8 [h, w, 3])})."""
    n = struct.unpack("<I", msg[:4])[0]
    h = json.loads(msg[4 : 4 + n])
    base, parts = 4 + n, {}
    for p in h["parts"]:
        img = Image.open(io.BytesIO(msg[base + p["off"] : base + p["off"] + p["len"]]))
        img.load()
        parts[p["name"]] = (p, np.asarray(img.convert("RGB")))
    return h, parts


class Smoke:
    def __init__(self, conn, out):
        self.conn, self.out = conn, out
        self.seq = 0
        self.sent_t = {}  # seq -> t we sent
        self.errors = []  # unexpected error messages
        self.statuses = []  # every status message (level, text)
        self.state = {}
        self.failures = []
        self.gpu = None  # first gpu message with nvidia-smi data
        self.unacked = 0
        self.layers = {}  # part name -> full stream-size image, updated by (possibly cropped) parts like viewer.js
        self.echo_bad = []
        self.score = None  # newest scoreboard message
        self.score_n = 0

    async def read(self, timeout):
        msg = await asyncio.wait_for(self.conn.read_message(), timeout)
        if msg is None:
            raise ConnectionError("server closed the connection")
        return msg

    def send(self, **state):
        self.seq += 1
        state["seq"], state["t"] = self.seq, time.monotonic() * 1e3
        self.sent_t[self.seq] = state["t"]
        self.state.update({k: v for k, v in state.items() if k not in ("seq", "t")})
        self.conn.write_message(json.dumps(dict(type="state", state=state)))
        return self.seq

    def composite(self, h):
        """The frame as viewer.js draws it: split = left layer, right layer right of the divider, 2 px white line."""
        sw, sh = h["stream"]
        if h["view"] == "split":
            img = self.layers["left"].copy()
            x = int(round(min(1.0, max(0.0, float(self.state.get("divider", 0.5)))) * sw))
            img[:, x:] = self.layers["right"][:, x:]
            if 0 < x < sw:
                img[:, max(0, x - 1) : x + 1] = 255
            return img
        return self.layers[h["view"]]

    def absorb(self, h, parts):
        sw, sh = h["stream"]
        for name, (p, arr) in parts.items():
            if name not in self.layers or self.layers[name].shape[:2] != (sh, sw):
                self.layers[name] = np.zeros((sh, sw, 3), np.uint8)
            self.layers[name][:, p["x0"] : p["x0"] + arr.shape[1]] = arr
        if h.get("seq") and h["seq"] in self.sent_t and h.get("t") != self.sent_t[h["seq"]]:
            self.echo_bad.append((h["seq"], h.get("t"), self.sent_t[h["seq"]]))

    async def frames(self, n, min_seq, timeout=300.0, want_kind=None, on_frame=None, expect_error=None, ack=True):
        """Collect n frames rendered from state >= min_seq: [(header, parts, composited image, arrival time)].
        Returns (frames, error_text); error_text is set (and frames empty) if a status error mentioning
        `expect_error` arrives first."""
        got, t_end = [], time.monotonic() + timeout
        while len(got) < n:
            left = t_end - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"timed out waiting for frames (seq >= {min_seq}, kind {want_kind})")
            msg = await self.read(left)
            if isinstance(msg, bytes):
                h, parts = parse_frame(msg)
                if ack:
                    self.conn.write_message(json.dumps(dict(type="ack")))
                else:
                    self.unacked += 1
                self.absorb(h, parts)
                if h["seq"] < min_seq:
                    continue
                side = "right" if h["view"] == "right" else "left"
                if want_kind and h["sources"][side]["kind"] != want_kind:
                    continue
                got.append((h, parts, self.composite(h), time.monotonic()))
                if on_frame:
                    on_frame(len(got))
                continue
            m = loads(msg)
            if m["type"] == "scoreboard":
                self.score, self.score_n = m, self.score_n + 1
            elif m["type"] == "status":
                self.statuses.append((m["level"], m["text"]))
                print(f"  status [{m['level']}] {m['text']}", flush=True)
                if m["level"] == "error":
                    if expect_error and expect_error in m["text"]:
                        return [], m["text"]
                    self.errors.append(m["text"])
            elif m["type"] == "state":
                self.state.update(m["state"])
            elif m["type"] == "gpu" and m.get("all") and self.gpu is None:
                self.gpu = m
                print(f"  gpu message: {m['name']}, util of our GPU {m['util']}, all {[(g['index'], g['util']) for g in m['all']]}", flush=True)
        return got, None

    async def wait_score(self, pred, timeout=30.0):
        """Read (and ack) messages until a scoreboard message satisfies pred(message); -> that message."""
        t_end = time.monotonic() + timeout
        n0 = self.score_n
        while True:
            if self.score is not None and self.score_n > n0 and pred(self.score):
                return self.score
            left = t_end - time.monotonic()
            if left <= 0:
                raise TimeoutError("timed out waiting for a scoreboard message")
            n0 = self.score_n
            try:
                await self.frames(1, 0, timeout=min(left, 2.0))
            except TimeoutError:
                pass

    def check_image(self, name, arr, size, flat_ok=False):
        if (arr.shape[1], arr.shape[0]) != size:
            self.failures.append(f"{name}: size {arr.shape[1]}x{arr.shape[0]}, expected {size}")
        if not flat_ok and arr.astype(np.float32).std() < 3.0:
            self.failures.append(f"{name}: near-constant image (std {arr.std():.2f})")
        return arr.astype(np.float32)

    def save(self, name, arr):
        p = self.out / name
        Image.fromarray(arr).save(p, quality=92)
        print(f"  saved {p}", flush=True)


def summarize(frames):
    st = [f[0] for f in frames]
    wall = frames[-1][3] - frames[0][3] if len(frames) > 1 else float("nan")
    fps = (len(frames) - 1) / wall if wall > 0 else float("nan")

    def mean(get):
        xs = [v for v in (get(s["ms"]) for s in st) if isinstance(v, (int, float))]
        return statistics.fmean(xs) if xs else float("nan")

    side = lambda k: mean(lambda m: (m.get("left") or {}).get(k))
    return dict(fps=fps, path=st[-1].get("path", "?"), raster=mean(lambda m: m.get("raster")), side=side("side"), shade=side("texshade"), decode=side("decode"), taa=side("taa"),
                gpu=mean(lambda m: m.get("gpu_total")), submit=mean(lambda m: m.get("submit")), wait=mean(lambda m: m.get("wait")),
                encode=mean(lambda m: m.get("encode")), server=mean(lambda m: m.get("server")),
                kib=statistics.fmean(s["bytes"] for s in st) / 1024, label=st[-1]["sources"]["left"]["label"])


async def hello_of(url):
    c = await websocket_connect(url, max_message_size=64 << 20)
    while True:
        m = await asyncio.wait_for(c.read_message(), 60)
        if m is None:
            raise ConnectionError("server closed the connection")
        if isinstance(m, str) and json.loads(m)["type"] == "hello":
            c.close()
            return json.loads(m)


async def token_check(port, token, url):
    """A wrong token must be refused before the upgrade, and a state message sent on it must change nothing."""
    before = (await hello_of(url))["state"]
    probe = dict(seq=10**9, left="neural-ref", quality=7, ambient=1.77, view="flip" if before["view"] != "flip" else "left")
    try:
        bad = await websocket_connect(f"ws://127.0.0.1:{port}/ws?t=wrong-{token}")
        bad.write_message(json.dumps(dict(type="state", state=probe)))  # what an attacker would do at once
        await asyncio.sleep(1.0)
        bad.close()
        refused = False
    except Exception as e:  # noqa: BLE001 (tornado raises HTTPClientError 403 for a refused upgrade)
        refused = "403" in str(e)
    after = (await hello_of(url))["state"]
    changed = {k: (before.get(k), after.get(k)) for k in probe if before.get(k) != after.get(k)}
    print(f"[wrong token] refused before upgrade: {refused}; state changed by it: {changed or 'nothing'}", flush=True)
    if changed or not refused:
        raise RuntimeError(f"wrong token not refused (refused={refused}, changed={changed})")


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


async def scoreboard_checks(sm, ok, teleport, mover, a):
    """Scoreboard: cycle neural-v2 -> neural-mxfp8 -> neural-int4 against original-stf (hidden reference side), then
    original-stf against itself (every frame: must be 0), the reference reused from the screen, reset."""
    print("[scoreboard]", flush=True)
    if not ("original-stf" in ok and "neural-v2" in ok):
        print("  skipped: needs original-stf and neural-v2", flush=True)
        return
    fail = sm.failures.append
    fmts = [k for k in ("neural-v2", "neural-mxfp8", "neural-int4") if k in ok]
    req = {}
    for i, k in enumerate(fmts):
        s = (teleport(view="left", left=k, taa=True, freeze=False, scoreboard=True, reference="original-stf", every=4) if i == 0
             else sm.send(left=k))
        frames, _ = await sm.frames(a.score_frames, s, timeout=a.build_timeout, want_kind=k, on_frame=mover(0.01))
        h = frames[-1][0]
        req[k] = bool(h["sources"]["left"]["requantized"])
        sc = h.get("score") or {}
        n_meas = sum(bool((f[0].get("score") or {}).get("measured")) for f in frames)
        print(f"  {k}: header score {sc}, frames with a FLIP measurement {n_meas}/{len(frames)}, requantized {req[k]}", flush=True)
        if sc.get("hidden") != "original-stf":
            fail(f"scoreboard {k}: expected the hidden reference side original-stf, header says {sc}")
        if n_meas == 0:
            fail(f"scoreboard {k}: no frame measured in {len(frames)} frames")
    last = fmts[-1]
    msg = await sm.wait_score(lambda m: any(r["kind"] == last and r["accuracy"]["frames"] > 0 for r in m["rows"]))
    rows = {r["kind"]: r for r in msg["rows"]}
    print(f"  reference {msg['reference']}, every {msg['every']}, cost {msg['cost']}, baseline bytes from {msg['baseline_source']}", flush=True)
    for r in msg["rows"]:
        m_, ac, sp = r["memory"], r["accuracy"], r["speed"]
        print(f"  {r['kind']:14s} mem {m_['neural_mib']} MiB vs BC {m_['ratio_bc']} d {m_['delta_mib']} | FLIP fit {ac.get('flip_fit')} "
              f"all {ac.get('flip_all')} n {ac['frames']} d {ac.get('delta_flip_fit')} x {ac.get('ratio_flip_fit')} | side {sp['side_ms']} "
              f"frame {sp['frame_ms']} fps {sp['fps']} d {sp['delta_side_ms']} | req {r['requantized']} base {r['baseline']} ref {r['reference']}", flush=True)
    base = rows.get("neural-v2")
    if not base or not base["baseline"] or not _finite(base["memory"]["neural_mib"]):
        fail(f"scoreboard: no nvfp4 baseline row with bytes ({base})")
    for k in fmts:
        r = rows.get(k)
        if r is None:
            fail(f"scoreboard: no row for {k}")
            continue
        vals = dict(neural_mib=r["memory"]["neural_mib"], ratio_bc=r["memory"]["ratio_bc"], flip_fit=r["accuracy"].get("flip_fit"),
                    flip_fit_last=r["accuracy"].get("flip_fit_last"), flip_all=r["accuracy"].get("flip_all"), side_ms=r["speed"]["side_ms"],
                    frame_ms=r["speed"]["frame_ms"], fps=r["speed"]["fps"])
        if k != "neural-v2":
            vals.update(delta_mib=r["memory"]["delta_mib"], delta_flip_fit=r["accuracy"].get("delta_flip_fit"),
                        ratio_flip_fit=r["accuracy"].get("ratio_flip_fit"), delta_side_ms=r["speed"]["delta_side_ms"])
        bad = {n: v for n, v in vals.items() if not _finite(v)}
        if bad:
            fail(f"scoreboard {k}: not finite / missing: {bad}")
        if r["requantized"] != req[k]:
            fail(f"scoreboard {k}: requantized badge {r['requantized']}, frame header says {req[k]}")
        if k != "neural-v2" and not r["requantized"]:
            print(f"  note: {k} is not a requantized preview here (per-format fits in --fit)", flush=True)
        ac = r["accuracy"]
        if _finite(ac.get("flip_fit")) and _finite(ac.get("fit_share")) and ac["fit_share"] < 1:
            # unfitted pixels use the same original-stf lookup on both sides (bit-identical without TAA): their FLIP comes
            # only from FLIP's filters and TAA spreading error across material borders (~0.15-0.3 of the fitted pixels'
            # in these views; 0 beyond 8 px). A mask flipped vertically gives about the same FLIP on both sets (~0.9-1x).
            nonfit = (ac["flip_all"] - ac["flip_fit"] * ac["fit_share"]) / (1 - ac["fit_share"])
            print(f"  {k}: FLIP over fitted pixels {ac['flip_fit']:.4f}, over unfitted pixels {nonfit:.4f} (fit share {ac['fit_share']:.2f})", flush=True)
            if not nonfit < 0.5 * ac["flip_fit"]:
                fail(f"scoreboard {k}: unfitted pixels' FLIP {nonfit:.4f} not << fitted {ac['flip_fit']:.4f} (mask orientation?)")
    # the reference against itself, hidden side rendered every frame with TAA histories reset together: exactly 0
    s = teleport(view="left", left="original-stf", every=1)
    frames, _ = await sm.frames(TAA_WARMUP + 12, s, timeout=120, want_kind="original-stf", on_frame=mover(0.01))
    msg = await sm.wait_score(lambda m: any(r["kind"] == "original-stf" and r["accuracy"]["frames"] >= 5 for r in m["rows"]))
    ac = next(r for r in msg["rows"] if r["kind"] == "original-stf")["accuracy"]
    print(f"  original-stf vs itself (hidden side, every frame): FLIP fit {ac.get('flip_fit')} all {ac.get('flip_all')} over {ac['frames']} frames", flush=True)
    if not (_finite(ac.get("flip_all")) and ac["flip_all"] < 1e-6 and (ac.get("flip_fit") or 0) < 1e-6):
        fail(f"scoreboard: original-stf vs itself should be 0, got {ac}")
    # reference on screen: split original-stf | neural-v2 and the FLIP view need no hidden side
    for view in ("split", "flip"):
        s = sm.send(view=view, left="original-stf", right="neural-v2", every=4)
        frames, _ = await sm.frames(TAA_WARMUP + 8, s, timeout=120, on_frame=mover(0.01))
        sc = frames[-1][0].get("score") or {}
        n_meas = sum(bool((f[0].get("score") or {}).get("measured")) for f in frames)
        print(f"  {view} original-stf | neural-v2: header score {sc}, measured frames {n_meas}/{len(frames)}", flush=True)
        if sc.get("hidden") is not None or sc.get("pairs") != [["right", "left"]] or n_meas == 0:
            fail(f"scoreboard {view}: expected the reference reused from the left side (no hidden side), got {sc}, {n_meas} measured")
    (sm.out / "scoreboard.json").write_text(json.dumps(sm.score, indent=1))
    # reset: accuracy and speed statistics cleared, memory kept
    s = sm.send(reset_stats=1, view="left", left="neural-v2")
    try:
        msg = await sm.wait_score(lambda m: all(r["accuracy"]["frames"] == 0 for r in m["rows"] if r["kind"] == "neural-mxfp8"), timeout=15)
        r = next((r for r in msg["rows"] if r["kind"] == "neural-mxfp8"), None)
        print(f"  after reset: neural-mxfp8 accuracy frames {r and r['accuracy']['frames']}, memory {r and r['memory']['neural_mib']} MiB", flush=True)
        if r is not None and not _finite(r["memory"]["neural_mib"]):
            fail("scoreboard reset: memory was cleared too")
    except TimeoutError:
        fail("scoreboard reset: statistics not cleared")
    s = sm.send(scoreboard=False, every=4)
    await sm.frames(1, s, timeout=60)


async def run(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    url = f"ws://127.0.0.1:{a.port}/ws?t={a.token}"
    if a.token:
        await token_check(a.port, a.token, url)
    conn = await websocket_connect(url, max_message_size=64 << 20)
    sm = Smoke(conn, out)
    hello = None
    while hello is None:
        m = loads(await sm.read(60))
        hello = m if m["type"] == "hello" else None
    if (hello.get("proto") or 1) < 2:
        raise RuntimeError("server speaks the old frame protocol (restart it from this checkout)")
    sm.state = dict(hello["state"])
    kinds = a.kinds.split(",") if a.kinds else hello["kinds"]
    cams = hello["cameras"]
    preset = next(iter(cams))
    c = cams[preset]  # pose from the preset (the server's current pose persists across connections)
    d = [t - e for t, e in zip(c["target"], c["eye"])]
    base_pose = dict(eye=list(c["eye"]), yaw=math.atan2(d[0], -d[2]), pitch=math.asin(d[1] / math.sqrt(sum(x * x for x in d))))
    print(f"server kinds: {', '.join(hello['kinds'])}\ntesting: {', '.join(kinds)}\nmax_inflight {hello['max_inflight']}", flush=True)
    teleports = [hello["state"].get("teleport", 0)]

    def teleport(**extra):
        teleports[0] += 1
        return sm.send(preset=preset, pose=dict(base_pose, eye=list(base_pose["eye"])), teleport=teleports[0], **extra)

    def mover(step, base=None):
        def move(i):  # walk forward along -z-ish (the view direction), a little per frame
            e = list((base or base_pose)["eye"])
            e[2] -= step * i
            sm.send(pose=dict(base or base_pose, eye=e))
        return move

    results, unavailable = {}, {}
    # ---- every source in single-source view, camera moving
    for k in kinds:
        print(f"[{k}]", flush=True)
        s = teleport(view="left", left=k, taa=True, freeze=False, size="720p", scale=1.0, quality=80)
        t0 = time.monotonic()
        frames, err = await sm.frames(1, s, timeout=a.build_timeout, want_kind=k, expect_error=k)
        if err:
            unavailable[k] = err
            continue
        build_s = time.monotonic() - t0
        frames, _ = await sm.frames(a.frames, s, timeout=120, want_kind=k, on_frame=mover(0.03))
        h, parts, img, _ = frames[-1]
        sm.check_image(k, img, SIZES["720p"])
        sm.save(f"single_{k}.jpg", img)
        results[k] = dict(summarize(frames), first_frame_s=build_s)
    if sm.echo_bad:
        sm.failures.append(f"latency echo: t not echoed for seq(s) {sm.echo_bad[:3]}")

    ok = [k for k in kinds if k in results]
    neural = next((k for k in ("neural-v2", "neural-ref", *ok) if k in ok and k.startswith("neural")), None)
    if not ok:
        sm.failures.append("no source produced frames")
    else:
        # ---- split, original | original-stf at 0.3 with TAA off: the stf side is visibly noisy
        if "original" in ok and "original-stf" in ok:
            print("[split original | original-stf at 0.3, TAA off, composited like the browser]", flush=True)
            s = teleport(view="split", left="original", right="original-stf", divider=0.3, taa=False, freeze=True)
            frames, _ = await sm.frames(1, s, timeout=120)
            h, parts, img, _ = frames[-1]
            if sorted(parts) != ["left", "right"] or any(p["x0"] or p["w"] != 1280 for p, _ in parts.values()):
                sm.failures.append(f"split (frozen): expected both full sides, got {[(n, p['x0'], p['w']) for n, (p, _) in parts.items()]}")
            arr = sm.check_image("split_stf", img, SIZES["720p"])
            sm.save("split_original_stf_030.jpg", img)
            x = int(round(0.3 * 1280))
            col = arr[:, x - 1 : x + 1].mean()
            if col < 240:
                sm.failures.append(f"split: divider column {x} not white (mean {col:.0f})")
            # moving the divider is local: the same frame composited at 0.7, no new frame needed (frozen, full sides)
            sm.state["divider"] = 0.7
            sm.save("split_original_stf_070_local.jpg", sm.composite(h))
            n_before = h["id"]
            s2 = sm.send(divider=0.7)
            try:
                extra, _ = await sm.frames(1, s2, timeout=3)
                sm.failures.append(f"split: a divider move after full sides rendered a new frame (id {extra[0][0]['id']} after {n_before})")
            except TimeoutError:
                print("  divider move with full sides: no new frame (composited locally)", flush=True)
            sm.state["divider"] = 0.3
            sm.send(divider=0.3)
            # side order: single-source left and right views from the same camera (deterministic with TAA off)
            s = sm.send(view="left")
            ref_l = np.asarray((await sm.frames(1, s, timeout=120))[0][-1][2], np.float32)
            s = sm.send(view="right")
            ref_r = np.asarray((await sm.frames(1, s, timeout=120))[0][-1][2], np.float32)
            m = 16  # skip the JPEG blocks touched by the divider line
            dl, dr = np.abs(arr - ref_l)[:, : x - m].mean(), np.abs(arr - ref_l)[:, x + m :].mean()
            drr = np.abs(arr - ref_r)[:, x + m :].mean()
            print(f"  |split - single original|: left of divider {dl:.2f}, right {dr:.2f}; |split - single stf| right {drr:.2f}", flush=True)
            if not (dl < 0.5 and drr < 0.5 and dr > 4 * dl + 0.5):
                sm.failures.append(f"split: side order / divider wrong (left diff {dl:.2f}, right diff {dr:.2f}, right vs stf {drr:.2f})")
        # ---- split with a neural source, TAA on, camera moving: cropped sides; then still: full sides
        if neural:
            print(f"[split original | {neural}, TAA on, moving then still]", flush=True)
            s = teleport(view="split", left="original", right=neural, divider=0.5, taa=True, freeze=False)
            await sm.frames(1, s, timeout=a.build_timeout)
            frames, _ = await sm.frames(15, s, timeout=120, on_frame=mover(0.02))
            h, parts, img, _ = frames[-1]
            crop = {n: (p["x0"], p["w"]) for n, (p, _) in parts.items()}
            print(f"  moving: parts (x0, w) {crop}, {h['bytes'] / 1024:.0f} KiB", flush=True)
            if not (crop["left"][1] < 1280 and crop["right"][0] > 0 and crop["left"][1] > 640 and crop["right"][0] < 640):
                sm.failures.append(f"split (moving): expected sides cropped around the divider, got {crop}")
            sm.check_image("split_neural_moving", img, SIZES["720p"])
            sm.save(f"split_original_{neural}_moving.jpg", img)
            t_end = time.monotonic() + 300
            while True:  # still camera: TAA settles after 64 frames, then the server idles; the last frame is full
                (h, parts, img, _), = (await sm.frames(1, 0, timeout=max(1.0, t_end - time.monotonic())))[0]
                if h["static"] >= 63:
                    break
            crop = {n: (p["x0"], p["w"]) for n, (p, _) in parts.items()}
            print(f"  settled (static {h['static']}): parts {crop}", flush=True)
            if crop != {"left": (0, 1280), "right": (0, 1280)}:
                sm.failures.append(f"split (settled): expected both full sides, got {crop}")
            sm.save(f"split_original_{neural}.jpg", img)
            print(f"  ms: {json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in h['ms'].items()})}", flush=True)
        # ---- FLIP view
        print("[FLIP view]", flush=True)
        s = teleport(view="flip", left="original", right="original", taa=False, freeze=True)
        frames, _ = await sm.frames(1, s, timeout=120)
        h, parts, img, _ = frames[-1]
        fl = h.get("flip") or {}
        print(f"  original vs original: mean {fl.get('mean')}, backend {fl.get('backend')}, max pixel {img.max()}", flush=True)
        if list(parts) != ["flip"] or not (isinstance(fl.get("mean"), float) and fl["mean"] < 1e-6 and img.max() < 16):
            sm.failures.append(f"FLIP identical sources: expected one black map with mean 0, got parts {list(parts)}, flip {fl}, max {img.max()}")
        test = next((k for k in ("neural-mxfp4", "neural-nvfp4", neural) if k in ok), None)
        ref = "original-stf" if test == "neural-mxfp4" and "original-stf" in ok else "original"
        if test:
            s = sm.send(left=ref, right=test, taa=True, freeze=False, flip_max=0.5)
            frames, _ = await sm.frames(3, s, timeout=a.build_timeout)
            h, parts, img, _ = frames[-1]
            fl = h.get("flip") or {}
            print(f"  {ref} vs {test}: mean {fl.get('mean')}, backend {fl.get('backend')}, ms {h['ms'].get('flip') or h['ms'].get('flip_cpu')}", flush=True)
            sm.check_image("flip", img, SIZES["720p"])
            sm.save(f"flip_{ref}_vs_{test}.jpg", img)
            if not (isinstance(fl.get("mean"), float) and fl["mean"] > 1e-4):
                sm.failures.append(f"FLIP {ref} vs {test}: expected a non-zero mean, got {fl}")
        # ---- scoreboard
        if "scoreboard" in hello["state"]:
            await scoreboard_checks(sm, ok, teleport, mover, a)
        # ---- stream scale
        print("[stream scale 0.5]", flush=True)
        s = teleport(view="split", left="original", right=neural or "original", scale=0.5, taa=True, freeze=True)
        frames, _ = await sm.frames(1, s, timeout=120)
        h, parts, img, _ = frames[-1]
        print(f"  W x H {h['W']}x{h['H']}, stream {h['stream']}, parts {[(n, p['w'], p['h']) for n, (p, _) in parts.items()]}, {h['bytes'] / 1024:.0f} KiB", flush=True)
        if tuple(h["stream"]) != (640, 360) or (h["W"], h["H"]) != (1280, 720):
            sm.failures.append(f"stream scale 0.5: header W/H {h['W']}x{h['H']}, stream {h['stream']}")
        s = sm.send(scale=1.0, freeze=False)
        await sm.frames(1, s, timeout=120)
        # ---- 1080p
        print("[1080p]", flush=True)
        s = sm.send(size="1080p")
        frames, _ = await sm.frames(5, s, timeout=120)
        h, parts, img, _ = frames[-1]
        sm.check_image("1080p", img, SIZES["1080p"])
        sm.save("split_1080p.jpg", img)
        print(f"  {img.shape[1]}x{img.shape[0]}, encode {h['ms']['encode']:.1f} ms, {h['bytes'] / 1024:.0f} KiB", flush=True)
        s = sm.send(size="720p")
        await sm.frames(2, s, timeout=120)
        # ---- invalid values (unknown kind / view, NaN, wrong types): an error message, controls reverted, frames go on
        print("[invalid values]", flush=True)
        before = {k: sm.state.get(k) for k in ("left", "ambient", "quality", "taa", "view", "reference", "every", "scoreboard")}
        s = sm.send(left="neural-bogus", ambient=float("nan"), quality="pwned", taa="yes", view="bogus", reference="neural-nope", every="4",
                    scoreboard="on")
        frames, err = await sm.frames(1, s, timeout=120, expect_error="neural-bogus")
        if not err:
            sm.failures.append("invalid values: no error message")
        frames, _ = await sm.frames(2, s, timeout=120)
        now = {k: sm.state.get(k) for k in before}
        if now != before or frames[-1][0]["sources"]["left"]["kind"] != before["left"]:
            sm.failures.append(f"invalid values: not reverted ({before} -> {now})")
        # ---- a frame skipped for a client with no free slot must reach it after its acks. A second client stops
        # acking while this one keeps going; with freeze on nothing else renders, so only the held frame can arrive.
        print("[held frame, second client]", flush=True)
        s = sm.send(freeze=True)
        await sm.frames(1, s, timeout=120)  # frozen: one frame per change
        x = Smoke(await websocket_connect(url, max_message_size=64 << 20), out)
        await x.frames(1, 0, timeout=60, ack=False)  # the frame its connect triggers
        amb = 0.31
        while x.unacked < (hello["max_inflight"] or 2):  # auto: a client that never acked may hold 2
            s = sm.send(ambient=amb)
            amb += 0.01
            await sm.frames(1, s, timeout=120)
            await x.frames(1, 0, timeout=60, ack=False)
        s = sm.send(ambient=amb + 0.05)
        await sm.frames(1, s, timeout=120)  # rendered for sm; held for x (full)
        for _ in range(x.unacked):
            x.conn.write_message(json.dumps(dict(type="ack")))
        try:
            got, _ = await x.frames(1, 0, timeout=15)
            print(f"  held frame delivered after acks (id {got[0][0]['id']}; echoes x's own seq {got[0][0]['seq']})", flush=True)
            if got[0][0]["seq"] != 0:
                sm.failures.append(f"latency echo: client x sent nothing but its frame echoes seq {got[0][0]['seq']}")
        except TimeoutError:
            sm.failures.append("held frame: a frame skipped while the client was full never arrived")
        x.conn.close()
        s = sm.send(freeze=False, ambient=0.3)
        await sm.frames(2, s, timeout=120)
        # ---- nothing but sky (outside the model, looking up): empty pixel set must not crash
        print("[sky only]", flush=True)
        s = sm.send(pose=dict(eye=[0.0, 500.0, 0.0], yaw=0.0, pitch=1.4), teleport=teleports[0] + 1)
        teleports[0] += 1
        frames, _ = await sm.frames(2, s, timeout=120)
        sm.save("sky.jpg", frames[-1][2])
        # leave the server where a browser expects it: preset camera, default sources and settings
        s = teleport(view="split", left="original", right=neural or "original", divider=0.5, taa=True, freeze=False, ambient=0.3)
        await sm.frames(1, s, timeout=a.build_timeout)
        if sm.gpu is None:
            print("  (no gpu message with nvidia-smi data received; the poller runs every --gpu-poll seconds)")
        elif sm.gpu.get("util") is None:
            sm.failures.append("gpu message: could not match our GPU in nvidia-smi output (util is null)")

    conn.close()
    print("\nper-source (single view, 720p, TAA on, camera moving; ms are means over frames; GPU ms from CUDA events;")
    print("path realtime: side = one graph replay (texture, shade, TAA, uint8); path render: tex+sh and taa separately):")
    print(f"{'kind':20s} {'path':8s} {'fps':>6s} {'raster':>7s} {'side':>6s} {'tex+sh':>7s} {'decode':>7s} {'taa':>6s} {'gpu':>6s} {'submit':>7s} {'encode':>7s} {'srv':>6s} {'KiB':>5s} {'first':>6s}  label")
    for k, r in results.items():
        print(f"{k:20s} {r['path']:8s} {r['fps']:6.1f} {r['raster']:7.2f} {r['side']:6.2f} {r['shade']:7.2f} {r['decode']:7.2f} {r['taa']:6.2f} {r['gpu']:6.1f} {r['submit']:7.1f} "
              f"{r['encode']:7.2f} {r['server']:6.1f} {r['kib']:5.0f} {r['first_frame_s']:5.1f}s  {r['label']}")
    for k, e in unavailable.items():
        print(f"{k:20s} unavailable: {e}")
    (out / "smoke.json").write_text(json.dumps(dict(results=results, unavailable=unavailable, errors=sm.errors, failures=sm.failures), indent=1))
    bad = sm.failures + [f"unexpected error message: {e}" for e in sm.errors]
    for b in bad:
        print(f"FAIL: {b}")
    print("OK" if not bad else f"{len(bad)} problem(s)")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default="")
    ap.add_argument("--kinds", default=None, help="comma-separated kinds (default: all the server lists)")
    ap.add_argument("--frames", type=int, default=30, help="frames per source")
    ap.add_argument("--build-timeout", type=float, default=300.0)
    ap.add_argument("--score-frames", type=int, default=64, help="frames per format in the scoreboard step (>= 32 TAA warm-up + measurements)")
    ap.add_argument("--out", default="out/viewer-smoke")
    a = ap.parse_args()
    try:
        code = asyncio.run(run(a))
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: {type(e).__name__}: {e}")
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
