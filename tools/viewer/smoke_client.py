"""Headless smoke test for tools/viewer/server.py: drives it over the WebSocket like the browser does.

    pixi run python tools/viewer/smoke_client.py --port 8765 --token TOKEN [--kinds original,neural-v2] [--out DIR]

Cycles through the texture sources (default: every kind the server lists) in single-source mode while moving the
camera, then split-screen checks, a 1080p resize, an unknown source kind (must come back as an error message and a
reverted dropdown, not a crash) and a view with no geometry. Saves JPEGs into --out and prints per-source stats.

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
import sys
import time

import numpy as np
from PIL import Image
from tornado.websocket import websocket_connect

SIZES = {"720p": (1280, 720), "1080p": (1920, 1080)}


class Smoke:
    def __init__(self, conn, out):
        self.conn, self.out = conn, out
        self.seq = 0
        self.pending = None
        self.errors = []  # unexpected error messages
        self.statuses = []  # every status message (level, text)
        self.state = {}
        self.failures = []
        self.gpu = None  # first gpu message with nvidia-smi data
        self.unacked = 0

    async def read(self, timeout):
        msg = await asyncio.wait_for(self.conn.read_message(), timeout)
        if msg is None:
            raise ConnectionError("server closed the connection")
        return msg

    def send(self, **state):
        self.seq += 1
        state["seq"] = self.seq
        self.state.update(state)
        self.conn.write_message(json.dumps(dict(type="state", state=state)))
        return self.seq

    async def frames(self, n, min_seq, timeout=300.0, want_kind=None, on_frame=None, expect_error=None, ack=True):
        """Collect n frames rendered from state >= min_seq. Returns (frames, error_text); error_text is set (and
        frames empty) if a status error mentioning `expect_error` arrives first."""
        got, t_end = [], time.monotonic() + timeout
        while len(got) < n:
            left = t_end - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"timed out waiting for frames (seq >= {min_seq}, kind {want_kind})")
            msg = await self.read(left)
            if isinstance(msg, bytes):
                st, self.pending = self.pending, None
                if ack:
                    self.conn.write_message(json.dumps(dict(type="ack")))
                else:
                    self.unacked += 1
                if st is None or st["seq"] < min_seq:
                    continue
                if want_kind and st["sources"]["left"]["kind"] != want_kind:
                    continue
                img = Image.open(io.BytesIO(msg))
                img.load()
                got.append((st, msg, img, time.monotonic()))
                if on_frame:
                    on_frame(len(got))
                continue
            m = json.loads(msg)
            if m["type"] == "frame":
                self.pending = m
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

    def check_image(self, name, img, size):
        arr = np.asarray(img.convert("RGB")).astype(np.float32)
        if img.size != SIZES[size]:
            self.failures.append(f"{name}: size {img.size}, expected {SIZES[size]}")
        if arr.std() < 3.0:
            self.failures.append(f"{name}: near-constant image (std {arr.std():.2f})")
        return arr

    def save(self, name, jpeg):
        p = self.out / name
        p.write_bytes(jpeg)
        print(f"  saved {p}", flush=True)


def summarize(frames):
    st = [f[0] for f in frames]
    wall = frames[-1][3] - frames[0][3] if len(frames) > 1 else float("nan")
    fps = (len(frames) - 1) / wall if wall > 0 else float("nan")
    mean = lambda f: statistics.fmean(f(s) for s in st)
    side = lambda k: mean(lambda s: s["ms"]["left"][k])
    return dict(fps=fps, raster=mean(lambda s: s["ms"]["raster"]), texture=side("texture"), decode=side("decode"), shade=side("shade"),
                taa=side("taa"), readback=mean(lambda s: s["ms"]["readback"]), encode=mean(lambda s: s["ms"]["encode"]),
                kib=mean(lambda s: s["bytes"]) / 1024, label=st[-1]["sources"]["left"]["label"])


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
    probe = dict(seq=10**9, left="neural-ref", quality=7, ambient=1.77, split=not before["split"])
    try:
        bad = await websocket_connect(f"ws://127.0.0.1:{port}/ws?t=wrong-{token}")
        bad.write_message(json.dumps(dict(type="state", state=probe)))  # what an attacker would do at once
        await asyncio.sleep(1.0)
        bad.close()
        refused = False
    except Exception as e:  # noqa: BLE001 (tornado raises HTTPClientError 403 for a refused upgrade)
        refused = "403" in str(e)
    after = (await hello_of(url))["state"]
    changed = {k: (before[k], after[k]) for k in probe if before.get(k) != after.get(k)}
    print(f"[wrong token] refused before upgrade: {refused}; state changed by it: {changed or 'nothing'}", flush=True)
    if changed or not refused:
        raise RuntimeError(f"wrong token not refused (refused={refused}, changed={changed})")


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
        m = json.loads(await sm.read(60))
        hello = m if m["type"] == "hello" else None
    sm.state = dict(hello["state"])
    sm.seq = int(hello["state"].get("seq") or 0)  # the server's state (and seq) persists across connections
    kinds = a.kinds.split(",") if a.kinds else hello["kinds"]
    cams = hello["cameras"]
    preset = next(iter(cams))
    c = cams[preset]  # pose from the preset (the server's current pose persists across connections)
    d = [t - e for t, e in zip(c["target"], c["eye"])]
    base_pose = dict(eye=list(c["eye"]), yaw=math.atan2(d[0], -d[2]), pitch=math.asin(d[1] / math.sqrt(sum(x * x for x in d))))
    print(f"server kinds: {', '.join(hello['kinds'])}\ntesting: {', '.join(kinds)}", flush=True)
    teleports = [hello["state"].get("teleport", 0)]

    def teleport(**extra):
        teleports[0] += 1
        return sm.send(preset=preset, pose=dict(base_pose, eye=list(base_pose["eye"])), teleport=teleports[0], **extra)

    def mover(step):
        def move(i):  # walk forward along -z-ish (the view direction), a little per frame
            e = list(base_pose["eye"])
            e[2] -= step * i
            sm.send(pose=dict(base_pose, eye=e))
        return move

    results, unavailable = {}, {}
    # ---- every source in single-source mode, camera moving
    for k in kinds:
        print(f"[{k}]", flush=True)
        s = teleport(split=False, left=k, taa=True, freeze=False, size="720p")
        t0 = time.monotonic()
        frames, err = await sm.frames(1, s, timeout=a.build_timeout, want_kind=k, expect_error=k)
        if err:
            unavailable[k] = err
            continue
        build_s = time.monotonic() - t0
        frames, _ = await sm.frames(a.frames, s, timeout=120, want_kind=k, on_frame=mover(0.03))
        for st, jpeg, img, _ in frames[-1:]:
            sm.check_image(k, img, "720p")
            sm.save(f"single_{k}.jpg", jpeg)
        results[k] = dict(summarize(frames), first_frame_s=build_s)

    ok = [k for k in kinds if k in results]
    if not ok:
        sm.failures.append("no source produced frames")
    else:
        # ---- split, original | original-stf at 0.3 with TAA off: the stf side is visibly noisy
        if "original" in ok and "original-stf" in ok:
            print("[split original | original-stf at 0.3, TAA off]", flush=True)
            s = teleport(split=True, left="original", right="original-stf", divider=0.3, taa=False)
            frames, _ = await sm.frames(3, s, timeout=120)
            st, jpeg, img, _ = frames[-1]
            arr = sm.check_image("split_stf", img, "720p")
            sm.save("split_original_stf_030.jpg", jpeg)
            x = int(round(0.3 * img.size[0]))
            col = arr[:, x - 1 : x + 1].mean()
            if col < 240:
                sm.failures.append(f"split: divider column {x} not white (mean {col:.0f})")
            # side order: same camera, single-source original (deterministic with TAA off, so no jitter). The left
            # part of the split frame must match it; the right (stf taps) must not.
            s = sm.send(split=False, left="original")
            frames, _ = await sm.frames(2, s, timeout=120)
            ref = np.asarray(frames[-1][2].convert("RGB")).astype(np.float32)
            m = 16  # skip the JPEG blocks touched by the divider line
            dl, dr = np.abs(arr - ref)[:, : x - m].mean(), np.abs(arr - ref)[:, x + m :].mean()
            print(f"  |split - single original|: left of divider {dl:.2f}, right {dr:.2f} (expect left ~0, right > 0)", flush=True)
            if not (dl < 0.5 and dr > 4 * dl + 0.5):
                sm.failures.append(f"split: side order / divider wrong (left diff {dl:.2f}, right diff {dr:.2f})")
        # ---- split with a neural source, TAA on, static camera
        neural = next((k for k in ("neural-v2", "neural-ref", *ok) if k in ok and k.startswith("neural")), None)
        if neural:
            print(f"[split original | {neural}, TAA on, static]", flush=True)
            s = teleport(split=True, left="original", right=neural, divider=0.5, taa=True)
            frames, _ = await sm.frames(40, s, timeout=a.build_timeout)
            st, jpeg, img, _ = frames[-1]
            sm.check_image("split_neural", img, "720p")
            sm.save(f"split_original_{neural}.jpg", jpeg)
            ms = st["ms"]
            print(f"  ms: raster {ms['raster']:.1f}, left {ms['left']}, right {ms['right']}, encode {ms['encode']:.1f}", flush=True)
        # ---- 1080p
        print("[1080p]", flush=True)
        s = sm.send(size="1080p")
        frames, _ = await sm.frames(5, s, timeout=120)
        st, jpeg, img, _ = frames[-1]
        sm.check_image("1080p", img, "1080p")
        sm.save("split_1080p.jpg", jpeg)
        print(f"  {img.size}, encode {st['ms']['encode']:.1f} ms, {st['bytes'] / 1024:.0f} KiB", flush=True)
        s = sm.send(size="720p")
        await sm.frames(2, s, timeout=120)
        # ---- invalid values (unknown kind, NaN, wrong types): an error message, controls reverted, frames keep coming
        print("[invalid values]", flush=True)
        before = {k: sm.state.get(k) for k in ("left", "ambient", "quality", "taa")}
        s = sm.send(left="neural-bogus", ambient=float("nan"), quality="pwned", taa="yes")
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
        s = sm.send(ambient=0.31)
        await sm.frames(1, s, timeout=120)
        await x.frames(1, s, timeout=60, ack=False)  # now 2 unacked: x is full
        s = sm.send(ambient=0.33)
        await sm.frames(1, s, timeout=120)  # rendered for sm; held for x
        for _ in range(x.unacked):
            x.conn.write_message(json.dumps(dict(type="ack")))
        try:
            got, _ = await x.frames(1, s, timeout=15)
            print(f"  held frame delivered after acks (seq {got[0][0]['seq']})", flush=True)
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
        sm.save("sky.jpg", frames[-1][1])
        # leave the server where a browser expects it: preset camera, default sources and settings
        s = teleport(split=True, left="original", right=neural or "original", divider=0.5, taa=True, freeze=False, ambient=0.3)
        await sm.frames(1, s, timeout=a.build_timeout)
        if sm.gpu is None:
            print("  (no gpu message with nvidia-smi data received; the poller runs every --gpu-poll seconds)")
        elif sm.gpu.get("util") is None:
            sm.failures.append("gpu message: could not match our GPU in nvidia-smi output (util is null)")

    conn.close()
    print("\nper-source (single mode, 720p, TAA on, camera moving; ms are means over frames):")
    print(f"{'kind':20s} {'fps':>6s} {'raster':>7s} {'texture':>8s} {'decode':>7s} {'shade':>6s} {'taa':>6s} {'readbk':>7s} {'encode':>7s} {'KiB':>5s} {'first':>6s}  label")
    for k, r in results.items():
        print(f"{k:20s} {r['fps']:6.1f} {r['raster']:7.2f} {r['texture']:8.2f} {r['decode']:7.2f} {r['shade']:6.2f} {r['taa']:6.2f} "
              f"{r['readback']:7.2f} {r['encode']:7.2f} {r['kib']:5.0f} {r['first_frame_s']:5.1f}s  {r['label']}")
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
