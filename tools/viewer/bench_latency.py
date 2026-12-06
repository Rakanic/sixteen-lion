"""Input-to-frame latency and stream fps of a running viewer server, measured like a browser that moves the camera.

    pixi run python tools/viewer/bench_latency.py --port 18810 --token test --seconds 10 [--rtt 40] [--mbps 50]

Sends a camera pose every 1/60 s (as the page does once per animation frame) and acks each frame when it
"arrives". --rtt and --mbps emulate the SSH tunnel: outgoing messages are delayed by rtt/2, incoming frames by
rtt/2 plus their transmit time at --mbps (frames queue behind each other, like on a real link). Works with the
current protocol (one binary message per frame, per-connection seq echo) and the old one (JSON stats + JPEG,
shared seq), so two servers can be compared A/B. Phase "divider" (old protocol only) drags the split divider with
the camera still; with protocol 2 the divider is composited in the browser and never reaches the server.

Latency: "newest" = arrival of the first frame including input seq s minus the send time of s (the newest input the
frame includes, best case); "oldest" = the same for the first input after the previous frame's seq (worst case).
"""

import argparse
import asyncio
import json
import math
import statistics
import struct
import sys
import time

from tornado.websocket import websocket_connect


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


class Client:
    def __init__(self, conn, rtt, mbps):
        self.conn, self.half, self.bps = conn, rtt / 2000.0, mbps * 1e6 / 8 if mbps else None
        self.loop = asyncio.get_running_loop()
        self.hello, self.v2, self.seq = None, False, 0
        self.sent = {}  # seq -> send time (before the emulated uplink delay)
        self.pending_stats = None
        self.link_free = 0.0  # emulated downlink: when the previous frame finished arriving
        self.frames = []  # (arrival time, header)
        self.last_seen = 0
        self.lat_new, self.lat_old = [], []
        self.cond = asyncio.Condition()

    def out(self, obj):
        msg = json.dumps(obj)
        if self.half:
            self.loop.call_later(self.half, lambda: self.conn.write_message(msg))
        else:
            self.conn.write_message(msg)

    def send_state(self, **st):
        self.seq += 1
        st.update(seq=self.seq, t=time.perf_counter() * 1e3)
        self.sent[self.seq] = time.perf_counter()
        self.out(dict(type="state", state=st))

    async def reader(self):
        while True:
            msg = await self.conn.read_message()
            if msg is None:
                return
            now = time.perf_counter()
            if isinstance(msg, bytes):
                if self.v2:
                    n = struct.unpack("<I", msg[:4])[0]
                    h = json.loads(msg[4 : 4 + n])
                else:
                    h, self.pending_stats = self.pending_stats, None
                    if h is None:
                        continue
                    h = dict(h, bytes=len(msg))
                arrive = now + self.half
                if self.bps:
                    arrive = max(arrive, self.link_free) + len(msg) / self.bps
                    self.link_free = arrive
                self.loop.call_at(self.loop.time() + (arrive - now), self.arrived, h)
                continue
            m = json.loads(msg)
            if m["type"] == "hello":
                self.hello, self.v2 = m, (m.get("proto") or 1) >= 2
                self.seq = 0 if self.v2 else int(m["state"].get("seq") or 0)
                self.last_seen = self.seq
                async with self.cond:
                    self.cond.notify_all()
            elif m["type"] == "frame":
                self.pending_stats = m

    def arrived(self, h):
        now = time.perf_counter()
        self.out(dict(type="ack"))
        self.frames.append((now, h))
        s = h.get("seq") or 0
        if s > self.last_seen:
            if s in self.sent:
                self.lat_new.append((now - self.sent[s]) * 1e3)
            if self.last_seen + 1 in self.sent:
                self.lat_old.append((now - self.sent[self.last_seen + 1]) * 1e3)
            self.last_seen = s
        asyncio.ensure_future(self._notify())

    async def _notify(self):
        async with self.cond:
            self.cond.notify_all()

    async def wait_frame(self, min_seq, timeout):
        async with self.cond:
            await asyncio.wait_for(self.cond.wait_for(lambda: self.frames and (self.frames[-1][1].get("seq") or 0) >= min_seq), timeout)


def summarize(cl, t0, t1, label):
    fr = [(t, h) for t, h in cl.frames if t0 <= t <= t1]
    ms = [h.get("ms") or {} for _, h in fr]
    enc = [m["encode"] for m in ms if isinstance(m.get("encode"), (int, float))]
    srv = [m["server"] for m in ms if isinstance(m.get("server"), (int, float))]
    gpu = [m["gpu_total"] for m in ms if isinstance(m.get("gpu_total"), (int, float))]
    r = dict(phase=label, proto=2 if cl.v2 else 1, frames=len(fr), fps=len(fr) / (t1 - t0),
             kib=statistics.fmean(h["bytes"] for _, h in fr) / 1024 if fr else float("nan"),
             lat_new_p50=pct(cl.lat_new, 50), lat_new_p95=pct(cl.lat_new, 95), lat_old_p50=pct(cl.lat_old, 50), lat_old_p95=pct(cl.lat_old, 95),
             encode_ms=statistics.fmean(enc) if enc else float("nan"), server_ms=statistics.fmean(srv) if srv else float("nan"),
             gpu_ms=statistics.fmean(gpu) if gpu else float("nan"))
    r["mbit_s"] = r["kib"] * 1024 * 8 * r["fps"] / 1e6
    return r


async def run(a):
    conn = await websocket_connect(f"ws://127.0.0.1:{a.port}/ws?t={a.token}", max_message_size=64 << 20)
    cl = Client(conn, a.rtt, a.mbps)
    rd = asyncio.ensure_future(cl.reader())
    async with cl.cond:
        await asyncio.wait_for(cl.cond.wait_for(lambda: cl.hello is not None), 60)
    cams = cl.hello["cameras"]
    c = cams[a.preset] if a.preset in cams else next(iter(cams.values()))
    d = [t - e for t, e in zip(c["target"], c["eye"])]
    pose = dict(eye=list(c["eye"]), yaw=math.atan2(d[0], -d[2]), pitch=math.asin(d[1] / math.sqrt(sum(x * x for x in d))))
    setup = dict(left=a.left, right=a.right, taa=True, freeze=False, size="720p", divider=0.5, quality=a.quality, pose=pose)
    setup.update(dict(view=a.view) if cl.v2 else dict(split=a.view == "split"))
    if cl.v2:
        setup["scale"] = a.scale
    cl.send_state(**setup)
    await cl.wait_frame(cl.seq, a.build_timeout)
    await asyncio.sleep(1.0)
    results = []
    # ---- camera moving at 60 Hz
    cl.lat_new.clear(), cl.lat_old.clear()
    t0 = time.perf_counter()
    i = 0
    while time.perf_counter() - t0 < a.seconds:
        i += 1
        p = dict(pose, yaw=pose["yaw"] + 0.3 * math.sin(i / 60.0), eye=list(pose["eye"]))
        cl.send_state(pose=p)
        await asyncio.sleep(1 / 60)
    t1 = time.perf_counter()
    results.append(summarize(cl, t0, t1, "camera"))
    # ---- divider drag (old protocol: a server round trip per position)
    if not cl.v2 and a.view == "split":
        await asyncio.sleep(1.0)
        cl.lat_new.clear(), cl.lat_old.clear()
        t0 = time.perf_counter()
        i = 0
        while time.perf_counter() - t0 < a.seconds / 2:
            i += 1
            cl.send_state(divider=0.5 + 0.3 * math.sin(i / 30.0))
            await asyncio.sleep(1 / 60)
        t1 = time.perf_counter()
        results.append(summarize(cl, t0, t1, "divider"))
    conn.close()
    rd.cancel()
    for r in results:
        r.update(rtt=a.rtt, mbps=a.mbps, port=a.port, view=a.view, scale=a.scale if cl.v2 else 1.0, quality=a.quality)
        print(json.dumps(r), flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--token", default="")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--rtt", type=float, default=0.0, help="emulated round trip, ms")
    ap.add_argument("--mbps", type=float, default=0.0, help="emulated downlink bandwidth, Mbit/s (0 = unlimited)")
    ap.add_argument("--view", default="split", choices=["split", "left"])
    ap.add_argument("--left", default="original")
    ap.add_argument("--right", default="neural-v2")
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--preset", default="")
    ap.add_argument("--build-timeout", type=float, default=300.0)
    a = ap.parse_args()
    asyncio.run(run(a))


if __name__ == "__main__":
    sys.exit(main())
