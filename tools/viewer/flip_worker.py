"""CPU FLIP worker for the viewer's FLIP view, run as a subprocess by server.py while sixteen.flip_torch is missing.

flip_evaluator holds the GIL for the whole evaluation (~0.4-0.6 s at 720p), so it cannot run on a thread of the
server without freezing the render thread and the IOLoop. This process imports nothing but numpy and
flip_evaluator.

Protocol (binary, over stdin / stdout):
  request   u32 H, u32 W, then H*W*3 bytes reference sRGB (uint8, rows top-down), then the same for the test image
  reply     u32 status (0 ok), f32 mean FLIP, f32 seconds, then H*W float32 error map; or status 1 + u32 n + n bytes
            of UTF-8 error text
"""

import struct
import sys
import time


def read_exact(f, n):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = f.readinto(view[got:])
        if not k:
            raise EOFError
        got += k
    return buf


def main():
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    try:
        import flip_evaluator as flip
        import numpy as np
    except Exception as e:  # noqa: BLE001
        msg = f"flip worker: {type(e).__name__}: {e}".encode()
        out.write(struct.pack("<II", 1, len(msg)) + msg)
        out.flush()
        return
    while True:
        try:
            h, w = struct.unpack("<II", read_exact(inp, 8))
            n = h * w * 3
            ref = np.frombuffer(read_exact(inp, n), np.uint8).reshape(h, w, 3).astype(np.float32) / 255.0
            test = np.frombuffer(read_exact(inp, n), np.uint8).reshape(h, w, 3).astype(np.float32) / 255.0
        except EOFError:
            return
        t = time.perf_counter()
        try:
            err, mean, _ = flip.evaluate(ref, test, "LDR", applyMagma=False)  # raw error map [H, W, 1]
            err = np.ascontiguousarray(err.reshape(h, w), dtype=np.float32)
        except Exception as e:  # noqa: BLE001
            msg = f"flip worker: {type(e).__name__}: {e}".encode()
            out.write(struct.pack("<II", 1, len(msg)) + msg)
            out.flush()
            continue
        out.write(struct.pack("<Iff", 0, float(mean), time.perf_counter() - t))
        out.write(memoryview(err).cast("B"))
        out.flush()


if __name__ == "__main__":
    main()
