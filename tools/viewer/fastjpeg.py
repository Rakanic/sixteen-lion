"""Drop-in JPEG encoder for the viewer: libturbojpeg's TurboJPEG API via ctypes (the library already ships in the pixi
env, next to the libjpeg-turbo that PIL uses). Same codec, quality and 4:2:0 subsampling as PIL's save(quality=q),
~25-35 % less time (no Image.fromarray copy, no chunked Python write loop), and the GIL is released for the whole
encode, so it can run on a worker thread without stalling the render thread or the IOLoop.

    enc = Encoder()               # one per thread (a TurboJPEG handle is not thread-safe)
    jpeg_bytes = enc.encode(arr, quality=85)   # arr: HxWx3 uint8, C-contiguous, rows top-down
"""
import ctypes
import ctypes.util
import os
import sys

import numpy as np

_lib = None


def _load():
    global _lib
    if _lib is None:
        env = os.path.join(sys.prefix, "lib", "libturbojpeg.so.0")  # the pixi env's copy first, then the system's
        lib = ctypes.CDLL(env if os.path.exists(env) else ctypes.util.find_library("turbojpeg") or "libturbojpeg.so.0")
        lib.tjInitCompress.restype = ctypes.c_void_p
        lib.tjDestroy.argtypes = [ctypes.c_void_p]
        lib.tjBufSize.restype = ctypes.c_ulong
        lib.tjBufSize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.tjCompress2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_ulong), ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.tjGetErrorStr2.restype = ctypes.c_char_p
        lib.tjGetErrorStr2.argtypes = [ctypes.c_void_p]
        _lib = lib
    return _lib


TJPF_RGB, TJSAMP_420, TJFLAG_NOREALLOC = 0, 2, 1024


class Encoder:
    def __init__(self):
        self.lib = _load()
        self.h = self.lib.tjInitCompress()
        if not self.h:
            raise RuntimeError("tjInitCompress failed")
        self.cap, self.buf = 0, None

    def encode(self, arr, quality=85):
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        H, W, C = arr.shape
        assert C == 3
        need = self.lib.tjBufSize(W, H, TJSAMP_420)
        if need > self.cap:
            self.cap, self.buf = need, (ctypes.c_ubyte * need)()
        ptr = ctypes.c_void_p(ctypes.addressof(self.buf))
        size = ctypes.c_ulong(self.cap)
        rc = self.lib.tjCompress2(self.h, arr.ctypes.data, W, 0, H, TJPF_RGB, ctypes.byref(ptr), ctypes.byref(size), TJSAMP_420,
                                  int(quality), TJFLAG_NOREALLOC)
        if rc != 0:
            raise RuntimeError(self.lib.tjGetErrorStr2(self.h).decode())
        return ctypes.string_at(ptr, size.value)

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.tjDestroy(self.h)
