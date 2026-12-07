"""Real-time frame path: no host synchronization per frame, CUDA-graph replay, fused TAA + display conversion.

    rt = RealtimeRenderer(renderer)                    # one per Renderer (graphs=True by default)
    taa = RealtimeTAA(alpha=0.1)                       # one per displayed side: owns that side's history
    rt.begin(cam, W, H, frame=f, jitter=jitter_at(f), ambient=0.3)    # raster + G-buffer, shared by the sides
    img = rt.side(src, taa)                            # [H, W, 3] uint8 display image, rows top-down (device)
    host, ev = frame_to_host_uint8(img)                # pinned, non-blocking copy; ev.synchronize() before reading host
    rt.stage_ms()                                      # GPU ms per stage of the frame (CUDA events; call after the readback)

What it does differently from Renderer.render + TAA.resolve + to_display:
- Every pixel of the frame is processed (fixed sizes): no valid.nonzero(), no per-material counts read back. Texture
  sources run `sample_dense` (DecoderSource: one stable sort + searchsorted on the device, every decoder launched over a
  fixed grid reading its own range; atlas lookups by a fused kernel); shading runs on all pixels, the sky is selected
  with torch.where. The texture values of valid pixels are bit-identical to render() with the same source (real-time
  path) on the same G-buffer; so is the shading with fused_shade=False (default True: one fused kernel, same math,
  float-rounding differences only).
- Camera matrices are computed on the host (float64) and uploaded once per frame as one pinned non-blocking copy;
  parameters that change per frame (camera, frame index, ambient, TAA reprojection) live in static device tensors.
- The rasterizer runs on its own stream: nvdiffrast's CUDA rasterizer reads a counter back once per call (a stream
  synchronization, not capturable), which then waits for the raster work only, not for the previous frame's shading.
  Vertex transform by a small kernel (no [V, 4] @ [4, 4] matmul).
- Everything after the raster (interpolation, texturing, shading, TAA, display conversion) is captured into CUDA graphs
  (one for the G-buffer per resolution, one per (source, TAA) pair) and replayed: about 4 launches per side instead of
  hundreds. The first frame of a new pair runs eagerly and the capture follows, so each frame's result equals the eager
  path's (tested).
- TAA + tonemap + flip + uint8 are one kernel (cuda/realtime.cu `resolve`): renderer.TAA semantics (pixel-centre
  reprojection, bilinear history with zero padding, 3x3 neighbourhood clamp, blend), with the reprojection as an
  elementwise 4x4 transform. Not bit-identical to TAA.resolve (different float rounding); tested to agree closely.

Outputs of side() are static buffers: valid until the next side() call with the same (source, taa) pair. Copy them
out (frame_to_host_uint8) before that. The host copy is ordered on the current stream after the frame.
"""

import collections
import functools
import math
import weakref

import nvdiffrast.torch as dr
import numpy as np
import torch

from ..decoder import ROOT, _src_tag
from ..shading import AMBIENT
from .shade import SUN, shade_pixels

SKY = (0.35, 0.45, 0.60)  # renderer.SKY (not imported: renderer imports this module lazily)
M32 = 0xFFFFFFFF
MAPS = ("albedo", "normal", "arm", "alpha")


@functools.lru_cache(maxsize=None)
def _ext():
    from torch.utils.cpp_extension import load

    src = ROOT / "cuda" / "realtime.cu"
    name = f"realtime_{_src_tag(src)}"
    d = ROOT / "out" / "build" / name
    d.mkdir(parents=True, exist_ok=True)
    return load(name=name, sources=[str(src)], extra_cflags=["-O3", "-std=c++20"],
                extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "--fmad=false"],
                build_directory=str(d), verbose=False)


def _pinned(a):
    return torch.from_numpy(np.ascontiguousarray(a)).pin_memory()


def frame_bits(frame):
    """The frame index as the int32 the kernels read (frame & 0xFFFFFFFF, reinterpreted)."""
    return int(np.array([int(frame) & M32], np.uint32).view(np.int32)[0])


# ---------------------------------------------------------------- matrices (host, float64)


def view_np(cam):
    """gbuffer.view_matrix on the host."""
    eye, tgt, up = (np.asarray(v, np.float64) for v in (cam.eye, cam.target, cam.up))
    f = tgt - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -np.array([s @ eye, u @ eye, -(f @ eye)])
    return m


def proj_np(cam, W, H, jitter=(0.0, 0.0)):
    """gbuffer.proj_matrix on the host."""
    f = 1.0 / math.tan(math.radians(cam.fovy) / 2)
    n, fa = cam.near, cam.far
    p = np.zeros((4, 4))
    p[0, 0], p[1, 1] = f * H / W, f
    p[2, 2], p[2, 3], p[3, 2] = (fa + n) / (n - fa), 2 * fa * n / (n - fa), -1.0
    p[0, 2] -= 2 * jitter[0] / W
    p[1, 2] -= 2 * jitter[1] / H
    return p


def frame_params(cam, W, H, frame=0, ambient=AMBIENT):
    """Per-frame parameter vector (float32 [32]): [0:3] eye, [3] ambient, [4:8] view row 2, [8] P00, [9] P11,
    [16] frame (int32 bits)."""
    view, p = view_np(cam), proj_np(cam, W, H)
    par = np.zeros(32, np.float32)
    par[0:3], par[3], par[4:8] = cam.eye, ambient, view[2]
    par[8], par[9] = p[0, 0], p[1, 1]
    par.view(np.int32)[16] = frame_bits(frame)
    return par


def taa_params(prev_vp, inv_view, alpha):
    """TAA parameter vector (float32 [16]) for the resolve kernel: rows 0, 1, 3 of prev_vp @ inv_view, a has-history
    flag (prev_vp None: no history), alpha."""
    tp = np.zeros(16, np.float32)
    if prev_vp is not None:
        M = prev_vp @ inv_view
        tp[0:4], tp[4:8], tp[8:12], tp[12] = M[0], M[1], M[3], 1.0
    tp[13] = alpha
    return tp


def resolve(rgb, gb, fpar, tpar, hist=None):
    """Fused TAA + display on device tensors: rgb [H, W, 3] linear (rows bottom-up), gb (pos, valid), fpar / tpar from
    frame_params / taa_params (device), hist [H, W, 3] or None (no TAA). -> (resolved rgb, uint8 image rows top-down)."""
    out, img = torch.empty_like(rgb), torch.empty(rgb.shape, dtype=torch.uint8, device=rgb.device)
    _ext().resolve(rgb.contiguous(), gb["pos"], gb["valid"].contiguous(), rgb if hist is None else hist, fpar, tpar,
                   hist is not None, out, img)
    return out, img


# ---------------------------------------------------------------- texture lookups


def atlas_dense(src, uv, duv, mat, frame_t, idx=None, rng=None, mask=None, tex=None, alpha=None):
    """AtlasSource lookup without host sync. src: an AtlasSource; uv [N, 2] (scene convention), duv [N, 4], mat [N]
    (-1 = no hit) over all N screen pixels in raster order; frame_t int32 [1] (device).

    idx, rng (device): only the pixels idx[rng[0] : rng[0] + rng[1]] (DecoderSource's unfitted range) are looked up
    ("stf": by the fused kernel; "trilinear" and "lod": densely, kept where `mask`). Results go to the rows of tex [N, 9] /
    alpha [N] (allocated if None); same values as src.sample(...) with pixel_id = the screen index."""
    n = uv.shape[0]
    if tex is None:
        tex = torch.empty(n, 9, device=uv.device)
        alpha = torch.empty(n, device=uv.device)
    a = src.atlas
    if src.mode == "stf":
        maps = [t for name in MAPS for t in (a.flat[name], a.desc[name])]
        if idx is None:  # every pixel: misses read material 0 (their rows are unspecified)
            e = torch.empty(0, dtype=torch.int32, device=uv.device)
            _ext().atlas_stf(uv.contiguous(), mat.clamp(min=0).contiguous(), e, e, frame_t, *maps, tex, alpha, 0)
        else:
            _ext().atlas_stf(uv.contiguous(), mat.contiguous(), idx, rng, frame_t, *maps, tex, alpha, 0)
        return tex, alpha
    if src.mode == "lod":  # stochastic level + STF tap: seeds from the screen index, as sample() with pixel_id = arange
        t, al = src.sample(uv, duv, mat.clamp(min=0), torch.arange(n, device=uv.device), frame_t)
    else:
        t, al = src.sample(uv, duv, mat.clamp(min=0), None, 0)  # trilinear: no seed
    if mask is None:
        tex.copy_(t)
        alpha.copy_(al)
    else:
        tex.copy_(torch.where(mask[:, None], t, tex))
        alpha.copy_(torch.where(mask, al, alpha))
    return tex, alpha


def supports_dense(source):
    """True if `source` has a sync-free sample_dense (real-time DecoderSource with decode_range, or an atlas source)."""
    s = getattr(source, "supports_dense", None)
    return bool(s) if s is not None else hasattr(source, "sample_dense")


# ---------------------------------------------------------------- readback


def frame_to_host_uint8(img, out=None):
    """Non-blocking device -> pinned host copy of a uint8 image, ordered after the work queued on the current stream.

    -> (host tensor, event). Call event.synchronize() (or query()) before reading the host tensor; reusing `out` for the
    next frame is safe once that frame's own copy is queued after you are done reading it."""
    if out is None or out.shape != img.shape or out.dtype != img.dtype:
        out = torch.empty(img.shape, dtype=img.dtype, pin_memory=True)
    out.copy_(img, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    return out, ev


# ---------------------------------------------------------------- renderer


class RealtimeTAA:
    """History of one displayed side for RealtimeRenderer.side (renderer.TAA semantics). reset() drops the history."""

    def __init__(self, alpha=0.1):
        self.alpha, self.hist, self.prev_vp, self.par = float(alpha), None, None, None

    def reset(self):
        self.prev_vp = None

    def _ensure(self, W, H, device):
        if self.hist is None or tuple(self.hist.shape[:2]) != (H, W):
            self.hist = torch.zeros(H, W, 3, device=device)
            self.par = torch.zeros(16, device=device)
            self.prev_vp = None


class _Res:
    """Static buffers and graphs of one resolution."""

    def __init__(self, W, H, device):
        self.W, self.H = W, H
        self.rast = torch.zeros(1, H, W, 4, device=device)
        self.db = torch.zeros(1, H, W, 4, device=device)
        self.gb, self.gb_graph = None, None
        self.sides = collections.OrderedDict()  # key -> dict(refs, graph, rgb, img)
        self.ev_gb = torch.cuda.Event()  # set when the G-buffer pass has read rast / db


class RealtimeRenderer:
    """Fixed-resolution, sync-free frames for one Renderer (see the module docstring).

    graphs: capture and replay CUDA graphs (False: the same work, eagerly). fused_shade: one kernel for shading + sky
    (cuda/realtime.cu `shade`; same math in fp32, not bit-identical to shade_pixels: about 1e-6 relative); False:
    shade_pixels on every pixel (bit-identical to render() on valid pixels). max_graphs: (source, TAA) graphs kept per
    resolution (least recently used dropped). Sources need sample_dense (supports_dense(source)); for the others use
    Renderer.render."""

    def __init__(self, renderer, graphs=True, max_graphs=8, fused_shade=True):
        self.r, self.graphs, self.max_graphs, self.fused_shade = renderer, graphs, max_graphs, fused_shade
        dev = self.device = torch.device(renderer.device)
        self.pos = renderer.sg.pos.contiguous()
        self.raster_stream = torch.cuda.Stream(device=dev)
        self.raster_stream.wait_stream(torch.cuda.current_stream(dev))  # the scene upload
        # per-frame parameters: [0:3] eye, [3] ambient, [4:8] view row 2, [8] P00, [9] P11, [16] frame (int32 bits)
        self.par = torch.zeros(32, device=dev)
        self.frame_t = self.par[16:17].view(torch.int32)
        self.sun = torch.tensor(SUN, dtype=torch.float32, device=dev)
        self.sky = torch.tensor(SKY, dtype=torch.float32, device=dev)
        self.lpar = torch.cat([torch.nn.functional.normalize(self.sun, dim=0), self.sky])  # fused shading: unit sun, sky
        self.pool = torch.cuda.graph_pool_handle() if graphs else None
        self.res = None
        self._ev = {}
        self._side_ev = []
        self.captures = 0  # graphs captured so far (diagnostics)

    # ------------------------------------------------------------ frame

    def begin(self, cam, W, H, frame=0, jitter=(0.0, 0.0), ambient=AMBIENT):
        """Upload the frame's parameters, rasterize (own stream) and build the G-buffer (static, rt.gb())."""
        dev = self.device
        if self.res is None or (self.res.W, self.res.H) != (W, H):
            self.res = None
            torch.cuda.synchronize(dev)  # graphs of the old size are dropped: let their last replays finish
            self.res = _Res(W, H, dev)
        res = self.res
        view = view_np(cam)
        self._vp = proj_np(cam, W, H) @ view  # unjittered, for TAA
        self._inv_view = np.linalg.inv(view)
        vpj = (proj_np(cam, W, H, jitter) @ view).astype(np.float32)
        par = frame_params(cam, W, H, frame, ambient)

        ev = self._ev = {k: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for k in ("raster", "gbuffer")}
        self._side_ev = []
        main, rs = torch.cuda.current_stream(dev), self.raster_stream
        with torch.cuda.stream(rs):
            ev["raster"][0].record(rs)
            m = _pinned(vpj).to(dev, non_blocking=True)
            clip = torch.empty(self.pos.shape[0], 4, device=dev)
            _ext().xform4(self.pos, m, clip)
            rast, db = dr.rasterize(self.r.ctx, clip[None], self.r.sg.tri, (H, W), grad_db=False)
            rs.wait_event(res.ev_gb)  # the previous frame's G-buffer pass has read the static raster buffers
            res.rast.copy_(rast)
            res.db.copy_(db)
            ev["raster"][1].record(rs)
        main.wait_stream(rs)
        self.par.copy_(_pinned(par), non_blocking=True)
        ev["gbuffer"][0].record(main)
        if not self.graphs:
            res.gb = self._gbuffer(res)
        else:
            if res.gb_graph is None:
                self._gbuffer(res)  # warm-up; the pass is pure, so capture, then replay as every frame
                res.gb_graph = self._capture(lambda: self._gbuffer(res), keep=lambda out: setattr(res, "gb", out))
            res.gb_graph.replay()
        ev["gbuffer"][1].record(main)
        res.ev_gb.record(main)

    def gb(self):
        """The current frame's G-buffer (static tensors; as rasterize_gbuffer's dict, rows bottom-up)."""
        return self.res.gb

    def _gbuffer(self, res):
        sg = self.r.sg
        out, da = dr.interpolate(sg.attrs[None], res.rast, sg.tri, rast_db=res.db, diff_attrs=[12, 13])
        tri_id = res.rast[0, ..., 3].long() - 1
        valid = tri_id >= 0
        mat = sg.tri_mat[tri_id.clamp(min=0)].long()
        mat = torch.where(valid, mat, torch.full_like(mat, -1))
        return dict(valid=valid, pos=out[0, ..., 0:3], nrm=out[0, ..., 3:6], tan=out[0, ..., 6:9], bit=out[0, ..., 9:12],
                    uv=out[0, ..., 12:14], duv=da[0], mat=mat, tri=tri_id, depth=res.rast[0, ..., 2])

    def _capture(self, fn, keep):
        g = torch.cuda.CUDAGraph()
        # thread_local: other threads of the caller (e.g. the viewer's encoder waiting on events) may keep using CUDA
        with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
            keep(fn())
        self.captures += 1
        return g

    # ------------------------------------------------------------ sides

    def side(self, source, taa=None, shade_kw=None):
        """Texture + shade the current frame with `source`, then TAA (if `taa`, a RealtimeTAA) and display conversion.
        -> [H, W, 3] uint8, rows top-down (static buffer; linear radiance in self.last_rgb, rows bottom-up)."""
        res, dev = self.res, self.device
        assert res is not None and res.gb is not None, "begin() first"
        if taa is not None:
            taa._ensure(res.W, res.H, dev)
            taa.par.copy_(_pinned(taa_params(taa.prev_vp, self._inv_view, taa.alpha)), non_blocking=True)
            taa.prev_vp = self._vp
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        kw = tuple(sorted((shade_kw or {}).items()))
        key = (id(source), id(taa), kw)
        ent = res.sides.get(key)
        if ent is not None and any(r() is None for r in ent["refs"]):  # a dead source / TAA whose id was reused
            del res.sides[key]
            ent = None
        if ent is None:
            ent = dict(refs=[weakref.ref(source)] + ([weakref.ref(taa)] if taa is not None else []), graph=None,
                       rgb=torch.empty(res.H, res.W, 3, device=dev), img=torch.empty(res.H, res.W, 3, dtype=torch.uint8, device=dev))
            fn = lambda: self._side(res, source, taa, ent, dict(kw))
            fn()  # eager: this frame's result, and the warm-up
            if self.graphs:
                ent["graph"] = self._capture(fn, keep=lambda out: None)
                res.sides[key] = ent
                while len(res.sides) > self.max_graphs:
                    res.sides.popitem(last=False)
        else:
            res.sides.move_to_end(key)
            ent["graph"].replay()
        e1.record()
        self._side_ev.append((e0, e1))
        self.last_rgb = ent["rgb"]
        return ent["img"]

    def _side(self, res, source, taa, ent, kw):
        gb, H, W = res.gb, res.H, res.W
        n = H * W
        tex, _ = source.sample_dense(gb["uv"].reshape(n, 2), gb["duv"].reshape(n, 4), gb["mat"].reshape(n), self.frame_t)
        flat = {k: gb[k].reshape(n, 3) for k in ("pos", "nrm", "tan", "bit")}
        if self.fused_shade and set(kw) <= {"intensity"}:
            rgb = torch.empty(H, W, 3, device=tex.device)
            _ext().shade(tex, flat["pos"], flat["nrm"], flat["tan"], flat["bit"], gb["valid"].reshape(n), self.par, self.lpar,
                         float(kw.get("intensity", 3.0)), rgb)
        else:
            rad = shade_pixels(tex, flat, self.par[0:3], sun=self.sun, ambient=self.par[3:4], **kw)
            rgb = torch.where(gb["valid"].reshape(n, 1), rad, self.sky).view(H, W, 3)
        if taa is not None:
            _ext().resolve(rgb, gb["pos"], gb["valid"], taa.hist, self.par, taa.par, True, ent["rgb"], ent["img"])
            taa.hist.copy_(ent["rgb"])
        else:
            _ext().resolve(rgb, gb["pos"], gb["valid"], rgb, self.par, self.par, False, ent["rgb"], ent["img"])

    # ------------------------------------------------------------ timing

    def stage_ms(self):
        """GPU time (ms) of the last frame's stages from CUDA events: raster (own stream), gbuffer, sides [per side()].
        Waits for the last recorded event: call it after the frame's readback."""
        evs = list(self._ev.values()) + self._side_ev
        if not evs:
            return {}
        evs[-1][1].synchronize()
        self._ev["raster"][1].synchronize()
        ms = {k: a.elapsed_time(b) for k, (a, b) in self._ev.items()}
        ms["sides"] = [a.elapsed_time(b) for a, b in self._side_ev]
        return ms
