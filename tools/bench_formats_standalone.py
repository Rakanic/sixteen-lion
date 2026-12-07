"""Standalone materials: one 1080p frame of a single Bistro material, per material and per latent format.

Every pixel of a 1920x1080 frame shows the one material on a lit plane (one texel per pixel: uv = pixel / 2048, so the
frame covers 1920x1080 of the 2048^2 texture; the camera is above and in front of the plane, so the view direction and
specular vary over the frame). The frame goes through the renderer's own texture sources (build_source: original-stf =
the original BC textures with one stochastic bilinear tap; neural-v2 = NVFP4, decoder v2 FP4-direct; neural-<fmt> = the
unpack decoder) and the renderer's shading (shade_pixels, GGX, same sun and ambient as the scene) and tone map.

Per (material, format):
  render_ms   GPU time of texture + shading + tone map for the frame (CUDA graph replays, CUDA-event mean)
  texture_ms  the texture stage alone (decode for neural sources; the BC atlas tap for original-stf)
  memory      that material's bytes as the format stores it (latents + MLP); BC bytes of its three maps (top level)
  accuracy    against original-stf on the same frame, both averaged over --frames frames (the one-tap filter's noise
              averages out, as TAA would): FLIP of the shaded display images, PSNR of the 9 texture channels
Accuracy of a format whose fit is a requantized preview (no checkpoint trained for that format yet) is marked.

    pixi run python tools/bench_formats_standalone.py --fit out/bistro-bilerp4 --out results/renderer/formats-live/standalone.json
"""

import argparse
import json
import math
import os
import pathlib
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_formats_live import FORMATS, smi_load  # noqa: E402
from bistro_inventory import dds_info  # noqa: E402
from sixteen.bistro_data import set_files  # noqa: E402
from sixteen.flip_torch import flip_error  # noqa: E402
from sixteen.render import decoders  # noqa: E402
from sixteen.render.renderer import Renderer  # noqa: E402
from sixteen.render.scene import load_scene  # noqa: E402
from sixteen.render.gbuffer import Camera  # noqa: E402
from sixteen.render.realtime import SKY, _ext, frame_params  # noqa: E402
from sixteen.render.shade import SUN, shade_pixels, to_display  # noqa: E402

MIB = 2.0 ** 20
BPP = {"DXT1": 4, "DXT5": 8, "ATI2": 8, "BC1_UNORM": 4, "BC1_UNORM_SRGB": 4, "BC3_UNORM": 8, "BC3_UNORM_SRGB": 8, "BC5_UNORM": 8}
AMB = 0.3


def plane_gbuffer(W, H, res, device):
    ys, xs = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32), torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    u, v = (xs + 0.5) / res, (ys + 0.5) / res
    n = H * W
    pos = torch.stack([u * 2.0, torch.zeros_like(u), v * 2.0], -1).reshape(n, 3)  # 2 m across the texture
    ones = torch.ones(n, 1, device=device)
    zeros = torch.zeros(n, 1, device=device)
    gb = dict(uv=torch.stack([u, 1.0 - v], -1).reshape(n, 2).contiguous(),  # scene convention: v up
              duv=torch.tensor([1.0 / res, 0.0, 0.0, 1.0 / res], device=device).expand(n, 4).contiguous(),
              pos=pos.contiguous(), nrm=torch.cat([zeros, ones, zeros], 1), tan=torch.cat([ones, zeros, zeros], 1),
              bit=torch.cat([zeros, zeros, -ones], 1))
    eye = torch.tensor([W / res, 1.6, H / res * 2.0 + 1.2], device=device)  # above, in front of the frame's centre
    return gb, eye


def timed_graph(fn, iters, pool):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / iters


def psnr(a, b):
    mse = float(((a - b) ** 2).mean())
    return 10 * math.log10(1.0 / mse) if mse > 0 else float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="BistroInterior")
    ap.add_argument("--fit", default="out/bistro-bilerp4")
    ap.add_argument("--formats", nargs="+", default=[f for f, _ in FORMATS])
    ap.add_argument("--materials", nargs="*", default=None, help="stems (default: every fit)")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--frames", type=int, default=32, help="frames averaged for accuracy")
    ap.add_argument("--iters", type=int, default=50, help="graph replays timed")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--out", default="results/renderer/formats-live/standalone.json")
    a = ap.parse_args()
    W, H = map(int, a.size.split("x"))
    dev = torch.device("cuda")
    load_before = smi_load()
    scene = load_scene(a.scene)
    r = Renderer(scene)
    pool = torch.cuda.graph_pool_handle()
    gb, eye = plane_gbuffer(W, H, 2048, dev)
    n = W * H
    frame_t = torch.zeros(1, dtype=torch.int32, device=dev)
    sun = torch.tensor(SUN, dtype=torch.float32, device=dev)  # a device tensor: no pinned upload inside graph capture
    mat = torch.zeros(n, dtype=torch.long, device=dev)

    kinds = [("original", "original-stf")] + [(f, k) for f, k in FORMATS if f in a.formats]
    srcs, per = {}, {}
    for label, kind in kinds:
        src, info = decoders.build_source(r, scene, kind, a.fit)
        srcs[label] = src
        per[label] = {p["stem"]: p for p in info.get("per_material") or []}
        print(f"built {label} ({kind})", flush=True)
    stems = [m.split("/", 1)[-1] for m in a.materials] if a.materials else sorted(per["nvfp4"] if "nvfp4" in per else next(iter(v for k, v in per.items() if v)))

    def sample(label):
        return srcs[label].sample_dense(gb["uv"], gb["duv"], mat, frame_t)[0]

    # the live renderer's fused shading kernel (cuda/realtime.cu shade: GGX + ambient, same math as shade_pixels)
    e = eye.tolist()
    cam = Camera(eye=tuple(e), target=(W / 2048, 0.0, H / 2048), fovy=60, near=0.01, far=100)
    par = torch.tensor(frame_params(cam, W, H, 0, AMB), dtype=torch.float32, device=dev)
    lpar = torch.cat([torch.nn.functional.normalize(sun, dim=0), torch.tensor(SKY, dtype=torch.float32, device=dev)])
    valid = torch.ones(n, dtype=torch.bool, device=dev)
    rgb = torch.empty(H, W, 3, device=dev)

    def render(label):
        tex = sample(label)
        _ext().shade(tex, gb["pos"], gb["nrm"], gb["tan"], gb["bit"], valid, par, lpar, 3.0, rgb)
        return to_display(rgb)

    out = dict(gpu=torch.cuda.get_device_name(0), fit=a.fit, size=[W, H], frames=a.frames, iters=a.iters, reps=a.reps,
               load_before=load_before, materials={})
    for si, stem in enumerate(stems):
        p0 = per["nvfp4"].get(stem) if "nvfp4" in per else None
        idx = (p0 or next(per[l][stem] for l in per if stem in per[l]))["indices"][0]
        mat.fill_(idx)
        bc = (p0 or {}).get("bc_top")
        if bc is None:
            bc = 0
            for f in set_files(stem):
                if f.exists():
                    i = dds_info(f)
                    bc += i["w"] * i["h"] * BPP.get(i["fmt"], 8) // 8
        row = dict(index=idx, bc_bytes=bc, formats={})
        # accuracy: mean over frames of texels and shaded display, per source
        means = {}
        with torch.no_grad():
            for label, _ in kinds:
                tex_acc = torch.zeros(n, 9, device=dev)
                rad_acc = torch.zeros(n, 3, device=dev)
                for fr in range(a.frames):
                    frame_t.fill_(fr)
                    tex = sample(label)
                    tex_acc += tex[:, :9]
                    rad_acc += shade_pixels(tex, gb, eye, sun=sun, ambient=AMB)
                means[label] = (tex_acc / a.frames, to_display(rad_acc / a.frames).clamp(0, 1).view(H, W, 3).flip(0))
        ref_tex, ref_img = means["original"]
        for label, kind in kinds:
            p = per[label].get(stem, {})
            d = dict(kind=kind, neural_bytes=p.get("neural"), requantized=bool(p.get("requantized")))
            if label != "original":
                tex, img = means[label]
                d["flip"] = float(flip_error(ref_img, img).mean())
                d["psnr_texel"] = psnr(tex, ref_tex)
            if not a.no_speed:
                rt, tt = [], []
                for _ in range(a.reps):
                    rt.append(timed_graph(lambda: render(label), a.iters, pool))
                    tt.append(timed_graph(lambda: sample(label), a.iters, pool))
                d["render_ms"], d["texture_ms"] = statistics.median(rt), statistics.median(tt)
            row["formats"][label] = d
        out["materials"][stem] = row
        nv = row["formats"].get("nvfp4", {})
        print(f"[{si + 1}/{len(stems)}] {stem}: " + "  ".join(
            f"{l} {d.get('render_ms', 0):.3f}ms F{d.get('flip', 0):.4f}" for l, d in row["formats"].items()), flush=True)
    # summary per format: medians over materials, totals
    summ = {}
    for label, _ in kinds:
        rows = [m["formats"][label] for m in out["materials"].values() if label in m["formats"]]
        s = dict(materials=len(rows), mib_total=sum(x.get("neural_bytes") or 0 for x in rows) / MIB)
        for k in ("render_ms", "texture_ms", "flip", "psnr_texel"):
            v = [x[k] for x in rows if x.get(k) is not None and math.isfinite(x[k])]
            if v:
                s[k + "_median"] = statistics.median(v)
                s[k + "_mean"] = statistics.mean(v)
        s["requantized"] = sum(x.get("requantized", False) for x in rows)
        summ[label] = s
    out["summary"] = summ
    out["bc_mib_total"] = sum(m["bc_bytes"] for m in out["materials"].values()) / MIB
    out["load_after"] = smi_load()
    pth = pathlib.Path(a.out)
    pth.parent.mkdir(parents=True, exist_ok=True)
    pth.write_text(json.dumps(out, indent=1))
    for label, s in summ.items():
        print(label, {k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})
    print("wrote", pth)


if __name__ == "__main__":
    main()
