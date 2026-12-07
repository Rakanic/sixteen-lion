"""Per-format cost of the live renderer on Bistro: memory, decode time, frame time / fps, accuracy, plus videos.

Runs every latent format through the viewer's real-time path (RealtimeRenderer: raster, then one CUDA-graph replay per
view for texture + shading + TAA) on a camera path through BistroInterior, and compares each with NVFP4 (neural-v2,
decoder v2 FP4-direct, the headline format) and with the original textures (original-stf, same one-tap filter).

    pixi run python tools/bench_formats_live.py --fit out/bistro-bilerp4 --out results/renderer/formats-live
    pixi run python tools/bench_formats_live.py --no-video --frames 120      # timing + memory only

Passes, per camera path:
  speed   for each source, --frames frames of the path, nothing else on the GPU stream: per frame the GPU time of
          raster + G-buffer + the view (CUDA events), the view's texture-only time (sample_dense eagerly, between events:
          for neural sources the decode, binning and the unfitted pixels' atlas taps), and the wall time of
          begin + view + readback to host uint8 (= frame time of a one-view live render; fps = 1000 / median).
          Sources are interleaved frame by frame in a rotating order, so any drift hits all alike.
  video   for each source: the path with TAA, a HUD burned in (format, memory, decode ms, frame ms / fps, FLIP vs the
          original textures, each also relative to NVFP4), the original-stf render alongside for per-frame FLIP on the
          fitted pixels (after TAA warm-up). One mp4 per format and a 4x2 grid of all formats.
Memory: build_source's info bytes (neural: latents + MLP as stored by that format's decoder; bc_top: BC bytes of the
same materials' top mip). Records nvidia-smi load before and after: idle-GPU numbers only if those are ~0.
"""

import argparse
import json
import math
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_bistro import CAMERAS  # noqa: E402
from sixteen.flip_torch import flip_error, magma_rgb  # noqa: E402
from sixteen.render import decoders  # noqa: E402
from sixteen.render.gbuffer import Camera  # noqa: E402
from sixteen.render.realtime import RealtimeRenderer, RealtimeTAA, frame_to_host_uint8, supports_dense  # noqa: E402
from sixteen.render.renderer import Renderer  # noqa: E402
from sixteen.render.scene import load_scene  # noqa: E402

FORMATS = [  # (label, build_source kind); nvfp4 first: the baseline
    ("nvfp4", "neural-v2"),
    ("fp16", "neural-fp16"),
    ("int8", "neural-int8"),
    ("int4", "neural-int4"),
    ("mxint8", "neural-mxint8"),
    ("mxfp8", "neural-mxfp8"),
    ("mxfp6", "neural-mxfp6"),
    ("mxfp4", "neural-mxfp4"),
]
REF = ("original", "original-stf")
MIB = 2.0 ** 20


def smi_load():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    return dict(gpus=out, compute_apps=[a for a in apps if a.strip() and not a.startswith(str(os.getpid()) + ",")])


def path_cameras(cam_a, cam_b, n, sway=0.35):
    """n cameras: eye and target eased from cam_a to cam_b and back, with a slow sideways look sway."""
    cams = []
    for i in range(n):
        t = i / max(n - 1, 1)
        s = 0.5 - 0.5 * math.cos(2 * math.pi * t)  # 0 -> 1 -> 0
        eye = [a + (b - a) * s for a, b in zip(cam_a.eye, cam_b.eye)]
        tgt = [a + (b - a) * s for a, b in zip(cam_a.target, cam_b.target)]
        d = [g - e for g, e in zip(tgt, eye)]
        yaw = math.atan2(d[0], -d[2]) + sway * math.sin(4 * math.pi * t)
        r = math.hypot(d[0], d[2])
        tgt = [eye[0] + r * math.sin(yaw), tgt[1], eye[2] - r * math.cos(yaw)]
        cams.append(Camera(eye=tuple(eye), target=tuple(tgt), fovy=cam_a.fovy, near=cam_a.near, far=cam_a.far))
    return cams


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def jitter(i):
    return (halton(i % 16 + 1, 2) - 0.5, halton(i % 16 + 1, 3) - 0.5)


def med(xs):
    return statistics.median(xs) if xs else None


def fitted_lut(info, n_mat, device):
    lut = torch.zeros(max(n_mat, 1), dtype=torch.bool, device=device)
    for p in info.get("per_material") or []:
        for i in p.get("indices", []):
            lut[int(i)] = True
    return lut


def speed_pass(rt, r, srcs, cams, W, H, warmup, ambient):
    """srcs: {label: source}. Returns {label: dict(gpu_ms, view_ms, texture_ms, wall_ms per frame)}."""
    labels = list(srcs)
    out = {k: dict(gpu_ms=[], view_ms=[], texture_ms=[], wall_ms=[]) for k in labels}
    host = torch.empty(H, W, 3, dtype=torch.uint8).pin_memory()
    tex_graphs = {}
    n = len(cams)
    for i in range(-warmup, n):
        cam = cams[i % n]
        order = labels[i % len(labels):] + labels[:i % len(labels)]
        for k in order:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            rt.begin(cam, W, H, frame=i, jitter=jitter(i), ambient=ambient)
            img = rt.side(srcs[k], taa=None)
            frame_to_host_uint8(img, host)
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t0) * 1e3
            ms = rt.stage_ms()
            # texture only: decode + binning + unfitted taps, as its own CUDA graph on this frame's G-buffer (static
            # buffers), so the time is GPU work and not Python launch overhead
            if k not in tex_graphs:
                gb = rt.gb()
                npx = W * H
                fn = (lambda s, g: lambda: s.sample_dense(g["uv"].reshape(npx, 2), g["duv"].reshape(npx, 4), g["mat"].reshape(npx), rt.frame_t))(srcs[k], gb)
                fn()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=rt.pool):
                    fn()
                tex_graphs[k] = g
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            tex_graphs[k].replay()
            e1.record()
            e1.synchronize()
            if i >= 0:
                o = out[k]
                o["view_ms"].append(ms["sides"][0])
                o["gpu_ms"].append(ms["raster"] + ms["gbuffer"] + ms["sides"][0])
                o["texture_ms"].append(e0.elapsed_time(e1))
                o["wall_ms"].append(wall)
    return out


def hud_frame(label, row, base, sp, spb, i, preview):
    """HUD for frame i: memory (fixed), this frame's texture / GPU ms and fps from the speed pass (and vs nvfp4)."""
    def rel(v, b):
        return f"  ({(v / b - 1) * 100:+.0f}% vs nvfp4)" if (b and label != "nvfp4") else ""
    tex, gpu, wall = sp["texture_ms"][i], sp["gpu_ms"][i], sp["wall_ms"][i]
    lines = [f"{label}" + ("   [requantized from NVFP4 fit]" if preview else "") + f"   frame {i}"]
    lines.append(f"memory   {row['neural_mib']:.1f} MiB  ({row['ratio_vs_bc']:.2f}x BC)" + rel(row["neural_mib"], base and base["neural_mib"]))
    lines.append(f"texture  {tex:.2f} ms" + rel(tex, spb and spb["texture_ms"][i]))
    lines.append(f"frame    {gpu:.2f} ms GPU" + rel(gpu, spb and spb["gpu_ms"][i]))
    lines.append(f"fps      {1000 / wall:.0f}" + rel(1000 / wall, spb and 1000 / spb["wall_ms"][i]))
    return lines


def hud_lines(label, row, base, preview):
    def rel(v, b, lower_better=True, unit=""):
        if v is None or b is None or b == 0:
            return ""
        d = (v / b - 1) * 100
        return f"  ({'+' if d >= 0 else ''}{d:.0f}% vs nvfp4)"
    lines = [f"{label}" + ("   [requantized from NVFP4 fit]" if preview else "")]
    lines.append(f"memory   {row['neural_mib']:.1f} MiB  ({row['ratio_vs_bc']:.2f}x BC)" + rel(row["neural_mib"], base["neural_mib"]))
    lines.append(f"texture  {row['texture_ms']:.2f} ms" + rel(row["texture_ms"], base["texture_ms"]))
    lines.append(f"frame    {row['gpu_ms']:.2f} ms GPU   {row['fps']:.0f} fps" + rel(row["gpu_ms"], base["gpu_ms"]))
    return lines


def flip_bar(img, vmax):
    """Magma colour bar 0..vmax in the bottom-right corner of a FLIP-map frame."""
    from PIL import Image, ImageDraw, ImageFont
    h, w = img.shape[:2]
    bw, bh, x0, y0 = 300, 18, w - 340, h - 60
    lut = magma_rgb(torch.linspace(0, vmax, bw).view(1, bw), vmax).cpu().numpy()
    out = img.copy()
    out[y0 - 34:y0 + bh + 10, x0 - 14:x0 + bw + 14] = (out[y0 - 34:y0 + bh + 10, x0 - 14:x0 + bw + 14] * 0.35).astype(np.uint8)
    out[y0:y0 + bh, x0:x0 + bw] = lut[0][None]
    im = Image.fromarray(out)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    d.text((x0, y0 - 28), "0", fill=(255, 255, 255), font=font)
    d.text((x0 + bw - 12 * len(f"{vmax:g}"), y0 - 28), f"{vmax:g}", fill=(255, 255, 255), font=font)
    d.text((x0 + bw // 2 - 24, y0 - 28), "FLIP", fill=(255, 255, 255), font=font)
    return np.asarray(im)


def draw_hud(img, lines, extra):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    allx = lines + extra
    h = 34 * len(allx) + 20
    tw = max(d.textlength(t, font=font) for t in allx)  # box fits the longest line (the FLIP line with "vs nvfp4" is the widest)
    d.rectangle([16, 16, int(30 + tw + 16), 16 + h], fill=(0, 0, 0, 170))
    for j, s in enumerate(allx):
        d.text((30, 26 + 34 * j), s, fill=(255, 255, 255, 255) if j else (255, 210, 90, 255), font=font)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="BistroInterior")
    ap.add_argument("--fit", default="out/bistro-bilerp4")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--frames", type=int, default=240, help="camera path length (speed pass and video)")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--ambient", type=float, default=0.3)
    ap.add_argument("--formats", nargs="+", default=[f for f, _ in FORMATS])
    ap.add_argument("--paths", nargs="+", default=["entrance-bar"], help="entrance-bar (eased path between the two presets), entrance, bar (static)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--video-size", default="1280x720")
    ap.add_argument("--crf", type=int, default=24)
    ap.add_argument("--taa-warmup", type=int, default=32)
    ap.add_argument("--flip-half", type=float, default=0.5, help="append the same path as a FLIP map (magma, 0..this value) after each video; 0 = off")
    ap.add_argument("--reuse-speed", default=None, help="formats_live.json of an earlier idle-GPU run: take its speed pass (timings, idle checks) and only re-render the videos")
    ap.add_argument("--out", default="results/renderer/formats-live")
    a = ap.parse_args()
    W, H = map(int, a.size.split("x"))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    load_before = smi_load()
    old = json.loads(pathlib.Path(a.reuse_speed).read_text()) if a.reuse_speed else None

    scene = load_scene(a.scene)
    r = Renderer(scene)
    rt = RealtimeRenderer(r, graphs=True, max_graphs=16, fused_shade=True)
    n_mat = len(scene.materials) if hasattr(scene, "materials") else 4096

    kinds = [REF] + [(f, k) for f, k in FORMATS if f in a.formats]
    srcs, infos = {}, {}
    for label, kind in kinds:
        t0 = time.time()
        src, info = decoders.build_source(r, scene, kind, a.fit)
        assert supports_dense(src), f"{kind}: no real-time path"
        srcs[label], infos[label] = src, info
        print(f"built {label:8s} ({kind}) in {time.time() - t0:.1f} s; bytes {info['bytes']}; requantized {len(info.get('requantized') or [])}", flush=True)

    presets = CAMERAS[a.scene]
    report = dict(gpu=torch.cuda.get_device_name(0), host=platform.node(), size=[W, H], fit=a.fit, frames=a.frames,
                  torch=torch.__version__, load_before=load_before, paths={}, formats={})
    for label, kind in kinds:
        inf = infos[label]
        b = inf["bytes"]
        report["formats"][label] = dict(kind=kind, label=inf.get("label"), fits=len(inf.get("per_material") or []),
                                        requantized=list(inf.get("requantized") or []), bytes=b)

    for pname in a.paths:
        if pname == "entrance-bar":
            cams = path_cameras(presets["entrance"], presets["bar"], a.frames)
        else:
            cams = [presets[pname]] * a.frames
        if old is not None:  # timings from the earlier idle run; only the videos are re-rendered
            assert old["frames"] == a.frames and old["size"] == [W, H], "reuse-speed: frames/size differ from that run"
            report = old
            rows = old["paths"][pname]["speed"]
            sp = old["paths"][pname]["series"]
            base = rows.get("nvfp4")
            report["videos_rerendered"] = dict(host=platform.node(), when=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flip_half=a.flip_half)
        else:
            print(f"[{pname}] speed pass: {len(srcs)} sources x {len(cams)} frames", flush=True)
            sp = speed_pass(rt, r, srcs, cams, W, H, a.warmup, a.ambient)
        rows = rows if old is not None else {}
        for label in (srcs if old is None else []):
            s = sp[label]
            b = infos[label]["bytes"]
            neural = b.get("neural") or 0
            bc = b.get("bc_top") or 0
            rows[label] = dict(gpu_ms=med(s["gpu_ms"]), view_ms=med(s["view_ms"]), texture_ms=med(s["texture_ms"]),
                               wall_ms=med(s["wall_ms"]), fps=1000.0 / med(s["wall_ms"]),
                               gpu_ms_p90=float(np.percentile(s["gpu_ms"], 90)), texture_ms_p90=float(np.percentile(s["texture_ms"], 90)),
                               neural_mib=neural / MIB, bc_mib=bc / MIB, ratio_vs_bc=(neural / bc) if bc else None)
        if old is None:
            report["paths"][pname] = dict(speed=rows, series={k: sp[k] for k in sp})
        base = rows.get("nvfp4")
        print(f"{'source':9s} {'MiB':>7s} {'xBC':>5s} {'tex ms':>7s} {'view ms':>8s} {'GPU ms':>7s} {'fps':>6s}")
        for label, row in rows.items():
            print(f"{label:9s} {row['neural_mib']:7.1f} {row['ratio_vs_bc'] or 0:5.2f} {row['texture_ms']:7.3f} {row['view_ms']:8.3f} {row['gpu_ms']:7.3f} {row['fps']:6.0f}", flush=True)

        if a.no_video:
            continue
        import imageio.v2 as imageio
        import torch.nn.functional as F
        vw, vh = map(int, a.video_size.split("x"))
        flips = {}
        frames_by = {}
        ref_taa = RealtimeTAA(alpha=0.1)
        for label, kind in kinds:
            if label == "original":
                continue
            taa = RealtimeTAA(alpha=0.1)
            taa.reset()
            ref_taa.reset()
            lut = fitted_lut(infos[label], n_mat, dev)
            wr = imageio.get_writer(out / f"{pname}_{label}.mp4", fps=30, codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                                    ffmpeg_params=["-crf", str(a.crf), "-preset", "medium"])
            fl, fl_all, small, fmaps, fsmall = [], [], [], [], []
            row = rows[label]
            preview = bool(infos[label].get("requantized"))
            for i, cam in enumerate(cams):
                lines = hud_frame(label, row, base, sp[label], sp.get("nvfp4"), i, preview)
                rt.begin(cam, W, H, frame=i, jitter=jitter(i), ambient=a.ambient)
                ref8 = rt.side(srcs["original"], taa=ref_taa).clone()
                img8 = rt.side(srcs[label], taa=taa)
                gb = rt.gb()
                mask = (gb["valid"] & lut[gb["mat"].clamp(min=0)]).flip(0)
                e = flip_error(ref8.float() / 255, img8.float() / 255) if (a.flip_half or i >= a.taa_warmup) else None
                if i >= a.taa_warmup and bool(mask.any()):
                    fl.append(float(e[mask].mean()))
                    fl_all.append(float(e.mean()))
                cur = med(fl[-30:]) if fl else None
                extra = [f"FLIP     {cur:.4f} vs original (fitted px)" if cur is not None else "FLIP     (TAA warm-up)"]
                if cur is not None and "nvfp4" in flips and i < len(flips["nvfp4"]["series"]) and flips["nvfp4"]["series"][i] is not None:
                    bnv = flips["nvfp4"]["series"][i]
                    extra[0] += f"  ({(cur / bnv - 1) * 100:+.0f}% vs nvfp4)"
                frame = img8
                if (vw, vh) != (W, H):
                    frame = F.interpolate(img8.permute(2, 0, 1)[None].float(), size=(vh, vw), mode="bilinear", antialias=True,
                                          align_corners=False)[0].permute(1, 2, 0).round().clamp(0, 255).byte()
                fr = frame.cpu().numpy()
                fr = draw_hud(fr, lines, extra) if vw >= 960 else fr
                wr.append_data(fr)
                small.append(F.interpolate(img8.permute(2, 0, 1)[None].float(), size=(vh // 2, vw // 2), mode="bilinear", antialias=True,
                                           align_corners=False)[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy())
                if a.flip_half:
                    m8 = magma_rgb(e, a.flip_half)  # [H, W, 3] uint8, image rows top-down like img8
                    mf = F.interpolate(m8.permute(2, 0, 1)[None].float(), size=(vh, vw), mode="bilinear", antialias=True,
                                       align_corners=False)[0].permute(1, 2, 0).round().clamp(0, 255).byte()
                    fx = [f"FLIP map vs original, magma 0-{a.flip_half:g}"] + extra
                    fmaps.append(flip_bar(draw_hud(mf.cpu().numpy(), lines, fx) if vw >= 960 else mf.cpu().numpy(), a.flip_half))
                    fsmall.append(F.interpolate(m8.permute(2, 0, 1)[None].float(), size=(vh // 2, vw // 2), mode="bilinear", antialias=True,
                                                align_corners=False)[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy())
                if "series" not in flips.get(label, {}):
                    flips.setdefault(label, dict(series=[]))
                flips[label]["series"].append(cur)
            for fr in fmaps:
                wr.append_data(fr)
            wr.close()
            frames_by[label] = small + fsmall
            flips[label]["mean"] = statistics.mean(fl) if fl else None
            flips[label]["mean_all"] = statistics.mean(fl_all) if fl_all else None
            print(f"[{pname}] video {label}: FLIP {flips[label]['mean']}", flush=True)
        # grid: the 8 formats, 4 x 2, label in each tile
        grid_labels = [f for f, _ in FORMATS if f in frames_by]
        if len(grid_labels) >= 2:
            from PIL import Image, ImageDraw, ImageFont
            try:
                font = ImageFont.truetype("DejaVuSansMono.ttf", 20)
            except OSError:
                font = ImageFont.load_default()
            cols = 4
            rows_n = math.ceil(len(grid_labels) / cols)
            th, tw = frames_by[grid_labels[0]][0].shape[:2]
            wr = imageio.get_writer(out / f"{pname}_grid.mp4", fps=30, codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                                    ffmpeg_params=["-crf", str(a.crf), "-preset", "medium"])
            for i in range(len(frames_by[grid_labels[0]])):
                ci = i % len(cams)
                g = np.zeros((rows_n * th, cols * tw, 3), np.uint8)
                for j, lab in enumerate(grid_labels):
                    y, x = (j // cols) * th, (j % cols) * tw
                    g[y:y + th, x:x + tw] = frames_by[lab][i]
                im = Image.fromarray(g)
                d = ImageDraw.Draw(im, "RGBA")
                for j, lab in enumerate(grid_labels):
                    y, x = (j // cols) * th, (j % cols) * tw
                    rw = rows[lab]
                    f = flips[lab]["series"][ci]
                    s = f"{lab}  {rw['neural_mib']:.0f} MiB  {rw['texture_ms']:.2f} ms" + (f"  FLIP {f:.4f}" if f is not None else "") + ("  [FLIP map]" if i >= len(cams) else "")
                    d.rectangle([x + 6, y + 6, x + 16 + int(d.textlength(s, font=font)), y + 34], fill=(0, 0, 0, 170))
                    d.text((x + 10, y + 9), s, fill=(255, 255, 255, 255), font=font)
                wr.append_data(np.asarray(im))
            wr.close()
        for label in flips:
            report["paths"][pname]["speed"][label]["flip_fitted"] = flips[label]["mean"]
            report["paths"][pname]["speed"][label]["flip_all"] = flips[label]["mean_all"]
        report["paths"][pname]["flip_series"] = {k: v["series"] for k, v in flips.items()}

    if old is None:
        report["load_after"] = smi_load()
    (out / "formats_live.json").write_text(json.dumps(report, indent=1))
    print("wrote", out / "formats_live.json", flush=True)


if __name__ == "__main__":
    main()
