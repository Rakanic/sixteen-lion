"""Per-stage frame time of the renderer for several texture sources (build_source kinds), on a shared GPU.

    pixi run python tools/bench_frame.py          # original, original-stf, neural-v2, neural-mxfp8, neural-int8 at 1080p
    pixi run python tools/bench_frame.py --sources original neural-v2 --frames 100 --size 1280x720 --camera bar

Per frame: one jittered raster (shared by every source: same G-buffer), then for each source, in an order rotated
every frame so GPU contention from other jobs hits all sources alike:
  stage pass   texture + shade through Renderer.render(gb=..., timing=True) (synchronized wall time per stage),
               then TAA resolve (synchronized), and the source's decode_ms (CUDA events around its decoder launches);
  frame pass   raster + texture + shade + TAA without the per-stage synchronizations, one sync at the end (wall
               time). Not sync-free: the renderer's valid-pixel nonzero and the source's binning (bincount().tolist()
               in the real-time path; nonzero and pixel_id.max() per fit in the exact path) still block the host, so
               the GPU drains there; the CPU-side work between those points can overlap the GPU.
Reported: medians over --frames frames after --warmup frames ("sum" is the median of the per-frame stage sums,
not the sum of the medians). raster is measured once per frame and shown on every row.
Rows are labelled by their lookup. Compare neural rows with "original (stf)": both use one stochastic bilinear tap
on the original level 0 for unfitted pixels, while the neural rows skip the lookup for fitted pixels and decode
instead. "original (trilinear)" filters every pixel through the mip pyramid: a different (costlier) filter, not a
like-for-like baseline. The JSON records the GPU, and the utilisation of the GPU by other processes sampled with nvidia-smi
before this process starts GPU work and again after the run; if it is high, the numbers are busy-GPU numbers.
"""

import argparse
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_SOURCES = ["original", "original-stf", "neural-v2", "neural-mxfp8", "neural-int8"]


def row_name(kind):
    return {"original": "original (trilinear)", "original-stf": "original (stf)"}.get(kind, kind)


def pixels_note(kind, exact):
    """What each row does for unfitted and fitted pixels."""
    if kind == "original":
        return "every pixel: trilinear lookup in the original mip pyramids (deterministic)"
    if kind == "original-stf":
        return "every pixel: one stochastic bilinear tap on the original level 0"
    if kind == "neural-ref":
        return "every pixel: one stochastic bilinear tap in an atlas where fitted materials hold their PyTorch-decoded texels"
    if exact:
        return ("every pixel: stochastic bilinear tap on the original level 0; then each fit decodes a full frame "
                "(screen-index seeds) and overwrites its pixels")
    return ("unfitted pixels: stochastic bilinear tap on the original level 0 (only those pixels); fitted pixels: no "
            "atlas lookup, the fit's decoder runs on only its own pixels (one output-space STF tap, decoded)")


def fmt_pct(v):
    return "n/a" if v is None else f"{v:.0f} %"


def smi(query, kind="gpu"):
    try:
        out = subprocess.run(["nvidia-smi", f"--query-{kind}={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def gpu_load(uuid, samples=10, dt=0.2):
    """Utilisation of the GPU with this uuid (all processes) and the other processes' compute apps on it."""
    util = []
    for _ in range(samples):
        for u, ut, mem in smi("uuid,utilization.gpu,memory.used"):
            if uuid is None or u.endswith(uuid):
                util.append(float(ut))
                break
        time.sleep(dt)
    apps = [dict(pid=int(p), used_mib=float(m)) for p, g, m in smi("pid,gpu_uuid,used_memory", "compute-apps")
            if (uuid is None or g.endswith(uuid)) and p.isdigit() and int(p) != os.getpid()]
    return dict(util_mean=statistics.mean(util) if util else None, util_max=max(util) if util else None, samples=len(util),
                other_compute_apps=apps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="BistroInterior")
    ap.add_argument("--camera", default=None)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES)
    ap.add_argument("--fit", default="out/bistro-v2")
    ap.add_argument("--exact-seeds", action="store_true", help="neural sources: full-frame decode per material (seed-matched path)")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--ambient", type=float, default=0.3)
    ap.add_argument("--device", type=int, default=0, help="torch device index")
    ap.add_argument("--out", default="results/renderer/frame-time/frame_time.json")
    a = ap.parse_args()
    W, H = map(int, a.size.split("x"))

    # the GPU's load before this process does any GPU work: other processes only
    uuid = None
    try:
        ids = os.environ.get("CUDA_VISIBLE_DEVICES")
        rows = smi("index,uuid,name")
        if ids:
            rows = [r for r in rows if r[0] in ids.split(",") or any(r[1].endswith(i) for i in ids.split(","))]
        uuid = rows[a.device][1] if a.device < len(rows) else None
    except Exception:
        pass
    before = gpu_load(uuid)

    import torch

    from render_bistro import CAMERAS
    from sixteen.render.decoders import build_source
    from sixteen.render.renderer import TAA, Renderer, jitter_at
    from sixteen.render.scene import load_scene

    torch.cuda.set_device(a.device)
    props = torch.cuda.get_device_properties(a.device)
    if uuid is None or not uuid.endswith(str(props.uuid)):  # trust torch's uuid over the index mapping
        uuid = f"GPU-{props.uuid}"
        before = gpu_load(uuid)  # CUDA context exists now but this process has launched nothing
    scene = load_scene(a.scene)
    cam_name = a.camera or next(iter(CAMERAS[a.scene]))
    cam = CAMERAS[a.scene][cam_name]
    r = Renderer(scene)
    srcs, infos = {}, {}
    for k in a.sources:
        t = time.perf_counter()
        srcs[k], infos[k] = build_source(r, scene, k, a.fit, exact_seeds=a.exact_seeds)
        print(f"built {k} in {time.perf_counter() - t:.1f} s: {infos[k]['label']}", flush=True)
    taa = {k: TAA() for k in srcs}
    st = {k: {s: [] for s in ("raster", "texture", "shade", "taa", "stage_sum", "decode", "frame")} for k in srcs}
    kw = dict(ambient=a.ambient)
    names = list(srcs)
    sync = torch.cuda.synchronize

    for f in range(a.warmup + a.frames):
        jit = jitter_at(f)
        sync()
        t = time.perf_counter()
        gb = r.rasterize(cam, W, H, jit)
        sync()
        raster = (time.perf_counter() - t) * 1e3
        order = names[f % len(names):] + names[: f % len(names)]
        for k in order:
            out = r.render(srcs[k], cam, W, H, frame=f, jitter=jit, gb=gb, timing=True, **kw)
            dec = srcs[k].decode_ms
            t = time.perf_counter()
            taa[k].resolve(out["rgb"], gb, cam, W, H)
            sync()
            ms_taa = (time.perf_counter() - t) * 1e3
            # frame pass: no per-stage syncs (host still blocks on the renderer's nonzero and the source's binning);
            # reuses the source's TAA instance (history is updated twice per frame; same cost)
            sync()
            t = time.perf_counter()
            gb2 = r.rasterize(cam, W, H, jit)
            o2 = r.render(srcs[k], cam, W, H, frame=f, jitter=jit, gb=gb2, timing=False, **kw)
            taa[k].resolve(o2["rgb"], gb2, cam, W, H)
            sync()
            frame = (time.perf_counter() - t) * 1e3
            if f >= a.warmup:
                s = st[k]
                s["raster"].append(raster)
                s["texture"].append(out["ms"]["texture"])
                s["shade"].append(out["ms"]["shade"])
                s["taa"].append(ms_taa)
                s["stage_sum"].append(raster + out["ms"]["texture"] + out["ms"]["shade"] + ms_taa)
                s["decode"].append(dec)
                s["frame"].append(frame)
        del gb
    after = gpu_load(uuid)

    known = [u for u in (before["util_mean"], after["util_mean"]) if u is not None]
    busy = (max(known) > 20) if known else None  # None: nvidia-smi gave no reading
    med = {k: {s: statistics.median(v) for s, v in st[k].items()} for k in srcs}

    res = dict(
        scene=a.scene, camera=cam_name, size=[W, H], frames=a.frames, warmup=a.warmup, fit=a.fit, exact_seeds=a.exact_seeds,
        gpu=dict(name=props.name, uuid=uuid, torch=torch.__version__, host=platform.node()),
        gpu_load_other_processes=dict(before=before, after=after,
                                      note="nvidia-smi utilization.gpu of this GPU sampled while this process ran no kernels (before: "
                                           "before any GPU work; after: after the run)"),
        busy_gpu=busy,
        label=("busy-GPU numbers: the GPU was shared with other jobs during the run; absolute times are inflated and noisy, "
               "relative comparisons (sources interleaved per frame) are fairer" if busy
               else "GPU load of other processes unknown (nvidia-smi gave no reading)" if busy is None else "GPU otherwise idle"),
        method=("per frame one shared jittered raster; per source (order rotated per frame) a synchronized stage pass "
                "(Renderer.render timing=True, then TAA) and a frame pass without per-stage syncs (raster+texture+shade+TAA, "
                "one sync at the end; the renderer's valid-pixel nonzero and the source's binning still sync the host); "
                "decode = CUDA events around the decoder launches inside texture; medians; stage_sum = median of per-frame sums"),
        baseline=("compare neural rows with 'original (stf)' (same stochastic tap on unfitted pixels); 'original (trilinear)' "
                  "is a different, costlier filter over every pixel, not a like-for-like baseline"),
        median_ms={row_name(k): med[k] for k in srcs},
        sources={row_name(k): dict(kind=k, pixels=pixels_note(k, a.exact_seeds), label=infos[k]["label"], fits=infos[k]["fits"],
                                   requantized=infos[k]["requantized"], bytes=infos[k]["bytes"]) for k in srcs},
    )
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))

    tag = "BUSY GPU (shared with other jobs): " if busy else ""
    print(f"\n{tag}{props.name}, {a.scene}/{cam_name} {W}x{H}, median of {a.frames} frames (ms); other processes' GPU util "
          f"{fmt_pct(before['util_mean'])} before, {fmt_pct(after['util_mean'])} after")
    print(f"{'source':22s} {'raster':>7s} {'texture':>8s} {'(decode)':>9s} {'shade':>7s} {'taa':>7s} {'sum':>7s} {'frame':>7s}")
    for k in srcs:
        m = med[k]
        print(f"{row_name(k):22s} {m['raster']:7.2f} {m['texture']:8.2f} {m['decode']:9.3f} {m['shade']:7.2f} {m['taa']:7.2f} "
              f"{m['stage_sum']:7.2f} {m['frame']:7.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
