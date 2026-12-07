"""What can per-pixel resolution selection buy? original-stf vs original-lod (sources.AtlasSource) on BistroInterior.

    pixi run python tools/eval_lod.py measure            # rho histogram, convergence, flicker, lod-vs-stf gap
    pixi run python tools/eval_lod.py timing             # texture-stage time vs number of (material, level) groups
    pixi run python tools/eval_lod.py neural --fit out/smoke-bilerp4   # neural-v2-lod on real mip checkpoints

Both write into results/renderer/lod/lod_measure.json (one key per subcommand; the others are kept).

measure, per camera (1920x1080 by default):
  rho        texels per pixel step on the albedo map's level 0 (sources.texels_per_pixel, the LOD rule's input) from
             the unjittered G-buffer, over textured pixels (albedo map larger than 1x1) and over the pixels of the
             fitted materials (--fit, 14 fits in out/bistro-v2): log2 histogram, quantiles, share above 1, 2, 4, 8, 16.
  sources    stf = original-stf (one bilinear-weighted level-0 tap), lod = original-lod (stochastic level over the
             whole pyramid), lod3 = original-lod with the LOD clamped to 3 (what neural mips 1..3 can reach; the
             like-for-like reference of the neural LOD path), trilinear = original (deterministic; jitter only).
  convergence  converged = mean of --converged jittered frames from frame 1000; a second one from frame 5000 gives
             the noise floor (FLIP between two converged runs of the same source). N-frame accumulations (N in
             --frames, from frames 100 t, t < --trials) are compared with the SAME source's converged image: FLIP
             (LDR, display-mapped as tools/bistro_compare.py) over all pixels, textured pixels and rho > 4 pixels
             (per-pixel FLIP map with applyMagma=False, masked), mean over trials. Every source of one frame uses
             the same jittered G-buffer.
  flicker    static camera, jitter on, TAA (renderer.TAA defaults) per source: after --taa-warmup frames, the mean
             absolute difference between consecutive resolved frames (display space, over --taa-frames frames), and
             the same for the raw (unresolved) frames.
  gap        FLIP between converged images of different sources (lod vs stf: filter-then-shade vs shade-then-filter;
             spec D5's trilinear-vs-stf gap was 0.0155).

timing (busy shared GPU; medians): CUDA events around source.sample() (the whole texture stage minus shading), plus the
synchronized wall time, configs rotated every frame. neural-v2 (14 fits, non-LOD) and LodDecoderSource with levels
0..K, K = 0..3: level L > 0 is either the real mip<L> checkpoint or, when absent, a pool-initialized level model
(sixteen.mips.level_model(init="pool"): the right latent size, untrained), labelled as such.
"""

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flip_evaluator as flip
import numpy as np
import torch

OUT = "results/renderer/lod/lod_measure.json"
RHO_EDGES_LOG2 = [x / 2 for x in range(-4, 27)]  # 2^-2 .. 2^13


def gpu_util():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return [[c.strip() for c in l.split(",")] for l in out.strip().splitlines()]
    except (OSError, subprocess.SubprocessError):
        return []


def save(key, value, path):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(p.read_text()) if p.exists() else {}
    d[key] = value
    p.write_text(json.dumps(d, indent=1))
    print(f"wrote {p} [{key}]", flush=True)


def fitted_indices(scene, fit_dir):
    from sixteen.render.neural_ref import stem_of

    stems = {p.parts[-5] for p in pathlib.Path(fit_dir).glob("bistro/*/m/shade4/nvfp4/model.pt")}
    return sorted(i for i, m in enumerate(scene.materials) if m.base_color and stem_of(m) in stems), sorted(stems)


def rho_image(r, atlas, cam, W, H):
    """rho [H, W] on the albedo level 0 (0 where invalid), textured mask, material id map, from the unjittered G-buffer."""
    from sixteen.render.sources import texels_per_pixel

    gb = r.rasterize(cam, W, H)
    valid = gb["valid"].reshape(-1)
    mat = gb["mat"].reshape(-1).clamp(min=0)
    d0 = atlas.desc["albedo"][mat, 0]
    rho = texels_per_pixel(gb["duv"].reshape(-1, 4), d0[:, 1].float(), d0[:, 2].float())
    textured = valid & (d0[:, 1] * d0[:, 2] > 1)
    return rho.view(H, W), valid.view(H, W), textured.view(H, W), mat.view(H, W)


def rho_stats(rho):
    rho = rho.float()
    n = rho.numel()
    if n == 0:
        return dict(pixels=0)
    q = torch.quantile(rho[torch.randperm(n, device=rho.device)[:1_000_000]], torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9, 0.99], device=rho.device))
    lg = torch.log2(rho.clamp(min=1e-6))
    edges = torch.tensor(RHO_EDGES_LOG2, device=rho.device)
    hist = torch.bucketize(lg, edges)  # 0: below the first edge
    counts = torch.bincount(hist, minlength=len(RHO_EDGES_LOG2) + 1).tolist()
    return dict(pixels=n, quantiles=dict(zip(("p10", "p25", "median", "p75", "p90", "p99"), q.tolist())),
                share_above={str(t): float((rho > t).float().mean()) for t in (1, 2, 4, 8, 16)},
                share_lod_above_3=float((rho > 8).float().mean()),
                hist_log2_edges=RHO_EDGES_LOG2, hist_counts=counts)


def display(rgb):
    from sixteen.render.shade import to_display

    return to_display(rgb).clamp(0, 1)


def flip_masked(ref, test, masks):
    """ref, test: display [H, W, 3] tensors; masks: {name: [H, W] bool} -> {name: mean FLIP}, plus mse."""
    err, mean, _ = flip.evaluate(ref.cpu().numpy(), test.cpu().numpy(), "LDR", applyMagma=False)
    err = torch.from_numpy(np.asarray(err)[..., 0] if np.asarray(err).ndim == 3 else np.asarray(err)).to(ref.device)
    out = {"all": float(mean)}
    se = ((ref - test) ** 2).mean(-1)
    out["mse_all"] = float(se.mean())
    for k, m in masks.items():
        out[k] = float(err[m].mean()) if m.any() else None
        out[f"mse_{k}"] = float(se[m].mean()) if m.any() else None
    return out


def measure(a):
    from render_bistro import CAMERAS
    from sixteen.render.decoders import base_atlas
    from sixteen.render.renderer import TAA, Renderer, jitter_at
    from sixteen.render.scene import load_scene
    from sixteen.render.sources import AtlasSource

    W, H = map(int, a.size.split("x"))
    util0 = gpu_util()
    scene = load_scene(a.scene)
    r = Renderer(scene)
    atlas = base_atlas(r)
    fit_idx, stems = fitted_indices(scene, a.fit)
    srcs = dict(stf=AtlasSource(atlas, "stf"), lod=AtlasSource(atlas, "lod"), lod3=AtlasSource(atlas, "lod", max_level=3),
                trilinear=AtlasSource(atlas, "trilinear"))
    names = list(srcs)
    kw = dict(ambient=a.ambient, timing=False)
    res = dict(scene=a.scene, size=[W, H], fit=a.fit, fitted_stems=stems, frames=a.frames, converged=a.converged, trials=a.trials,
               taa_warmup=a.taa_warmup, taa_frames=a.taa_frames, ambient=a.ambient, gpu_util_before=util0, cameras={})

    for cam_name in a.cameras:
        cam = CAMERAS[a.scene][cam_name]
        t0 = time.perf_counter()
        rho, valid, textured, mat = rho_image(r, atlas, cam, W, H)
        fitted = valid & torch.isin(mat, torch.tensor(fit_idx, device=mat.device))
        masks = dict(textured=textured, rho_gt4=textured & (rho > 4), fitted=fitted, fitted_rho_gt4=fitted & (rho > 4))
        cr = dict(rho=dict(textured=rho_stats(rho[textured]), fitted=rho_stats(rho[fitted]),
                           note="texels per pixel step on the albedo level 0, unjittered G-buffer"),
                  pixel_share={k: float(m.float().mean()) for k, m in masks.items()} | dict(valid=float(valid.float().mean())))
        print(cam_name, "rho textured", cr["rho"]["textured"]["quantiles"], cr["rho"]["textured"]["share_above"], flush=True)
        print(cam_name, "rho fitted", cr["rho"]["fitted"]["quantiles"], cr["rho"]["fitted"]["share_above"], flush=True)

        def accumulate(start, n, snaps=()):
            acc = {k: None for k in names}
            out = {}
            for i, f in enumerate(range(start, start + n)):
                gb = r.rasterize(cam, W, H, jitter_at(f))
                for k in names:
                    rgb = r.render(srcs[k], cam, W, H, frame=f, gb=gb, **kw)["rgb"]
                    acc[k] = rgb.clone() if acc[k] is None else acc[k].add_(rgb)
                if i + 1 in snaps:
                    out[i + 1] = {k: display(acc[k] / (i + 1)) for k in names}
            return {k: display(acc[k] / n) for k in names}, out

        conv_a, _ = accumulate(1000, a.converged)
        conv_b, _ = accumulate(5000, a.converged)
        cr["noise_floor"] = {k: flip_masked(conv_a[k], conv_b[k], masks) for k in names}
        print(cam_name, "noise floor", {k: round(v["all"], 5) for k, v in cr["noise_floor"].items()}, flush=True)
        pairs = [("lod", "stf"), ("lod3", "stf"), ("lod", "lod3"), ("trilinear", "stf"), ("trilinear", "lod")]
        cr["gap"] = {f"{x}_vs_{y}": flip_masked(conv_a[y], conv_a[x], masks) for x, y in pairs}
        print(cam_name, "gap", {k: round(v["all"], 5) for k, v in cr["gap"].items()}, flush=True)

        per = {k: {n: [] for n in a.frames} for k in names}
        for t in range(a.trials):
            _, snaps = accumulate(100 * t, max(a.frames), snaps=set(a.frames))
            for n, imgs in snaps.items():
                for k in names:
                    per[k][n].append(flip_masked(conv_a[k], imgs[k], masks))
        cr["n_frame_vs_converged"] = {k: {str(n): {m: (None if v[0][m] is None else float(np.mean([x[m] for x in v])))
                                                   for m in v[0]} for n, v in per[k].items()} for k in names}
        for k in names:
            print(cam_name, "N-frame FLIP", k, {n: round(v["all"], 4) for n, v in cr["n_frame_vs_converged"][k].items()},
                  "rho>4", {n: round(v["rho_gt4"], 4) for n, v in cr["n_frame_vs_converged"][k].items()}, flush=True)

        taa = {k: TAA() for k in names}
        prev = {k: None for k in names}
        prev_raw = {k: None for k in names}
        fl = {k: dict(taa={m: [] for m in ["all", *masks]}, raw={m: [] for m in ["all", *masks]}) for k in names}
        start = 20000
        for i, f in enumerate(range(start, start + a.taa_warmup + a.taa_frames + 1)):
            gb = r.rasterize(cam, W, H, jitter_at(f))
            for k in names:
                rgb = r.render(srcs[k], cam, W, H, frame=f, gb=gb, **kw)["rgb"]
                res_k = display(taa[k].resolve(rgb, gb, cam, W, H))
                raw = display(rgb)
                if i > a.taa_warmup:
                    for which, cur, old in (("taa", res_k, prev[k]), ("raw", raw, prev_raw[k])):
                        d = (cur - old).abs().mean(-1)
                        fl[k][which]["all"].append(float(d[valid].mean()))
                        for m, mk in masks.items():
                            fl[k][which][m].append(float(d[mk].mean()) if mk.any() else float("nan"))
                prev[k], prev_raw[k] = res_k, raw
        cr["flicker"] = {k: {w: {m: float(np.mean(v)) for m, v in fl[k][w].items()} for w in fl[k]} for k in names}
        cr["flicker"]["note"] = ("mean |frame_t - frame_{t-1}| in display space [0, 1], static camera, jitter on; 'taa' after "
                                 "renderer.TAA (alpha 0.1, clamp), 'raw' unresolved; 'all' = every valid pixel")
        for k in names:
            print(cam_name, "flicker", k, {w: (round(v["all"], 5), round(v["rho_gt4"], 5)) for w, v in cr["flicker"][k].items()}, flush=True)
        cr["seconds"] = time.perf_counter() - t0
        res["cameras"][cam_name] = cr
        save("measure", res, a.out)
    res["gpu_util_after"] = gpu_util()
    save("measure", res, a.out)


# ---------------------------------------------------------------- timing


def level_decoders(fit, levels, device="cuda"):
    """{level: CudaDecoderV2} for one fit dict (build_source per_material entry): real mip<L> checkpoints when present,
    else pool-initialized level models (right latent size, untrained). -> (dict, {level: "real" | "pool-init"})."""
    from sixteen.decoder import CudaDecoderV2
    from sixteen.mips import level_model, load_checkpoint
    from sixteen.render.decoders import mip_checkpoint

    from sixteen.model import res_of

    model0, ck0 = load_checkpoint(fit["ckpt"], device)
    H0 = W0 = res_of(ck0["cfg"])
    out, kind = {}, {}
    for L in levels:
        p = mip_checkpoint(fit["ckpt"], L)
        if L == 0:
            continue
        if p.exists():
            out[L], kind[L] = CudaDecoderV2.from_checkpoint(p, device), "real"
        else:
            m = level_model(model0, (H0, W0), [tuple(g) for g in ck0["grids"]], L, init="pool")
            out[L], kind[L] = CudaDecoderV2(m, (H0 >> L, W0 >> L), device), "pool-init"
    return out, kind


def timing(a):
    from render_bistro import CAMERAS
    from sixteen.render.decoders import LodDecoderSource, base_atlas, build_source
    from sixteen.render.renderer import Renderer, jitter_at
    from sixteen.render.scene import load_scene
    from sixteen.render.sources import AtlasSource

    W, H = map(int, a.size.split("x"))
    util0 = gpu_util()
    scene = load_scene(a.scene)
    r = Renderer(scene)
    atlas = base_atlas(r)
    nv2, info = build_source(r, scene, "neural-v2", a.fit)
    srcs = {"original-stf": AtlasSource(atlas, "stf"), "original-lod": AtlasSource(atlas, "lod"),
            "original-lod3": AtlasSource(atlas, "lod", max_level=3), "neural-v2": nv2}
    lvkind = {}
    extra = {}
    for p in info["per_material"]:
        extra[p["stem"]], lvkind[p["stem"]] = level_decoders(p, range(0, 4))
    for K in range(0, 4):
        levels = {}
        for p in info["per_material"]:
            lv = {0: nv2.decoders[p["indices"][0]], **{L: extra[p["stem"]][L] for L in range(1, K + 1)}}
            for i in p["indices"]:
                levels[i] = lv
        srcs[f"neural-v2-lod K={K}"] = LodDecoderSource(AtlasSource(atlas, "lod"), levels, nv2.call, len(scene.materials), top=3)
    names = list(srcs)
    res = dict(scene=a.scene, size=[W, H], fit=a.fit, frames=a.frames, warmup=a.warmup, gpu_util_before=util0,
               level_checkpoints={s: v for s, v in lvkind.items()}, cameras={},
               note=("busy shared GPU (other users' jobs and a training sweep): absolute ms are contention-inflated; compare "
                     "rows. gpu_ms: CUDA events around source.sample() (includes the host sync in the binning); wall_ms: "
                     "synchronized wall time of sample(); decode_ms: decoder launches only; launches: non-empty decoder "
                     "launches per frame"))
    for cam_name in a.cameras:
        cam = CAMERAS[a.scene][cam_name]
        st = {k: dict(gpu=[], wall=[], decode=[], launches=[]) for k in names}
        for f in range(a.warmup + a.frames):
            gb = r.rasterize(cam, W, H, jitter_at(f))
            sel = gb["valid"].reshape(-1).nonzero()[:, 0]
            pick = lambda k: gb[k].reshape(H * W, -1)[sel]
            uv, duv, mat = pick("uv"), pick("duv"), gb["mat"].reshape(-1)[sel]
            order = names[f % len(names):] + names[: f % len(names)]
            for k in order:
                s = srcs[k]
                torch.cuda.synchronize()
                t = time.perf_counter()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                s.sample(uv, duv, mat, sel, f)
                e1.record()
                torch.cuda.synchronize()
                wall = (time.perf_counter() - t) * 1e3
                if f >= a.warmup:
                    st[k]["gpu"].append(e0.elapsed_time(e1))
                    st[k]["wall"].append(wall)
                    st[k]["decode"].append(getattr(s, "decode_ms", 0.0))
                    st[k]["launches"].append(getattr(s, "last_launches", len(getattr(s, "groups", []))))
        med = lambda v: float(statistics.median(v)) if v else 0.0
        res["cameras"][cam_name] = {k: dict(gpu_ms=med(v["gpu"]), wall_ms=med(v["wall"]), decode_ms=med(v["decode"]),
                                            launches=med(v["launches"]), pixels=int(sel.numel())) for k, v in st.items()}
        for k, v in res["cameras"][cam_name].items():
            print(f"{cam_name:9s} {k:22s} gpu {v['gpu_ms']:6.2f}  wall {v['wall_ms']:6.2f}  decode {v['decode_ms']:5.2f}  launches {v['launches']:4.0f}", flush=True)

    # fixed cost of one (material, level) group: a decoder launch + gather/scatter on a tiny batch
    dec = nv2.decoders[nv2.mats[0]]
    small = {}
    for n in (1, 256, 4096, 65536):
        uv = torch.rand(n, 2, device="cuda")
        tex = torch.empty(n, 9, device="cuda")
        idx = torch.arange(n, device="cuda")
        g, w = [], []
        for i in range(a.warmup + a.frames):
            torch.cuda.synchronize()
            t = time.perf_counter()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            tex[idx] = nv2.call(dec, uv[idx], i).clamp(0, 1)
            e1.record()
            torch.cuda.synchronize()
            if i >= a.warmup:
                g.append(e0.elapsed_time(e1))
                w.append((time.perf_counter() - t) * 1e3)
        small[str(n)] = dict(gpu_ms=float(statistics.median(g)), wall_ms=float(statistics.median(w)))
    res["one_group_cost"] = small
    print("one group (gather + decode + clamp + scatter):", small, flush=True)
    res["gpu_util_after"] = gpu_util()
    save("timing", res, a.out)


# ---------------------------------------------------------------- neural LOD on real mips


def neural(a):
    """neural-v2-lod vs original-lod3 (both converged) and vs neural-v2, on whatever real mip checkpoints exist."""
    from render_bistro import CAMERAS
    from sixteen.render.decoders import build_source
    from sixteen.render.renderer import Renderer, jitter_at
    from sixteen.render.scene import load_scene

    W, H = map(int, a.size.split("x"))
    scene = load_scene(a.scene)
    r = Renderer(scene)
    lod, info = build_source(r, scene, "neural-v2-lod", a.fit, lod_max=3)
    nv2, _ = build_source(r, scene, "neural-v2", a.fit, base_mode="stf")
    ref, _ = build_source(r, scene, "original-lod", lod_max=3)
    stf, _ = build_source(r, scene, "original-stf")
    srcs = {"neural-v2-lod": lod, "neural-v2": nv2, "original-lod3": ref, "original-stf": stf}
    names = list(srcs)
    out = dict(fit=a.fit, size=[W, H], levels={p["stem"]: dict(levels=p["levels"], level_map=p["level_map"]) for p in info["per_material"]},
               label=info["label"], cameras={})
    fit_idx = sorted(i for p in info["per_material"] for i in p["indices"])
    for cam_name in a.cameras:
        cam = CAMERAS[a.scene][cam_name]
        gb0 = r.rasterize(cam, W, H)
        fitted = gb0["valid"] & torch.isin(gb0["mat"].clamp(min=0), torch.tensor(fit_idx, device="cuda"))
        masks = dict(fitted=fitted)

        def acc(start, n, snaps=()):
            s = {k: None for k in names}
            snap = {}
            for i, f in enumerate(range(start, start + n)):
                gb = r.rasterize(cam, W, H, jitter_at(f))
                for k in names:
                    rgb = r.render(srcs[k], cam, W, H, frame=f, gb=gb, timing=False, ambient=a.ambient)["rgb"]
                    s[k] = rgb.clone() if s[k] is None else s[k].add_(rgb)
                if i + 1 in snaps:
                    snap[i + 1] = {k: display(s[k] / (i + 1)) for k in names}
            return {k: display(s[k] / n) for k in names}, snap

        conv, _ = acc(1000, a.converged)
        _, snaps = acc(0, max(a.frames), set(a.frames))
        cr = dict(pixel_share_fitted=float(fitted.float().mean()),
                  converged=dict(lod_vs_original_lod3=flip_masked(conv["original-lod3"], conv["neural-v2-lod"], masks),
                                 nonlod_vs_original_stf=flip_masked(conv["original-stf"], conv["neural-v2"], masks),
                                 lod_vs_nonlod=flip_masked(conv["neural-v2"], conv["neural-v2-lod"], masks)),
                  n_frame_vs_own_converged={k: {str(n): flip_masked(conv[k], snaps[n][k], masks) for n in a.frames} for k in names})
        print(cam_name, json.dumps(cr["converged"], indent=None), flush=True)
        out["cameras"][cam_name] = cr
    save(f"neural:{a.fit}", out, a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("measure", "timing", "neural"))
    ap.add_argument("--scene", default="BistroInterior")
    ap.add_argument("--cameras", nargs="+", default=["entrance", "bar"])
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fit", default="out/bistro-v2")
    ap.add_argument("--frames", nargs="+", type=int, default=[1, 4, 16])
    ap.add_argument("--converged", type=int, default=256)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--taa-warmup", type=int, default=32)
    ap.add_argument("--taa-frames", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=10, help="timing: warm-up frames")
    ap.add_argument("--ambient", type=float, default=0.3)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.cmd == "timing" and a.frames == [1, 4, 16]:
        a.frames = 60
    elif a.cmd == "timing":
        a.frames = a.frames[0]
    {"measure": measure, "timing": timing, "neural": neural}[a.cmd](a)


if __name__ == "__main__":
    main()
