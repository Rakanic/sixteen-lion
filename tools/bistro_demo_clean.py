"""Clean demo videos: the image is the point, text is small and translucent.

    # three vertical strips of one continuous frame: original | one-term | two-term (decoder v2, CUDA)
    pixi run python tools/bistro_demo_clean.py strips --fit-one out/bistro-v2 --fit-two out/bistro-v2x2 --out results/renderer/demo-clean
    # original on the left of a sweeping divider, ours (two-term) on the right; also writes demo_clean_merged.mp4, the same video with a
    # cross-faded full-frame difference map every 12 s
    pixi run python tools/bistro_demo_clean.py wipe --fit-two out/bistro-v2x2 --out results/renderer/demo-clean
    # the same path as a full-frame FLIP map (purple/orange), for joining after the wipe; use --flip-every 3 so the map is fresh
    pixi run python tools/bistro_demo_clean.py flipfull --flip-every 3 --out results/renderer/demo-clean
    # the same path as a full-frame difference map (for joining after the wipe)
    pixi run python tools/bistro_demo_clean.py diff --fit-two out/bistro-v2x2 --out results/renderer/demo-clean
    # two videos from one render (two-term, CUDA): a big FLIP map and a big amplified difference image, each with the
    # original and neural frames as thumbnails on the right (1920x720)
    pixi run python tools/bistro_demo_clean.py maps --fit-two out/bistro-v2x2 --out results/renderer/demo-clean

1920x1080, 30 fps, 1350 frames along the BistroInterior path of tools/bistro_demo.py. Same camera, jitter, tap seeds and TAA for every
render. Overlays: short labels in small translucent pills, and one faint line at the bottom with the memory of the ten neural materials and
FLIP (mean over the video so far, over neural pixels; evaluated every `--flip-every` frames). Everything else (speedups, per-material
numbers) lives in the paper and the artifact, not on the video.
"""

import argparse
import json
import math
import os
import pathlib
import sys

import flip_evaluator as flip
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bistro_demo import font, path_cam  # noqa: E402
from sixteen.decoder import CudaDecoderV2  # noqa: E402
from sixteen.render.neural_ref import MixedSourceV2, OverrideStore, TensorSet, load_all_fits  # noqa: E402
from sixteen.render.renderer import TAA, Renderer, jitter_at  # noqa: E402
from sixteen.render.scene import load_scene  # noqa: E402
from sixteen.render.shade import to_display  # noqa: E402
from sixteen.render.sources import AtlasSource  # noqa: E402
from sixteen.render.textures import TextureAtlas  # noqa: E402


def pill(layer, text, xy, size=34, alpha_fg=225, anchor="la"):
    """Label: translucent white text with a soft shadow, no background box."""
    d = ImageDraw.Draw(layer)
    f = font(size)
    d.text((xy[0] + 2, xy[1] + 2), text, font=f, fill=(0, 0, 0, 110), anchor=anchor)
    d.text(xy, text, font=f, fill=(255, 255, 255, alpha_fg), anchor=anchor)


def faint(layer, text, xy, size=26, alpha=190, anchor="ls"):
    d = ImageDraw.Draw(layer)
    f = font(size)
    d.text((xy[0] + 2, xy[1] + 2), text, font=f, fill=(0, 0, 0, alpha // 2), anchor=anchor)  # soft shadow for legibility
    d.text(xy, text, font=f, fill=(255, 255, 255, alpha), anchor=anchor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["strips", "wipe", "maps", "diff", "flipfull"])
    ap.add_argument("--fit-one", default="out/bistro-v2")
    ap.add_argument("--fit-two", default="out/bistro-v2x2")
    ap.add_argument("--out", default="results/renderer/demo-clean")
    ap.add_argument("--frames", type=int, default=1350)
    ap.add_argument("--ambient", type=float, default=0.3)
    ap.add_argument("--flip-every", type=int, default=10)
    ap.add_argument("--crf", type=int, default=29)
    ap.add_argument("--cycle", type=int, default=360, help="wipe mode, merged video: frames per cycle (wipe, then difference map)")
    ap.add_argument("--wipe-len", type=int, default=240, help="frames of the cycle spent on the wipe before fading to the difference map")
    ap.add_argument("--fade", type=int, default=18, help="cross-fade length in frames")
    ap.add_argument("--merge-map", choices=["flip", "diff"], default="flip", help="wipe mode: which map the merged video cross-fades into")
    ap.add_argument("--diff-gain", type=float, default=40.0, help="grid mode: the frame difference is multiplied by this")
    ap.add_argument("--flip-max", type=float, default=0.1, help="grid mode: FLIP colour scale 0..flip-max")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    W, H = (1280, 720) if a.mode == "maps" else (1920, 1080)

    scene = load_scene("BistroInterior")
    r = Renderer(scene)
    fits2 = load_all_fits(scene, a.fit_two, dev)
    fits1 = load_all_fits(scene, a.fit_one, dev) if a.mode == "strips" else []
    stems = {f["stem"] for f in fits2} & ({f["stem"] for f in fits1} if fits1 else {f["stem"] for f in fits2})
    fits2 = [f for f in fits2 if f["stem"] in stems]
    fits1 = [f for f in fits1 if f["stem"] in stems]
    atlas = TextureAtlas(OverrideStore(r.store, {f["index"]: TensorSet(f["target"], dev) for f in fits2}))
    mk = lambda fits: MixedSourceV2(AtlasSource(atlas, "stf"), {f["index"]: CudaDecoderV2.from_checkpoint(f["ckpt"]) for f in fits})
    src = dict(ref=AtlasSource(atlas, "stf"), two=mk(fits2))
    if a.mode == "strips":
        src["one"] = mk(fits1)
    fitted = torch.zeros(len(scene.materials), dtype=torch.bool, device=dev)
    fitted[[f["index"] for f in fits2]] = True
    cmp_ = json.load(open("results/renderer/neural-compare-v2/neural_compare.json"))
    bc_mib, our_mib = cmp_["bc_bytes_top_level_total"] / 2**20, cmp_["neural_bytes_total"] / 2**20
    print(f"{a.mode}: {len(stems)} neural materials", flush=True)

    taa = {k: TAA(alpha=0.1) for k in src}
    to8 = lambda t: (t.flip(0).clamp(0, 1) * 255).round().byte().cpu().numpy()
    name = dict(strips="demo_clean_strips.mp4", wipe="demo_clean_wipe.mp4", maps="demo_clean_flip.mp4", diff="demo_clean_diff_full.mp4", flipfull="demo_clean_flip_full.mp4")[a.mode]
    wr = imageio.get_writer(out / name, fps=30, codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                            ffmpeg_params=["-crf", str(a.crf), "-preset", "medium"])
    wr2 = imageio.get_writer(out / ("demo_clean_diff.mp4" if a.mode == "maps" else "demo_clean_merged.mp4"), fps=30, codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                             ffmpeg_params=["-crf", str(a.crf), "-preset", "medium"]) if a.mode in ("maps", "wipe") else None
    keys = [k for k in ("one", "two") if k in src]
    ssum, sn, log, fm_cache = {k: 0.0 for k in keys}, 0, [], None
    for f in range(a.frames):
        cam = path_cam(f / (a.frames - 1))
        d = {}
        for k, s in src.items():
            o = r.render(s, cam, W, H, frame=f, jitter=jitter_at(f), ambient=a.ambient)
            d[k] = to_display(taa[k].resolve(o["rgb"], o["gb"], cam, W, H)).clamp(0, 1)
            if k == "ref":
                gb = o["gb"]
        if f % a.flip_every == 0 and f >= 8:
            mask = gb["valid"] & fitted[gb["mat"].clamp(min=0)]
            if mask.any():
                sn += 1
                for k in keys:
                    e, _, _ = flip.evaluate(d["ref"].cpu().numpy(), d[k].cpu().numpy(), "LDR", applyMagma=False)
                    e = torch.from_numpy(np.asarray(e)[..., 0]).to(dev)
                    ssum[k] += float(e[mask].mean())
                    if a.mode in ("maps", "flipfull"):
                        import matplotlib

                        rgb = torch.from_numpy(matplotlib.colormaps["magma"](e.clamp(0, a.flip_max).cpu().numpy() / a.flip_max)[..., :3]).float().to(dev)
                        rgb[~mask] = 0.5
                        fmap = rgb
        run = {k: (ssum[k] / sn if sn else None) for k in keys}
        log.append(dict(frame=f, **{f"run_{k}": run[k] for k in keys}))
        i = {k: to8(v) for k, v in d.items()}
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        if a.mode == "strips":
            img = np.concatenate([i["ref"][:, :640], i["one"][:, 640:1280], i["two"][:, 1280:]], 1).copy()
            for x in (640, 1280):
                img[:, x - 1 : x + 1] = 255
            pill(layer, "Original", (28, 24))
            pill(layer, "One-term weights", (668, 24))
            pill(layer, "Two-term weights", (1308, 24))
            if sn:
                pill(layer, f"FLIP {run['one']:.3f}", (1268, H - 24), size=46, anchor="rs")
                pill(layer, f"FLIP {run['two']:.3f}", (1908, H - 24), size=46, anchor="rs")
        elif a.mode == "maps":
            thumb = lambda arr: np.asarray(Image.fromarray(arr).resize((640, 360), Image.LANCZOS))
            diff = ((d["ref"] - d["two"]).abs().amax(-1) * a.diff_gain).clamp(0, 1)
            diff8 = (diff.flip(0)[..., None].repeat(1, 1, 3) * 255).round().byte().cpu().numpy()
            fl8 = to8(fmap) if sn else np.full((H, W, 3), 128, np.uint8)
            for big, w_, title in ((fl8, wr, f"FLIP (0 to {a.flip_max:g})"), (diff8, wr2, f"Difference x{a.diff_gain:g}")):
                img = np.zeros((720, 1920, 3), np.uint8)
                img[:, :1280] = big
                img[:360, 1280:] = thumb(i["ref"])
                img[360:, 1280:] = thumb(i["two"])
                img[:, 1279:1281] = 255
                img[359:361, 1280:] = 255
                layer = Image.new("RGBA", (1920, 720), (0, 0, 0, 0))
                pill(layer, title, (28, 22), size=36)
                pill(layer, "Original", (1280 + 20, 18), size=30)
                pill(layer, "Neural", (1280 + 20, 378), size=30)
                if sn:
                    pill(layer, f"FLIP {run['two']:.3f}", (1260, 720 - 24), size=44, anchor="rs")
                w_.append_data(np.asarray(Image.alpha_composite(Image.fromarray(img).convert("RGBA"), layer).convert("RGB")))
            if f % 150 == 0:
                print(f"frame {f}/{a.frames}", flush=True)
            continue
        elif a.mode == "flipfull":
            img = to8(fmap) if sn else np.full((H, W, 3), 128, np.uint8)
            pill(layer, f"FLIP (0 to {a.flip_max:g})", (28, 24), size=40)
            if sn:
                pill(layer, f"FLIP {run['two']:.3f}", (W - 28, H - 24), size=46, anchor="rs")
        elif a.mode == "diff":
            dg = ((d["ref"] - d["two"]).abs().amax(-1) * a.diff_gain).clamp(0, 1)
            img = (dg.flip(0)[..., None].repeat(1, 1, 3) * 255).round().byte().cpu().numpy()
            pill(layer, f"Difference x{a.diff_gain:g}", (28, 24), size=40)
            if sn:
                pill(layer, f"FLIP {run['two']:.3f}", (W - 28, H - 24), size=46, anchor="rs")
        else:
            x = int(W * (0.5 + 0.42 * math.sin(2 * math.pi * f / a.frames * 3)))
            img = np.concatenate([i["ref"][:, :x], i["two"][:, x:]], 1).copy()
            img[:, max(x - 1, 0) : x + 1] = 255
            pill(layer, "Original", (28, 24))
            pill(layer, "Neural", (W - 28, 24), anchor="ra")
            if sn:
                pill(layer, f"FLIP {run['two']:.3f}", (W - 28, H - 24), size=46, anchor="rs")
        frame = Image.alpha_composite(Image.fromarray(img).convert("RGBA"), layer).convert("RGB")
        wr.append_data(np.asarray(frame))
        if a.mode == "wipe":
            # merged video: the minimal wipe, with a cross-faded full-frame difference map every `cycle` frames
            cycle, wipe_len, fade = a.cycle, a.wipe_len, a.fade
            ph = f % cycle
            sm = lambda t: t * t * (3 - 2 * t)
            if ph < fade:
                w = (1 - sm(ph / fade)) if f >= cycle else 0.0
            elif ph < wipe_len:
                w = 0.0
            elif ph < wipe_len + fade:
                w = sm((ph - wipe_len) / fade)
            else:
                w = 1.0
            if w > 0:
                if a.merge_map == "flip":
                    import matplotlib

                    if f % 3 == 0 or fm_cache is None:
                        mk_ = gb["valid"] & fitted[gb["mat"].clamp(min=0)]
                        e_, _, _ = flip.evaluate(d["ref"].cpu().numpy(), d["two"].cpu().numpy(), "LDR", applyMagma=False)
                        e_ = torch.from_numpy(np.asarray(e_)[..., 0]).to(dev)
                        rgb_ = torch.from_numpy(matplotlib.colormaps["magma"](e_.clamp(0, a.flip_max).cpu().numpy() / a.flip_max)[..., :3]).float().to(dev)
                        rgb_[~mk_] = 0.5
                        fm_cache = to8(rgb_)
                    dimg, title_ = fm_cache, f"FLIP (0 to {a.flip_max:g})"
                else:
                    dg = ((d["ref"] - d["two"]).abs().amax(-1) * a.diff_gain).clamp(0, 1)
                    dimg = (dg.flip(0)[..., None].repeat(1, 1, 3) * 255).round().byte().cpu().numpy()
                    title_ = f"Difference x{a.diff_gain:g}"
                dl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                pill(dl, title_, (28, 24), size=40)
                if sn:
                    pill(dl, f"FLIP {run['two']:.3f}", (W - 28, H - 24), size=46, anchor="rs")
                dframe = Image.alpha_composite(Image.fromarray(dimg).convert("RGBA"), dl).convert("RGB")
                mframe = (np.asarray(frame).astype(np.float32) * (1 - w) + np.asarray(dframe).astype(np.float32) * w).round().astype(np.uint8)
            else:
                mframe = np.asarray(frame)
            wr2.append_data(mframe)
        if f % 150 == 0:
            print(f"frame {f}/{a.frames}", flush=True)
    wr.close()
    if wr2 is not None:
        wr2.close()
    (out / (name[:-4] + "_metrics.json")).write_text(json.dumps(dict(mode=a.mode, frames=a.frames, flip_every=a.flip_every,
        final_running_mean={k: (ssum[k] / sn if sn else None) for k in keys}, bc_mib=bc_mib, ours_mib=our_mib)))
    print(name, round((out / name).stat().st_size / 1e6, 1), "MB", {k: (round(ssum[k] / sn, 4) if sn else None) for k in keys})


if __name__ == "__main__":
    main()
