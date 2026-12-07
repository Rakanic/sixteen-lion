"""Collect deliverable 3's numbers into summary.json and print the README tables.

Inputs: the three bistro_compare runs in this folder (all56-entrance, all56-bar, ten-entrance), coverage.json
(coverage.py), metrics.json of the 56 fits in out/bistro-bilerp4, and the earlier ten-material runs in
results/renderer/neural-compare{,-v2,-v2x2}.

    pixi run python results/renderer/bistro-all/summarize.py
"""

import json
import pathlib
import statistics as st

import yaml

HERE = pathlib.Path(__file__).parent
R = HERE.parent
FIT = pathlib.Path("out/bistro-bilerp4")
all56 = [m.split("/", 1)[1] for m in yaml.safe_load(open("configs/bistro-bilerp4-all.yaml"))["sweep"]["material"]]
ten = all56[:10]
load = lambda p: json.loads(pathlib.Path(p).read_text())
cov = load(HERE / "coverage.json")
mats = cov["materials"]
uniq = [m for m in mats if not m["duplicate_of_earlier_slot"]]  # one row per distinct stem (slots 28/64 share one)
SCENE_KEYS = ("neural_pixel_share", "flip_neural_pixels", "flip_whole_frame", "psnr_neural_pixels", "psnr_whole_frame",
              "neural_bytes_total", "bc_bytes_top_level_total", "bc_bytes_with_mips_total", "flip_whole_frame_pytorch",
              "psnr_whole_frame_pytorch", "cuda_vs_pytorch", "decoder_ms_per_frame_median")


def scene_run(name):
    d = load(HERE / name / "neural_compare.json")
    s = {k: d[k] for k in SCENE_KEYS if k in d}
    s.update(camera=d["camera"], materials=d["materials_fitted"], materials_filter=d["materials_filter"],
             neural_vs_bc_top_ratio=d["bc_bytes_top_level_total"] / d["neural_bytes_total"],
             materials_with_pixels=sum(p["pixel_share"] > 0 for p in d["per_material"]),
             materials_without_pixels=sorted(p["material"] for p in d["per_material"] if p["pixel_share"] == 0),
             crop=load(HERE / name / "crop.json"))
    return s, d


runs = {k: scene_run(k) for k in ("all56-entrance", "all56-bar", "ten-entrance")}

# per-material flat-plane table
flat = []
for m in all56:
    j = load(FIT / "bistro" / m / "m/shade4/nvfp4/metrics.json")
    flat.append(dict(material=m, original_ten=m in ten, psnr_texel=j["psnr_texel"], psnr_shaded=j["psnr_shaded"], flip=j["flip"],
                     bpp_total=j["bpp_total"], train_s=j["train_s"],
                     pixel_share_entrance=next(p["pixel_share"] for p in runs["all56-entrance"][1]["per_material"] if p["material"] == m),
                     pixel_share_bar=next(p["pixel_share"] for p in runs["all56-bar"][1]["per_material"] if p["material"] == m)))


def stats(xs):
    return dict(min=min(xs), median=st.median(xs), mean=st.mean(xs), max=max(xs))


flat_stats = {k: stats([r[k] for r in flat]) for k in ("psnr_texel", "psnr_shaded", "flip", "bpp_total", "train_s")}
flat_stats["train_s"]["sum_gpu_hours"] = sum(r["train_s"] for r in flat) / 3600
flat_stats["flip_mean_original_ten"] = st.mean(r["flip"] for r in flat if r["original_ten"])
flat_stats["flip_mean_other_46"] = st.mean(r["flip"] for r in flat if not r["original_ten"])

# comparison on the original ten (entrance)
old = {k: load(R / d / "neural_compare.json") for k, d in
       (("bilinear (PyTorch)", "neural-compare"), ("concat4 + one-term NVFP4 W1 (CUDA v2, fp4)", "neural-compare-v2"),
        ("concat4 + two-term NVFP4 W1 (CUDA v2, fp4x2)", "neural-compare-v2x2"))}
old["bilerp4 + one-term NVFP4 W1 (CUDA v2, fp4)"] = runs["ten-entrance"][1]
base = old["bilinear (PyTorch)"]
fp_mean = lambda d: st.mean(p["flip_flat_plane"] for p in d["per_material"])
ten_table = []
for k, d in old.items():
    assert sorted(p["material"] for p in d["per_material"]) == sorted(ten), k
    ten_table.append(dict(model=k, flip_neural_pixels=d["flip_neural_pixels"], vs_bilinear=d["flip_neural_pixels"] / base["flip_neural_pixels"] - 1,
                          flip_whole_frame=d["flip_whole_frame"], flip_flat_plane_mean=fp_mean(d), flat_vs_bilinear=fp_mean(d) / fp_mean(base) - 1,
                          psnr_neural_pixels=d["psnr_neural_pixels"], neural_bytes_total=d["neural_bytes_total"], neural_pixel_share=d["neural_pixel_share"]))

# per material on the ten: bilerp4 vs bilinear (same cfg except filter / w1_fmt)
B = {p["material"]: p for p in base["per_material"]}
N = {p["material"]: p for p in runs["ten-entrance"][1]["per_material"]}
ten_per_material = [dict(material=m, psnr_texel_bilinear=B[m]["psnr_texel"], psnr_texel_bilerp4=N[m]["psnr_texel"],
                         flip_flat_bilinear=B[m]["flip_flat_plane"], flip_flat_bilerp4=N[m]["flip_flat_plane"]) for m in ten]
ten_wins = dict(psnr_texel=sum(r["psnr_texel_bilerp4"] > r["psnr_texel_bilinear"] for r in ten_per_material),
                flip_flat_plane=sum(r["flip_flat_bilerp4"] < r["flip_flat_bilinear"] for r in ten_per_material), of=10)

# coverage
coverage = {}
for c, v in cov["cameras"].items():
    px = lambda sel: sum(m["pixels"][c] for m in mats if sel(m))
    coverage[c] = dict(
        frame_pixels=v["frame_pixels"], geometry_pixels=v["valid_pixels"], geometry_share_of_frame=v["valid_pixels"] / v["frame_pixels"],
        all56=dict(share_of_frame=px(lambda m: m["fitted"]) / v["frame_pixels"], share_of_geometry=px(lambda m: m["fitted"]) / v["valid_pixels"]),
        original_ten=dict(share_of_frame=px(lambda m: m["original_ten"]) / v["frame_pixels"], share_of_geometry=px(lambda m: m["original_ten"]) / v["valid_pixels"]),
        excluded=dict(share_of_frame=px(lambda m: not m["fitted"]) / v["frame_pixels"], share_of_geometry=px(lambda m: not m["fitted"]) / v["valid_pixels"]),
        fitted_materials_with_zero_pixels=sorted({m["stem"] for m in mats if m["fitted"]} - {m["stem"] for m in mats if m["fitted"] and m["pixels"][c] > 0}),
    )
tb = lambda sel, k: sum(m[k] for m in uniq if sel(m))
coverage["materials"] = dict(slots=len(mats), distinct_stems=len(uniq), all56=sum(m["fitted"] for m in uniq), original_ten=sum(m["original_ten"] for m in uniq),
                             excluded=sum(not m["fitted"] for m in uniq), distinct_texture_sets_of_56=cov["distinct_texture_sets_of_56"],
                             byte_identical_groups=cov["byte_identical_groups"])
coverage["texture_bytes"] = {k: dict(all=tb(lambda m: True, k), all56=tb(lambda m: m["fitted"], k), original_ten=tb(lambda m: m["original_ten"], k),
                                     excluded=tb(lambda m: not m["fitted"], k)) for k in ("tex_bytes_top", "tex_bytes_with_mips")}
coverage["excluded"] = [dict(index=m["index"], material=m["stem"], failed_rules=m["failed_rules"], tex_bytes_top=m["tex_bytes_top"],
                             **{f"share_of_frame_{c}": m["pixels"][c] / cov["cameras"][c]["frame_pixels"] for c in cov["cameras"]})
                        for m in mats if not m["eligible"]]
coverage["tool_mask_check"] = {c: dict(tool_neural_pixel_share_of_geometry=runs[f"all56-{c}"][0]["neural_pixel_share"],
                                       coverage_py_share_of_geometry=coverage[c]["all56"]["share_of_geometry"]) for c in cov["cameras"]}

summary = dict(
    protocol=dict(scene="BistroInterior", cameras={"entrance": "eye (6.5,1.7,4.5) target (4.5,1.6,-8)", "bar": "eye (1,1.7,-2) target (9,1.5,-9)"},
                  size=[1920, 1080], frames=32, ambient=0.3, fits="out/bistro-bilerp4 (configs/bistro-bilerp4-all.yaml): bilerp4, NVFP4 latents, one-term NVFP4 layer-1 weights, mid grid, 20000 steps, texel + 4x shading loss",
                  neural="CUDA decoder v2, FP4-direct layer 1, output-space stochastic filtering, seed = screen pixel index",
                  reference="original (decoded BC) textures through the same atlas path, same jitter and tap seeds; unfitted materials use original textures in both renders",
                  flip="flip_evaluator LDR, applyMagma=False; 'neural pixels' = mean over pixels whose material has a fit",
                  bytes="neural = latents + MLP (MLP counted at 16 bits); BC = BaseColor + Normal + Specular top level (no mips) of the same materials",
                  tool="tools/bistro_compare.py (--materials configs/bistro-bilerp4.yaml for the ten)"),
    scene={k: v[0] for k, v in runs.items()},
    original_ten_entrance=ten_table,
    original_ten_bilerp4_vs_bilinear_per_material=dict(materials=ten_per_material, bilerp4_better=ten_wins,
                                                        cfg_difference="only filter (bilinear -> bilerp4) and w1_fmt (float -> nvfp4); same steps, grid, loss, seed settings"),
    coverage=coverage,
    flat_plane=dict(per_material=flat, stats=flat_stats),
    caveats=["single training seed per material; one view per camera", "decoder timings were taken on a busy shared GPU: not a performance number",
             "the reference is decoded BC data (there is no uncompressed Bistro), so the claim is error at fewer bytes, not a win over BC at equal bytes",
             "only the last scene slot of a stem is overridden (bistro_compare behaviour); slot 28 (MASTER_Wood_Painted3, duplicate of 64) has 0 pixels in both views, so no effect here",
             f"{len(coverage['entrance']['fitted_materials_with_zero_pixels'])} (entrance) and {len(coverage['bar']['fitted_materials_with_zero_pixels'])} (bar) of the 56 fits have zero pixels; scene FLIP says nothing about them, only the flat-plane table does"],
)
(HERE / "summary.json").write_text(json.dumps(summary, indent=1))
import csv  # noqa: E402

with open(HERE / "flat_plane.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(flat[0]))
    w.writeheader()
    for row in flat:
        w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
print(json.dumps({k: summary[k] for k in ("scene", "original_ten_entrance")}, indent=1, default=str)[:6000])
print(json.dumps({k: v for k, v in coverage.items()}, indent=1)[:8000])
print(json.dumps(flat_stats, indent=1))
