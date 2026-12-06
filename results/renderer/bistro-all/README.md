# Every eligible BistroInterior material, bilerp4 (deliverable 3)

56 materials fitted with the bilerp4 model: NVFP4 latents, one-term NVFP4 layer-1 weights, mid grid, 20000 steps,
texel + 4x shading loss (`configs/bistro-bilerp4-all.yaml`, fits in `out/bistro-bilerp4`). All numbers are in `summary.json`.

## Protocol

- Scene comparison: `tools/bistro_compare.py`. BistroInterior, cameras `entrance` and `bar` (`tools/render_bistro.py`),
  1920x1080, 32 jittered frames, ambient 0.3.
- Neural render: CUDA decoder v2 (FP4-direct layer 1, output-space stochastic filtering, seed = screen pixel index).
- Reference: the original textures, which are decoded BC data, through the same atlas path with the same jitter and tap seeds.
  Materials without a fit use their original textures in both renders.
- FLIP: `flip_evaluator`, LDR, `applyMagma=False`. "Neural pixels" means the pixels whose material has a fit.
- Bytes: neural = latents + MLP (MLP counted at 16 bits). BC = BaseColor + Normal + Specular of the same materials, top level only.
- The tool's own checks passed for all 56 fits: checkpoint PSNR matches metrics.json within 0.02 dB; the per-pixel forward
  matches the pre-decoded texels; pushing the target through the neural path renders identically.
- Reproduce: `bistro_compare.py --fit out/bistro-bilerp4 --camera {entrance,bar} --out results/renderer/bistro-all/all56-<camera>`.
  For the original ten, add `--materials configs/bistro-bilerp4.yaml` (out `ten-entrance`). Then run `coverage.py` and `summarize.py` in this folder.

Subfolders `all56-entrance`, `all56-bar` and `ten-entrance` each hold `neural_compare.json`, plus 1280x720 images:
`reference.jpg`, `neural.jpg`, `flip.jpg` (magma colour map, FLIP 0 to 0.2), and `crop.jpg` (the worst 960x540 window).

## 1. Scene comparison, all 56 fits

| | entrance | bar |
|---|---|---|
| FLIP, neural pixels | 0.0099 | 0.0124 |
| FLIP, whole frame | 0.0093 | 0.0120 |
| PSNR, neural pixels | 55.1 dB | 52.7 dB |
| neural pixels, share of geometry | 95.0 % | 97.1 % |
| fits with pixels in view | 40 of 56 | 43 of 56 |
| neural bytes, 56 materials | 159.0 MiB | same |
| BC bytes, same materials, top level (with mips) | 312.0 MiB (416.0 MiB) | same |
| BC / neural | 1.96x | same |
| CUDA vs PyTorch decode, display values | max 6.0e-4, mean 2.6e-5 | max 1.8e-3, mean 2.3e-5 |

The bar view has higher FLIP than the entrance view. That fits its mix of materials: 21 % of its pixels are `Plaster_Red`
(one of the worst flat-plane fits, 36.5 dB texel PSNR), against 3 % at the entrance. Per-material scene FLIP was not
measured, so this is not established. The CUDA-vs-PyTorch maximum difference is also larger at the bar (1.8e-3, against
6e-4 at the entrance); the mean is the same, 2e-5.

## 2. The original ten, entrance (directly comparable to the earlier table)

The earlier rows are taken from `results/renderer/neural-compare{,-v2,-v2x2}`. The bilinear row was re-run with the
modified tool and reproduced exactly (FLIP on neural pixels 0.010649).

| model (decode) | FLIP, neural px | vs bilinear | FLIP, whole frame | flat-plane FLIP (mean of 10) | vs bilinear | PSNR, neural px |
|---|---|---|---|---|---|---|
| bilinear (PyTorch) | 0.0106 | | 0.0097 | 0.0232 | | 53.7 dB |
| concat4 + one-term NVFP4 W1 (CUDA v2, fp4) | 0.0153 | +44 % | 0.0140 | 0.0277 | +19 % | 51.5 dB |
| concat4 + two-term NVFP4 W1 (CUDA v2, fp4x2) | 0.0135 | +27 % | 0.0123 | 0.0261 | +12 % | 52.0 dB |
| **bilerp4 + one-term NVFP4 W1 (CUDA v2, fp4)** | **0.0099** | **−7 %** | 0.0090 | 0.0201 | −13 % | 55.1 dB |

On these ten, bilerp4 with FP4-direct weights has lower error than the bilinear model (float weights) at about the same total
neural bytes (latents + MLP: 28.4 MiB vs 28.3 MiB). The training configs differ only in `filter` and `w1_fmt`.
Per material, bilerp4 is better on 9 of 10 in both texel PSNR and flat-plane FLIP. The one loss is Plates_Ceramic
(63.2 to 62.1 dB, FLIP 0.0049 to 0.0059), which is already the easiest material. The biggest gains are on the two
plaster materials (+1.9 and +2.4 dB). One seed and one view: do not quote the −7 % as a precise figure.
Per-material values are in `summary.json` under `original_ten_bilerp4_vs_bilinear_per_material`.

## 3. Coverage

Pixel shares are from the G-buffer at 1920x1080. "Frame" means all pixels; "geometry" means pixels covered by geometry
(98.3 % of the frame at the entrance, 99.0 % at the bar). The tool's neural mask matches coverage.py exactly.

| | entrance, frame | entrance, geometry | bar, frame | bar, geometry |
|---|---|---|---|---|
| all 56 fits | 93.4 % | 95.0 % | 96.2 % | 97.1 % |
| original 10 | 89.7 % | 91.3 % | 85.6 % | 86.4 % |
| not eligible (14 materials) | 4.9 % | 5.0 % | 2.8 % | 2.9 % |

| | count | texture bytes, top level | share |
|---|---|---|---|
| BistroInterior materials (71 slots, 70 distinct; slots 28 and 64 share textures) | 70 | 366.0 MiB | |
| fitted (all 56) | 56 | 312.0 MiB | 80 % of materials, 85 % of bytes |
| original 10 | 10 | 60.0 MiB | 14 % of materials, 16 % of bytes |
| not eligible | 14 | 54.0 MiB | 20 % of materials, 15 % of bytes |

Texture bytes count every map a material has, emissive included. The 56 fits contain 49 distinct texture sets: six
groups are byte-identical (for example Plaster/Plaster2 and Wood/Paris_Table_03). Bytes are still counted per material.

**Eligibility rule** (`tools/bistro_pick.py`, `eligible`): a material needs all three maps (BaseColor, Normal, Specular),
1024² or more detail in albedo or normal, no real alpha, and no emissive map. The 9-channel target cannot hold opacity
or emissive. Excluded materials, with every rule each one fails:

| slot | material | fails | frame share, entrance | frame share, bar |
|---|---|---|---|---|
| 7 | TransparentGlass | no detail (16² albedo, 1² normal) | 1.54 % | 1.20 % |
| 12 | Paris_Table_cloth_01 | no specular map; real alpha | 0.98 % | 0.35 % |
| 39 | Paris_Ceiling_Lamp | emissive | 0.61 % | 0.37 % |
| 8 | Paris_LiquorBottle_01_Glass_Wine | no detail | 0.28 % | 0.18 % |
| 59 | Paris_Wall_Light_Interior | emissive | 0.26 % | 0.14 % |
| 40 | Paris_CeilingFan | emissive | 0.23 % | 0 |
| 47 | Paris_LiquorBottle_02_Glass | no detail | 0.21 % | 0.08 % |
| 38 | MASTER_Interior_01_Paris_Lantern | emissive; real alpha | 0.21 % | 0.25 % |
| 46 | Plants_plants | real alpha | 0.16 % | 0.06 % |
| 48 | Paris_LiquorBottle_01_Glass | no detail | 0.15 % | 0.06 % |
| 49 | Paris_LiquorBottle_03_Glass | no detail | 0.14 % | 0.10 % |
| 53 | Plates_Details | real alpha | 0.10 % | 0.02 % |
| 35 | MASTER_Interior_01_White_Plastic | no detail | 0.02 % | 0.03 % |
| 60 | Paris_Wall_Bulb_Light | no detail | 0 | 0 |

The seven "no detail" materials (glass, white plastic, bulb) are 16² constants and gain nothing from compression. Together
they are 2.4 % of the entrance frame and 1.6 % of the bar frame. The real cost of the rule is the 7 materials with alpha
or emissive maps (4 of each; the lantern has both). They hold all 54 MiB of the excluded textures.

## 4. Flat-plane metrics of the 56 fits (metrics.json)

| | min | median | mean | max |
|---|---|---|---|---|
| texel PSNR | 34.5 dB | 49.2 dB | 47.9 dB | 62.1 dB |
| shaded PSNR | 33.9 dB | 48.2 dB | 48.1 dB | 63.9 dB |
| FLIP | 0.0048 | 0.0154 | 0.0198 | 0.0550 |
| bpp (total) | 5.68 | 5.68 | 5.68 | 5.68 |
| train time | 216 s | 265 s | 284 s | 1218 s |

Training took 4.4 GPU-hours in total on a shared GPU. The 1218 s outlier is Plates_Ceramic, one of the original ten;
most likely the GPU was contended at the time. Mean flat-plane FLIP is 0.0201 over the original ten and 0.0197 over the other 46.
The full 56-row table is `flat_plane.csv`, also under `flat_plane.per_material` in `summary.json`. It includes each material's
pixel share of geometry in both views.

Worst fits:

| material | texel PSNR | shaded PSNR | FLIP | pixel share entrance / bar |
|---|---|---|---|---|
| Metal_Bronze_01 | 51.5 dB | 46.3 dB | 0.0550 | <0.01 % / 0.01 % |
| MASTER_Interior_01_Plaster (and Plaster2, identical) | 34.5 dB | 33.9 dB | 0.0463 | 6.7 % / 10.0 % |
| Paris_Beertap | 38.6 dB | 38.6 dB | 0.0408 | 0.2 % / 0.2 % |
| MASTER_Interior_01_Plaster_Red | 36.5 dB | 36.7 dB | 0.0377 | 3.2 % / 21.2 % |
| MASTER_Concrete_Grooved | 36.7 dB | 36.0 dB | 0.0375 | 0 / 0 |

Metal_Bronze_01 is odd: good texel PSNR but the worst flat-plane FLIP. It covers almost no pixels.

## Caveats

- One training seed per material, and one view per camera.
- Scene FLIP says nothing about the 16 (entrance) and 13 (bar) fits that have no pixels in view. For those, the
  flat-plane table is the only evidence.
- The reference is decoded BC data; there is no uncompressed Bistro. So the claim is "this FLIP at 1.96x fewer bytes
  than BC", not "better than BC at equal bytes".
- `bistro_compare` overrides only the last scene slot of each stem. Slot 28 (MASTER_Wood_Painted3, a duplicate of 64)
  has 0 pixels in both views, so this has no effect here.
- `neural_compare.json` reports decoder ms (around 20 ms per frame for 56 full-frame decodes). These were measured on a busy
  shared GPU and are not a performance number. The seed-matched path also decodes a full frame per material; the
  real-time path does not.
