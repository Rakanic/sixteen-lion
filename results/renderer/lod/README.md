# Per-pixel resolution selection (LOD) on BistroInterior

`tools/eval_lod.py` (`measure`, `timing`, `neural`) writes `lod_measure.json`. Setup: 1920x1080, entrance and bar
cameras. Sources (`sixteen.render.sources.AtlasSource`):
- **stf**: `original-stf`, one bilinear-weighted tap at level 0.
- **lod**: `original-lod`. Level floor(LOD) or floor(LOD)+1, picked at random with probability frac(LOD), then the
  STF tap in that level. LOD is log2(rho), computed exactly as the trilinear lookup does (`footprint_lod`).
- **lod3**: lod with the LOD clamped to 3, i.e. what neural mips 1..3 can reach.
- **trilinear**: `original`, deterministic, so only the camera jitter adds noise. It is the floor for every other row.

rho is texels per pixel step on the albedo map's level 0, measured on the unjittered G-buffer. "Fitted" means the
pixels of the 14 materials fitted in `out/bistro-v2`.

## rho: texels per pixel

| camera | pixels | median | p90 | >1 | >2 | >4 | >8 | >16 |
|---|---|---|---|---|---|---|---|---|
| entrance | textured | 6.3 | 22.5 | 89 % | 72 % | 59 % | 42 % | 20 % |
| entrance | fitted | 6.3 | 21.6 | 92 % | 73 % | 60 % | 42 % | 19 % |
| bar | textured | 10.9 | 30.8 | 97 % | 97 % | 94 % | 68 % | 28 % |
| bar | fitted | 11.0 | 30.3 | 100 % | 100 % | 98 % | 70 % | 29 % |

The "~11 texels" figure in `decode_time_distance_oneterm.json` is a median over materials. Weighted by pixels,
the entrance median is 6.3. Between 42 % and 70 % of pixels have LOD > 3, so a neural path limited to mips 1..3
clamps them.

## Variance: FLIP of an N-frame accumulation against the same source's 256-frame converged image

Each cell is all pixels / rho > 4 pixels, averaged over 2 trials. The noise floor is the FLIP between two
independent 256-frame runs of the same source.

| camera | source | N=1 | N=4 | N=16 | noise floor |
|---|---|---|---|---|---|
| entrance | stf | 0.0316 / 0.0425 | 0.0167 / 0.0221 | 0.0086 / 0.0113 | 0.0031 |
| entrance | lod | 0.0246 / 0.0309 | 0.0138 / 0.0171 | 0.0074 / 0.0091 | 0.0029 |
| entrance | lod3 | 0.0256 / 0.0325 | 0.0141 / 0.0175 | 0.0074 / 0.0092 | 0.0028 |
| entrance | trilinear | 0.0189 / 0.0241 | 0.0100 / 0.0125 | 0.0045 / 0.0056 | 0.0008 |
| bar | stf | 0.0442 / 0.0447 | 0.0235 / 0.0238 | 0.0123 / 0.0125 | 0.0044 |
| bar | lod | 0.0291 / 0.0286 | 0.0165 / 0.0163 | 0.0090 / 0.0089 | 0.0036 |
| bar | lod3 | 0.0308 / 0.0305 | 0.0170 / 0.0168 | 0.0091 / 0.0090 | 0.0036 |
| bar | trilinear | 0.0210 / 0.0203 | 0.0112 / 0.0108 | 0.0050 / 0.0048 | 0.0008 |

## Temporal flicker

Static camera, jitter on. The value is the mean |frame t - frame t-1| in display space, measured over 32 frames
after 32 warm-up frames. Cells are all pixels / rho > 4 pixels.

| camera | source | after TAA | raw frames |
|---|---|---|---|
| entrance | stf | 0.00120 / 0.00171 | 0.0164 / 0.0235 |
| entrance | lod | 0.00080 / 0.00107 | 0.0107 / 0.0142 |
| entrance | lod3 | 0.00087 / 0.00118 | 0.0117 / 0.0159 |
| entrance | trilinear | 0.00055 / 0.00073 | 0.0082 / 0.0108 |
| bar | stf | 0.00182 / 0.00184 | 0.0245 / 0.0248 |
| bar | lod | 0.00100 / 0.00098 | 0.0129 / 0.0126 |
| bar | lod3 | 0.00110 / 0.00108 | 0.0144 / 0.0142 |
| bar | trilinear | 0.00063 / 0.00060 | 0.0091 / 0.0087 |

## Converged gap between sources

FLIP between 256-frame converged images. Cells are all / rho > 4 / fitted pixels.

| pair | entrance | bar |
|---|---|---|
| lod vs stf | 0.0144 / 0.0216 / 0.0135 | 0.0229 / 0.0239 / 0.0228 |
| lod3 vs stf | 0.0103 / 0.0151 / 0.0103 | 0.0175 / 0.0182 / 0.0180 |
| lod vs lod3 | 0.0072 / 0.0116 / 0.0061 | 0.0103 / 0.0108 / 0.0094 |
| trilinear vs stf (spec D5: 0.0155) | 0.0153 / 0.0228 / 0.0142 | 0.0239 / 0.0249 / 0.0235 |
| trilinear vs lod | 0.0041 / 0.0057 / 0.0036 | 0.0054 / 0.0056 / 0.0047 |

## Reading

- **Variance.** Resolution selection lowers single-frame error by 22 % (entrance) and 34 % (bar). It lowers flicker
  after TAA by 33 % and 45 %, or 37 % and 47 % on rho > 4 pixels. Camera jitter alone already accounts for the
  trilinear row. Measured against that floor, lod removes 55 to 70 % of the error and flicker that the texture
  tap adds. lod at N=4 roughly matches stf at N=6 to 9.
- **Clamping at level 3 keeps most of the gain** (lod3 is within 0.001 to 0.002 FLIP of lod), even though 42 to 70 %
  of pixels clamp.
- **The converged image moves.** Converged lod is close to trilinear (FLIP 0.004 to 0.005) and far from converged
  stf (0.014 to 0.023), because a mip level filters before shading. The gap is as large as spec D5's
  trilinear-vs-stf gap and comparable to the neural compression error. For the neural LOD path, compare against
  `original-lod` with the same `lod_max` (lod3 for mips 1..3), not against `original-stf`.
- **Caveat on texture sizes.** original-lod picks a LOD for each map from that map's own size. The neural path picks
  one LOD from the fit's 2048 size. The 14 fitted materials have 2048 albedo and normal maps, except Plates_Ceramic,
  whose albedo is 16x16 (about 1 % of entrance pixels). For that albedo, and for the small specular maps, lod3 is
  not exactly like for like. rho in the table above also uses the albedo size, so Plates_Ceramic pixels count as
  low-rho.

## Texture-stage time against the number of (material, level) groups

These runs used a busy shared GPU (GPU 1, about 94 % used by other jobs before and after), so treat them as
provisional. The 1080p frames are the same for every config, and the configs were rotated every frame. Each value
is the median over 60 frames. Levels 1..3 are pool-initialised level models: the right latent size, but untrained.

Columns:
- **sample() GPU ms**: CUDA events around `sample()`.
- **decode ms**: the decoder launches only.
- **launches**: non-empty launches per frame. For neural-v2 this is the 14 fits.

| config | entrance: sample() GPU ms | entrance: decode ms | entrance: launches | bar: sample() GPU ms | bar: decode ms | bar: launches |
|---|---|---|---|---|---|---|
| original-stf | 7.86 | – | – | 7.97 | – | – |
| original-lod | 8.96 | – | – | 8.57 | – | – |
| original-lod3 | 8.78 | – | – | 8.69 | – | – |
| neural-v2 (no LOD) | 13.57 | 0.37 | 14 | 13.79 | 0.35 | 14 |
| neural-v2-lod, levels 0 | 13.29 | 0.37 | 13 | 14.25 | 0.35 | 12 |
| neural-v2-lod, levels 0..1 | 13.35 | 0.37 | 15 | 14.37 | 0.35 | 13 |
| neural-v2-lod, levels 0..2 | 13.98 | 0.43 | 22 | 14.68 | 0.36 | 16 |
| neural-v2-lod, levels 0..3 | 14.45 | 0.52 | 32 | 14.35 | 0.44 | 25 |

- Rely on the decode column and the per-group cost. The sample() column spans the binning's host sync, so
  differences of under about 1 ms between its rows are noise.
- A median frame has 32 of the 56 possible (fit, level) groups non-empty at entrance and 25 at bar.
- Each extra group costs about 8 µs of decoder time: 0.37 to 0.52 ms for 14 to 32 launches. On a near-empty batch
  its gather, launch, clamp and scatter take about 25 µs of GPU time (`one_group_cost`). At 32 groups that adds
  about 0.15 ms of decode and up to about 0.5 ms in total, small next to the rest of the texture stage.
- The constant gap of about 5.7 ms between the neural and atlas rows has not been measured stage by stage. It is
  probably the binning's host sync, which costs a whole time slice on a contended GPU (an inference). The group
  count does not cause it: it is the same for neural-v2 and for the LOD rows.
- Suggested fix if the per-group cost matters on an idle GPU (not implemented): one launch for every group. Either
  the decoder takes a per-pixel (decoder table index) array and the kernel looks up that group's weights and grids,
  or all groups launch from a CUDA graph. Writing the output in place would remove the scatter and clamp per group.

## Neural LOD on real mips (prototype)

`neural_real_mips_main_door` in the JSON uses MASTER_Bistro_Main_Door from out/bistro-bilerp4 with real mip1..3,
written by the mip-fitting agent. Their flat-plane FLIP is 0.019, 0.025 and 0.031. All four levels load, the
texture sizes check out, and level_map is [0, 1, 2, 3]. Entrance, 1080p, 256-frame converged, Main_Door pixels
(15.5 % of the frame; the door is not visible from the bar camera):
- neural-v2-lod against original-lod3 has FLIP 0.0149. neural-v2 against original-stf has 0.0137.
- From N=1 to N=16, each source's FLIP against its own converged image is 0.0092 / 0.0062 / 0.0034 for
  neural-v2-lod, 0.0090 / 0.0062 / 0.0032 for neural-v2 and 0.011 / 0.0072 / 0.0040 for original-lod3.

The door's median rho at entrance is about 1, so few of its pixels use a level above 0. This run checks that the
path works on real checkpoints. It is not yet a measurement of variance at large footprints: that needs mips for
the high-rho materials (Wood, Plaster, Paris_Table_03).

## Neural LOD plumbing (untrained levels)

`neural_plumbing_pool_init` in the JSON records a run of `neural-v2-lod` on three out/bistro-v2 fits with untrained,
pool-initialised mip1..3. At level-L texel centres the kernel matches the PyTorch decode. Against the level-L
pyramid target, Main_Door scores 41.9, 29.7, 26.4 and 25.0 dB at L = 0..3. Pool initialisation alone is therefore
poor (fitted-pixel FLIP 0.054 against original-lod3, versus 0.011 for level 0 alone against stf), so the levels need
training. Rerun `tools/eval_lod.py neural --fit <dir>` as more mip checkpoints arrive.
