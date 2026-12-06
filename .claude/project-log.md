---
project: Sixteen Wide — neural texture decoders for GPU matrix hardware
goal: Bistro at 1920×1080 rendered in real time with every material stored in block-scaled (MX / NVFP4) neural textures trained with shading-aware quantization, beating texel-loss QAT on FLIP-after-shading at equal memory, in a 4–6 page SIGGRAPH-format paper.
status: FP4-direct decoder v2 works (1.2x over fused FP16, native FP4 MMA); rounding 48/48; milestone report + paper draft in paper/ (not yet pushed to Overleaf)
code: github.com/Rakanic/sixteen-lion@main; paper/ = Overleaf submodule
---

# Sixteen Wide — neural texture decoders for GPU matrix hardware

## Now

Proposal accepted with feedback "missing graphics novelty". Main contribution is now a **real-time decoder that feeds 4-bit block-scaled latents straight into Blackwell FP4 Tensor Cores** (STF makes this possible); the quantization experiments (`results/README.md`) become a "what matters" study, with **rendering-aware rounding** as a supporting technique. Compressor done; decoder v1 (FP16 MMA) matches PyTorch at 0.8–1.2 ms per 1080p frame; the 4-neighbour model, where **the four neighbouring latent texels map onto the four scale blocks of one FP4 MMA**, is being trained, then the FP4-direct kernel. Milestone is due **Sun 2026-11-22, 23:59 PT** (2 days); there are no late days.

```mermaid
flowchart LR
  TEX[("PBR textures<br/>Poly Haven / Bistro")] --> CMP["compressor<br/>PyTorch + QAT"]
  CMP --> SL["GGX loss +<br/>rendering-aware rounding"]
  SL --> CMP
  CMP --> LAT[("latent grid<br/>MXFP4/6/8, NVFP4")]
  CMP --> W[("decoder weights<br/>FP16 / INT8")]
  LAT --> FLT{"latent filter<br/>STF: one FP4 tap"}
  FLT --> DEC["CUDA decoder<br/>FP4 block-scaled MMA"]
  W --> DEC
  DEC --> SH["shading<br/>GGX + spec-AA"]
  SH --> FB["Bistro frame<br/>1920×1080"]
  FB --> EV["eval<br/>PSNR, FLIP, ms"]
```

| metric | target | now |
|---|---|---|
| Bistro frame time at 1920×1080 (ms) | real time (set number by milestone) | — |
| bits per texel, 9 channels (BC1+BC5+BC1 = 16) | lower at equal quality | 5.3 (MXFP4) / 5.7 (NVFP4), mid grid |
| PSNR after shading vs uncompressed (dB) | report per format | 32.5–33.9 MXFP4, texel loss; +1.8 dB with shading loss |
| FLIP after shading (mean) | lower with shading-aware quant. than texel loss | −15 % MXFP4, −23 % fp32 (shading loss alone) |
| decode time, 1080p frame (ms) | FP4-direct vs FP16-unpack | 0.227 vs 0.275 (1.21x), idle GPU; compiled fp16 PyTorch 4.22 |
| formats working end to end | 5 (MXINT8, MXFP8, MXFP6, MXFP4, NVFP4) | 5 in compressor, 0 in decoder |

### Open

Course deliverables (team includes 284A, so all CS284A rules apply):

- [ ] **Milestone — Sun 11/22 23:59 PT** → Gradescope "[Final Project] Milestone": PDF in ACM SIGGRAPH template, with clickable links to webpage, slides and video
- [ ] Milestone report (paper format, ~1 page of content): what's done, preliminary results, progress vs plan, updated plan — drafted in `paper/milestone.tex` (61f56d6); needs links, team read, push to Overleaf
- [ ] Milestone video: ~1 min, every member appears or speaks, unlisted YouTube or Berkeley-visible Drive
- [ ] Milestone slides: 2–3 slides, linked from the webpage
- [ ] Persistent project webpage (GitHub Pages) linking report, video, slides
- [ ] **Final — Sun 12/6 23:59 PT** → Gradescope "[Final Project] Final Deliverables": 4–6 page SIGGRAPH-format paper, focused on a novel technical contribution (40 % of the course grade)
- [ ] Final video: 1–2 min, every member appears or speaks (showcase uses only this)
- [ ] Final webpage: abstract, technical approach (incl. problems + lessons), results, references, per-member contributions, a showcase gif/clip
- [ ] Paper, video and slides must make clear: starting point (tiny-cuda-nn, NTC SDK, prior renderer) vs what we built
- [ ] **Presentation — Mon 12/7 or Tue 12/8**: 5 min hard (incl. 1 min demo) + 3 min Q&A; title slide marks each member 184/284
- [ ] Attend ≥ 8 other groups' talks (10 % of project grade); up to 20 for 5 % extra credit
- [ ] Peer review form, each member individually (date TBD on Ed; required to get a grade)
- [ ] Everyone commits under their own GitHub account (staff check contribution records)

Technical, by priority:

- [x] P0 compressor: latent grid + MLP, fake-quant for uniform 8/4-bit, MXINT8, MXFP8, MXFP6, MXFP4, NVFP4; QAT with straight-through estimator
- [x] P0 fit 3 Poly Haven materials, quality-vs-bits plot + side-by-side crops (milestone figure)
- [x] P1 shading-aware block scales: worse than the spec rule in 12/12 cases (negative result)
- [x] P1 rendering-aware rounding pilot: −3 to −10 % FLIP on 3 materials, beats texel-aware rounding on all
- [ ] P1 rounding robustness: 6 materials × 2 seeds × MXFP4/NVFP4 × texel/shading training, unseen lighting (`configs/rounding-base.yaml`, running)
- [x] P0 CUDA decoder v1 for one material: NVFP4 latents, FP16 MMA, matches PyTorch (max err 1.3e-3)
- [x] P0 FP4 block-scaled MMA verified on RTX PRO 6000: `m16n8k64 kind::mxf4 block_scale`, needs target `sm_120a`
- [x] P0 4-neighbour (`concat4`) model: +2.3 % FLIP vs bilinear at equal memory; +12 % with NVFP4 layer-1 weights
- [x] P0 decoder v2: layer 1 as two FP4 block-scaled MMAs, output-space STF; 1.18–1.21x over fused FP16-unpack (idle GPU)
- [ ] P1 recover the +12 % FLIP of NVFP4 weights (try MXFP4 latents + FP8 weights, `kind::mxf8f6f4`); overlap latent fetches with MMAs
- [x] P0 Bistro loads with original textures in the renderer: interior + exterior render headless at 1080p (branch `renderer`, 2026-11-21; `docs/renderer-spec.md` §11). Neural sources via decoder v1 and v2 in progress; not yet: alpha, emissive
- [ ] P1 decode time vs latent format (FP4 / FP6 / FP8 / FP16 MMA) and Bistro frame time: the paper's headline numbers
- [ ] P1 all Bistro materials compressed, decoder wired into renderer, per-pixel LOD
- [ ] P1 BC1 baseline at equal memory
- [ ] P1 **supporting: latent-space filtering with STF** + temporal stability vs bit width (flicker under camera motion)
- [ ] P2 INT8 decoder weights; shared decoder across materials
- [ ] P2 footprint-aware precision (fewer bits for coarse mips)
- [ ] P3 stretch: 2×2-quad decode per evaluation, auto bit allocation, second GPU, open benchmark
- [ ] Literature check before claiming novelty: Thread-Efficient Decoding for NTC (2026), NTC with Hypernetworks (2026), Fujieda & Harada 2024, Weinreich et al. 2024 (block-compressed neural features)
- [ ] Fix "Fuijeda and Harada 2024" citation (spelling, title, venue)

## Terms

- **NTC**: neural texture compression; a material's textures stored as a small learned latent grid plus a tiny MLP that decodes texels per pixel.
- **latent grid**: the learned feature table the decoder samples; what we quantize.
- **MX formats**: OCP microscaling formats; blocks of 32 values share one 8-bit power-of-two scale (MXINT8, MXFP8, MXFP6, MXFP4).
- **NVFP4**: NVIDIA's FP4 with 16-value blocks and an FP8 scale.
- **QAT**: quantization-aware training; the forward pass simulates rounding, gradients pass straight through.
- **fake quantization**: simulated quantization. The forward pass rounds each value to what the format can represent but keeps it as an ordinary float, so the model trains on exactly the values the decoder will see; the backward pass pretends the rounding was the identity (straight-through estimator), because real rounding has zero gradient. "Fake" as opposed to real packing into 4-bit codes plus scales, which only happens at export (`pack_nvfp4`). Code: `fake_quant` in `python/sixteen/quant.py`.
- **shading-aware loss**: training loss computed on shaded radiance (GGX under random light/view) instead of on raw texel values.
- **shading-aware quant.**: the paper's contribution; shading-aware loss during QAT plus block scales chosen to minimize shading error.
- **paper/**: git submodule pointing at the team's Overleaf project (ACM SIGGRAPH `acmart` template).
- **STF**: stochastic texture filtering (Pharr et al. 2024); pick one texel tap per pixel at random with filter weights, decode once, let TAA average.
- **latent filter**: filtering done on the latent grid before decoding, since texture hardware cannot filter block-scaled values.
- **spec-AA**: specular anti-aliasing; widen roughness from the variance of filtered normals (Toksvig / LEAN) so quantized normals don't sparkle.
- **FLIP**: NVIDIA's perceptual image difference metric for rendered images.
- **QAT oscillation**: latents that keep crossing a rounding boundary under the straight-through gradient, so their final rounding is near random.
- **sensitivity**: accumulated squared gradient of the training loss per latent value; how much that value moves the loss.
- **block-scaled MMA**: a Tensor Core instruction that takes FP4/FP6/FP8 operands plus their per-block scales and multiplies them without unpacking to FP16.
- **rendering-aware rounding**: after training, choosing up or down for near-boundary latents by the shaded-image error (decoder frozen, same storage).
- **concat4**: the compressor mode that feeds the 4 nearest latent texels of each grid to the MLP as stored, instead of blending them.
- **output-space STF**: each pixel decodes one randomly chosen full-resolution texel per frame and TAA averages the colors; correct because colors are linear.
- **BC1**: hardware block compression format; the memory/quality baseline.
- **Bistro**: Amazon Lumberyard Bistro scene, the full-scene test.

## Log

### 2026-11-20 · Plan: deliverables and graphics-novelty additions

> Mapped every CS284A deliverable to dates, and added a rendering-side contribution: shading-aware QAT plus latent-space stochastic filtering, judged on shaded frames and temporal stability.

#### Before

```mermaid
flowchart LR
  TEX[("PBR textures")] --> CMP["compressor<br/>texel L2 + QAT"]
  CMP --> LAT[("latent grid<br/>MX / NVFP4")]
  LAT --> DEC["CUDA decoder<br/>Tensor Core"]
  DEC --> SH["shading"]
  SH --> EV["eval<br/>texel PSNR, ms"]
```

#### After

```mermaid
flowchart LR
  TEX[("PBR textures")] --> CMP["compressor<br/>QAT"]
  CMP --> SL["shading-aware loss<br/>diff. GGX"]
  SL --> CMP
  CMP --> LAT[("latent grid<br/>MX / NVFP4")]
  LAT --> FLT{"latent filter<br/>STF / 2×2 quad"}
  FLT --> DEC["CUDA decoder<br/>Tensor Core"]
  DEC --> SH["shading<br/>GGX + spec-AA"]
  SH --> EV["eval<br/>FLIP after shading,<br/>temporal, ms"]
```

#### Example

```scenario
{"title": "Two weeks left after the milestone", "unit": "day", "illustrative": true,
 "lanes": ["compressor (2)", "decoder + renderer (2)", "paper / video"],
 "before": {"caption": "Proposal schedule: every format, baseline and stretch in parallel; paper starts last.", "result": "paper written in 2 days, no graphics contribution",
   "events": [{"lane": "compressor (2)", "from": 0, "to": 9, "text": "all formats + INT8 + shared decoder"},
              {"lane": "decoder + renderer (2)", "from": 0, "to": 14, "text": "Bistro + BC1 + stretch"},
              {"lane": "paper / video", "from": 14, "to": 16, "text": "write everything", "status": "bad"}]},
 "after": {"caption": "Lock the core by 11/29, spend week 3 on the graphics contribution and its eval.", "result": "paper drafted from 11/30, figures from eval runs",
   "events": [{"lane": "compressor (2)", "from": 0, "to": 7, "text": "all formats + BC1"},
              {"lane": "compressor (2)", "from": 7, "to": 12, "text": "shading-aware loss", "status": "good"},
              {"lane": "decoder + renderer (2)", "from": 0, "to": 7, "text": "Bistro end to end"},
              {"lane": "decoder + renderer (2)", "from": 7, "to": 12, "text": "STF latent filter + temporal eval", "status": "good"},
              {"lane": "paper / video", "from": 8, "to": 16, "text": "paper + video in parallel", "status": "good"}]}}
```

#### Decisions

- **Add shading-aware QAT as the main graphics contribution.** Quantization error in normals and roughness matters only through the BRDF, so training on GGX-shaded radiance under random light/view should spend bits where shading is sensitive; it lives in the PyTorch compressor and is cheap to add.
- **Filter in latent space with STF, and evaluate temporal stability.** Block-scaled latents can't use hardware filtering anyway; one stochastic tap per pixel keeps the decode cost at one MLP call and makes "flicker under motion vs bit width" a rendering result, not just a PSNR table.
- **Rejected: keeping texel PSNR as the headline metric.** Reviewers flagged it as an ML-compression result; report FLIP on shaded Bistro frames first, texel PSNR second.

#### Open

- [ ] Confirm no 2026 preprint already does shading-aware QAT for block-scaled NTC
- [ ] Decide the frame-time target (e.g. ≤ 16.7 ms) once the GPU is fixed

### 2026-11-20 · Lock contribution: shading-aware block-scaled quantization

> Main contribution is QAT on shaded radiance plus shading-aware block scales for MX/NVFP4 latents; latent STF is the supporting result. Paper skeleton set up as an Overleaf submodule.

#### Before

```mermaid
flowchart LR
  CMP["compressor<br/>QAT"] --> SL["shading-aware loss<br/>diff. GGX"]
  SL --> CMP
  CMP --> LAT[("latent grid<br/>MX / NVFP4")]
  LAT --> FLT{"latent filter<br/>STF / 2×2 quad"}
```

#### After

```mermaid
flowchart LR
  CMP["compressor<br/>QAT"] --> SL["shading-aware quant.<br/>GGX loss + block scales"]
  SL --> CMP
  CMP --> LAT[("latent grid<br/>MX / NVFP4")]
  LAT --> FLT{"latent filter<br/>STF (supporting)"}
  PAP["paper/<br/>Overleaf submodule"]
```

#### Decisions

- **Shading-aware quantization is the one claimed contribution.** It ties the quantization scheme to rendering: both the training loss and the per-block scale are judged by GGX-shaded error, so the paper reads as graphics, not ML compression.
- **STF latent filtering is supporting, not claimed.** It is needed anyway (hardware can't filter block-scaled values) and gives the temporal-stability figure.
- **Rejected: 2×2-quad decode as a contribution.** Stays a stretch goal until a literature check confirms novelty.

#### Open

- [ ] Ablation design: texel-L2 QAT / shading-loss QAT / shading-loss + shading-aware scales, same bytes per material

### 2026-11-20 · First compressor results: formats, shading loss, latent profile

> Compressor and 4 experiments run. Block-scaled formats share one quality-vs-bits frontier; the shading loss helps 15–23 % FLIP, but no more at 4 bits than at fp32.

#### Before

```mermaid
flowchart LR
  TEX[("PBR textures")] --> CMP["compressor<br/>QAT"]
  CMP --> SL["GGX loss +<br/>rendering-aware rounding"]
  SL --> CMP
  CMP --> LAT[("latent grid<br/>MX / NVFP4")]
```

#### After

```mermaid
flowchart LR
  TEX[("PBR textures<br/>3 Poly Haven, 2k")] --> CMP["compressor<br/>fp32 → QAT (STE)"]
  CMP --> SL["GGX shading loss"]
  SL --> CMP
  CMP --> SS{"block scale / rounding<br/>by sensitivity"}
  SS --> LAT[("latent grid<br/>9 formats")]
  LAT --> EV["eval<br/>FLIP after shading"]
```

#### Decisions

- **The shading loss is a baseline, not the contribution.** Its FLIP gain is 23 % at fp32/fp16/MXFP8/MXFP6 and 15–17 % at 4 bits, so it is a general training improvement like prior appearance-driven work.
- **Novelty must come from quantization decisions made by rendered error.** Sensitivity spans ~3 decades and is uncorrelated with magnitude (r = 0.04), so max-abs and MSE rules cannot see it; a third of latents sit on a rounding boundary after QAT.
- **Rejected: grouped / vector codes over the 4-bit latents.** Measured entropy is 3.77–3.83 bits per 4-bit value and nearly every pair and quad occurs; LUT decoding stays an option for speed.

#### Results

| metric | value |
|---|---|
| FLIP, mid grid, MXFP4 vs fp32 (texel loss, 3 mat.) | 0.062 vs 0.046 |
| FLIP gain from shading loss, fp32 / MXFP4 | −23.1 % / −15.4 % |
| MX blocks with clipped max (castle_brick_07) | 27 % |
| latents within 2 % of a grid step from a rounding midpoint, before / after QAT (recomputed 2026-12-05, `results/profile/boundary.json`) | 3.9 % / 33 % |
| bits per 4-bit code, measured entropy | 3.83 |

#### Open

- [ ] Scale-selection and sensitivity-aware rounding results at 4 bits (texel- vs shading-weighted)
- [ ] Eval under unseen lighting; longer training for paper numbers (50k steps adds 0.4–0.9 dB)
- [ ] Remove stale uv files (`pyproject.toml`, `uv.lock`); pixi is the package manager

### 2026-11-21 · Paper plan: decoder-first, quantization as study

> Quantization gains are modest (3–10 % FLIP) and close to known methods, so the paper's main claim moves to decoding FP4 latents directly on Blackwell Tensor Cores.

#### Before

```mermaid
flowchart LR
  C1["main: shading-aware<br/>block-scaled quant."] --> P["paper"]
  C2["supporting:<br/>STF latent filter"] --> P
  DEC["CUDA decoder<br/>FP16 MMA"] --> P
```

#### After

```mermaid
flowchart LR
  DEC["main: FP4-direct decoder<br/>block-scaled MMA"] --> P["paper"]
  C2["STF: one FP4 tap<br/>enables FP4-direct"] --> DEC
  ST["study: formats,<br/>shading loss, QAT"] --> P
  C1["rendering-aware<br/>rounding"] --> P
```

#### Decisions

- **Headline = decoder that feeds 4-bit block-scaled latents to the FP4 Tensor Core path.** Bilinear filtering mixes four taps into non-FP4 values; one STF tap keeps the stored codes and scale intact, so decode skips unpacking to FP16.
- **Quantization results become a "what matters" section.** Format barely changes quality per bit, the shading loss is general, a third of latents round near-randomly after QAT, scale selection hurts; rendering-aware rounding is one supporting technique.
- **Rejected: rendering-aware rounding as the main claim.** It is AdaRound with a rendering loss and gains 3–10 % FLIP; reviewers would call it incremental.

#### Paper outline (4–6 pages, acmtog)

| § | content | figure / table |
|---|---|---|
| 1 Intro | NTC meets block-scaled matrix hardware; 3 contributions | teaser: Bistro, FP4 materials |
| 2 Related | NTC, neural materials, block-compressed features, thread-efficient NTC decoding, MX/NVFP4, QAT + AdaRound, STF | — |
| 3 Formats | MX / NVFP4 recap; one NVFP4 block = one texel's 16 latents | block-to-texel layout |
| 4 Method | compressor + shading loss; STF tap → FP4 MMA fragments; rendering-aware rounding | decoder dataflow |
| 5 Results | format curves; shading loss + control; rounding (seeds, unseen light); decode µs/Mpix per format; Bistro ms; BC1/BC5 at equal memory | RD curves, rounding table, timing bars, crops |
| 6 Lessons | scale selection fails, QAT oscillation, what we'd change | — |
| 7 Conclusion | + per-member contributions (course rule) | — |

#### Open

- [ ] Literature check: does Thread-Efficient Decoding for NTC (2026) or the NTC SDK already decode FP4 latents with block-scaled MMA?
- [ ] Decoder for one material by ~11/25; Bistro wiring by ~11/29; timing + paper from 11/30

### 2026-11-21 · Decoder v1 and the FP4 MMA mapping

> First CUDA decoder matches PyTorch; blending latents before the MLP blocks FP4-direct decode and biases STF, so the model moves to 4 raw neighbours = one FP4 MMA.

#### Before

```mermaid
flowchart LR
  LAT[("latent grid<br/>NVFP4")] --> FLT{"latent filter<br/>bilinear / 1 STF tap"}
  FLT --> DEQ["unpack<br/>FP4 → FP16"]
  DEQ --> DEC["MLP<br/>FP16 MMA"]
  DEC --> SH["shading"]
```

#### After

```mermaid
flowchart LR
  LAT[("latent grid<br/>NVFP4")] --> N4["4 neighbours<br/>raw codes + scales"]
  N4 --> DEC["layer 1: FP4 MMA<br/>K = 4 × 16"]
  DEC --> MLP["layers 2–3<br/>FP16 MMA"]
  MLP --> STF{"output STF<br/>one texel / frame"}
  STF --> SH["shading"]
```

#### Decisions

- **Contribution statement: "the four neighbouring latent texels map onto the four scale blocks of one FP4 MMA."** A 16-channel texel is one NVFP4 block; four of them are the K = 64 operand and four block scales of `m16n8k64` block-scaled MMA, so stored codes reach the Tensor Core unpacked.
- **Filter in output space, not latent space.** One random latent tap decoded and averaged over 64 frames stays 20.6 dB from the bilinear decode, because the MLP is nonlinear; averaging decoded colors is exact.
- **Rejected: latent-space STF as the FP4-direct path.** It was the plan in the 11-20 entry; measured bias rules it out.

#### Results

| metric | value |
|---|---|
| kernel vs PyTorch, same taps (max / mean abs err) | 1.3e-3 / 1.0e-4 |
| 1080p frame, one lookup per pixel, v1 FP16 MMA | 0.83–1.16 ms (GPUs 95 % busy) |
| speedup vs PyTorch fp16 | 36–45× |
| latent-STF average vs bilinear decode, 64 frames | 20.6 dB |
| NVFP4 latents, castle_brick_07, mid grid | 2.95 MB (5.6 bits/texel) |

#### Open

- [ ] concat4 quality vs bilinear; if it loses, try wider layer 1 or more channels in grid 1
- [ ] v2 kernel timing on an idle GPU; Bistro wiring

### 2026-11-21 · Paper drafted: milestone report and full skeleton

> Milestone report written from `results/`; `main.tex` has intro through results study. Timing, Bistro and BC baseline stay as red `\todo`.

#### Before

```mermaid
flowchart LR
  RES[("results/")] --> BR["paper-brief.md"]
  BR --> PAP["paper/<br/>empty skeleton"]
```

#### After

```mermaid
flowchart LR
  RES[("results/")] --> BR["paper-brief.md"]
  GPU["GPU session"] --> QA["paper-agent-qa.md"]
  BR --> PAP["paper/<br/>milestone + main draft"]
  QA --> PAP
  FIG["TikZ diagrams<br/>mapping, decoder"] --> PAP
  PAP --> MS["milestone.pdf<br/>2 pages + refs"]
  PAP --> MAIN["main.pdf<br/>4 pages + refs"]
```

#### Decisions

- **Title now leads with C1: "Decoding FP4 Neural Textures Directly on Block-Scaled Tensor Cores".** The old title named shading-aware quantization, which the results demoted to a baseline.
- **Every number is recomputed from the CSVs and commented with its file; anything unmeasured is a red `\todo`.** Shading-loss gains use the `shade4` runs (fp32 −23.1 %, MXFP4 −15.4 %).
- **Diagrams are TikZ (black outlines, Helvetica), not images.** They stay editable in Overleaf and match the attached figure style.

#### Results

| metric | value |
|---|---|
| milestone.pdf | 2 pages + references |
| main.pdf | 4 pages + references |
| open `\todo` in main.tex | concat4 quality, v2 timing, Bistro, BC baseline, final rounding, teaser |

#### Open

- [ ] Push paper commit 61f56d6 to Overleaf after a team read
- [ ] Webpage, slides, video URLs in milestone
- [x] `results/README.md` step 2 corrected to −8.8 to −32.5 % FLIP (matches the CSV)
- [ ] Verify bib entries: Weinreich 2024, Fujieda & Harada 2024 title, Bistro, PTX ISA

### 2026-11-22 · Decoder v2: FP4-direct timed and profiled

> The FP4-direct kernel runs native block-scaled FP4 MMA and is exact; it is 1.21x faster than an equally fused FP16 kernel because decode becomes fetch-latency-bound.

#### Before

```mermaid
flowchart LR
  N4["4 neighbours<br/>raw codes + scales"] --> DEQ["unpack<br/>e2m1x2 → FP16"]
  DEQ --> DEC["layer 1<br/>9 × FP16 MMA"]
  DEC --> MLP["layers 2–3<br/>FP16 MMA"]
```

#### After

```mermaid
flowchart LR
  N4["4 neighbours<br/>raw codes + scales"] --> DEC["layer 1<br/>2 × FP4 OMMA.SF"]
  DEC --> MLP["layers 2–3<br/>FP16 MMA"]
  N4 -. "fetch latency<br/>now the limit" .-> DEC
```

#### Decisions

- **Report 1.21x over our own fused FP16 kernel as the FP4 result.** Both kernels are fused and identical except layer 1; SASS shows 16 `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` in the FP4 path.
- **Report the 18.6x over compiled fp16 PyTorch as fusion, not FP4.** The eager-PyTorch 85x compares against an unfused framework and would mislead.
- **Rejected: a naive unpack as the baseline.** It made FP4 look 8.8x faster; the hardware `cvt.rn.f16x2.e2m1x2` conversion removes almost all of that.

#### Results

| metric | value |
|---|---|
| FP4-direct vs FP16-unpack, best setting each, 3 tilings | 1.18–1.21x (0.22–0.24 vs 0.27–0.28 ms) |
| math-pipe stalls / memory stalls per instruction, FP16 → FP4 | 3.04 → 1.34 / 1.20 → 2.29 |
| best PyTorch (compiled fp16) | 4.22 ms (FP4-direct 18.6x faster) |
| kernel vs PyTorch fp32 reference, trained model (max abs err) | 2.8e-3 |
| achieved occupancy (register-limited) | ≈ 40 % |

#### Open

- [ ] Overlap the next tile's latent fetches with the current MMAs; fewer registers
- [ ] MXFP4 latents + FP8 weights to recover quality lost to NVFP4 weights

### 2026-11-22 · Paper restructured: problem → contribution → techniques

> Abstract, intro and milestone now state the problem, FP4-direct decoding as the answer, and its three techniques; v2 timing and 48-model rounding are in; diagrams use the slide palette.

#### Before

```mermaid
flowchart LR
  P1["intro<br/>drawbacks, then study"] --> PAP["paper/<br/>main + milestone"]
  RES[("results/<br/>v1, interim rounding")] --> PAP
  FIG["diagrams<br/>black outlines"] --> PAP
```

#### After

```mermaid
flowchart LR
  P1["intro<br/>problem → FP4-direct →<br/>layout, filter, rounding"] --> PAP["paper/<br/>main + milestone"]
  RES[("results/<br/>v2 timing, 48-model rounding")] --> PAP
  FIG["diagrams<br/>pptx palette + callouts"] --> PAP
  TR["training diagram"] --> PAP
```

#### Decisions

- **One story: rendering-aware rounding is a technique of FP4-direct decoding, not a separate result.** The decoder uses codes as stored, so rounding is where quality is decided.
- **Headline speed is 1.21× over our own fused FP16 kernel; 18.6× over compiled PyTorch is credited to fusion.** Matches the GPU session's guidance.
- **4-texel model cost is +2.4 % FLIP (computed from `concat4-pilot/results.json`), not +2.3 %.**

#### Results

| metric | value |
|---|---|
| main.pdf | 6 pages incl. references |
| milestone.pdf | 3 pages incl. references |
| open `\todo` in main.tex | Bistro, BC baseline, rounding on FP4-ready model, optimizer details, teaser, related-work 2026 |

#### Open

- [ ] Push paper commit efa1fc3 to Overleaf
- [ ] Milestone links (webpage, slides, video) before 23:59 PT tonight

### 2026-11-22 · Two-term FP4 weights recover FP4-direct quality

> NVFP4 layer-1 weights cost +10.8 % FLIP. Storing them as two NVFP4 terms (W ≈ q(W) + q(W − q(W))) brings it to +1.5 % and stays FP4-direct, at a smaller speedup.

#### Before
```mermaid
flowchart LR
  L["FP4 latents<br/>4 texels = K 64"] --> M1["FP4 MMA<br/>per grid"]
  W["W1 NVFP4"] --> M1
  M1 --> H["hidden 64"]
```

#### After
```mermaid
flowchart LR
  L["FP4 latents<br/>4 texels = K 64"] --> M1["FP4 MMA<br/>per grid"]
  L --> M2["FP4 MMA<br/>residual term"]
  W["W1 term 1 NVFP4"] --> M1
  W2["W1 term 2 NVFP4"] --> M2
  M1 --> H["hidden 64"]
  M2 --> H
```

#### Decisions
- **Two FP4 terms for layer-1 weights.** Keeps the exact 4-texel = 4-scale-block mapping; quality within seed noise of the unquantized-weight model.
- **Store B scales once per quad in shared memory (4 KB → 1 KB per term).** Two-term weights overflowed shared memory at 4 blocks/SM (active warps 55 → 39 %); the fix restores 4 blocks. Prefetching the next tile's latents gave no gain (kept, off by default: `-DPREFETCH=1`).
- **Rejected: FP4 latents × FP8 weights (m16n8k32 mxf8f6f4).** One scale per 2 texels breaks the mapping for straddling neighbour pairs, and quality is worse (+7.0 %).

#### Results
| layer-1 weights (castle_brick_07, 2 seeds) | FLIP vs bilinear | 1080p decode vs FP16-unpack |
|---|---|---|
| NVFP4 (one term) | +10.8 % | 1.22–1.26x |
| two-term NVFP4 | +1.5 % | 1.10x (1.07x before the B-scale smem fix) |
| MXFP8 (needs FP4×FP8 MMA) | +7.0 % | 1.18x (timing only) |
| unquantized (no FP4 MMA) | +2.5 % | — |

#### Open
- [ ] Next: speed up two-term FP4 (remaining gap = 16 extra FP4 MMAs + weight smem reads per tile). Try (1) layer 2 as FP8 MMA (40 of ~64 MMA-equivalents per tile are FP16 layers 2-3; needs a QAT check), (2) second weight term on one grid only (needs a quality check)
- [x] Bistro refit with `configs/bistro-v2x2.yaml` done (Loren, 2026-11-22, CUDA kernel, one view, one seed): scene FLIP on neural pixels +44 % (one-term) and +27 % (two-term) vs the bilinear model; the earlier +38 % came from a FLIP error-map bug (see `docs/renderer-spec.md` section 11). Two-term helps but does not close the gap; part of it is under-training (painted wood at 40000 steps: +44 % to +25 %)

### 2026-12-05 · Bilinear weights ride in the FP4 block scales

> Multiplying each texel's block scale by its bilinear weight lets the FP4 MMA blend the 4 neighbours for free. FLIP −23 % vs the bilinear model (6 materials), at FP4-direct speed.

#### Before
```mermaid
flowchart LR
  L["4 texels<br/>FP4 codes"] --> M1["FP4 MMA"]
  S["texel scales"] --> M1
  F["fractions"] --> PE["PE tile"]
  M1 --> H["hidden 64"]
  PE --> H
```

#### After
```mermaid
flowchart LR
  L["4 texels<br/>FP4 codes"] --> M1["FP4 MMA"]
  S["texel scales"] --> X{{"scale x bilinear weight<br/>round to E4M3"}}
  F["fractions"] --> X
  X --> M1
  F --> PE["PE tile"]
  M1 --> H["hidden 64"]
  PE --> H
```

#### Decisions
- **bilerp4 replaces concat4 as the FP4-direct model.** The A scale is per pixel row and per texel, so the bilinear weight costs a multiply and an E4M3 rounding per scale byte; with tied weights it is exactly the bilinear model.
- **The gain is architectural, not a cheaper 4-bit cost.** bilerp4 also improves fp16 latents by −26 %; the 4-bit cost against its own fp16 version (+52 %) matches bilinear's (+45 %). FP4-direct gets it for free.
- **Rendering-aware rounding works on FP4-direct models** (castle, 2 seeds: one-part −12.5 %, two-part −7.3 %), but rounded concat4 still trails rounded bilinear (+6.3 %, +3.3 %); bilerp4 is what closes the gap.

#### Results
| castle_brick_07 unless noted | FLIP | vs bilinear |
|---|---|---|
| bilinear | 0.0559 | — |
| concat4, one-part NVFP4 W1 | 0.0619 | +10.8 % |
| bilerp4, one-part NVFP4 W1 (2 seeds) | 0.0430 | −23 % |
| bilerp4, 6 materials, seed 0 | — | −16 to −35 % (mean −23 %) |
| E4M3 rounding of scale × weight (vs exact, seed 0) | 0.04299 vs 0.04232 | +1.6 % cost |
| vs fp16 latents, 6 materials (20 bpt) | bilerp4 NVFP4 vs fp16 bilinear +11 %; vs fp16 bilerp4 +52 % | bilinear NVFP4 vs fp16 bilinear +45 % |

#### Open
- [ ] Bistro refit with `configs/bistro-bilerp4.yaml` (Loren has the data)
- [ ] Idle-GPU timing of bilerp4 (busy-GPU interleaved: ~3 % slower than concat4 FP4, 1.16x over bilerp4 FP16-unpack)
- [ ] Rendering-aware rounding on bilerp4 models (the tool drops the E4M3 rounding after hardening; fix first)

### 2026-12-05 · Final study; keep one decoder per material

> Every format × 6 materials, BC baseline, decoders for all formats, per-pixel filtering, INT8 and shared decoders. Decision: one decoder per material (shared costs +37 % FLIP for 0.04 bpt).

#### Before
```mermaid
flowchart LR
  LAT[("latents<br/>NVFP4")] --> DEC["decoder v2<br/>FP4-direct"]
  W[("MLP<br/>per material")] --> DEC
```

#### After
```mermaid
flowchart LR
  LAT[("latents<br/>any format")] --> SEL{"format"}
  SEL -- "NVFP4" --> DEC["decoder v2<br/>FP4-direct"]
  SEL -- "MX / int / fp16" --> UNP["unpack decoder"]
  FP["pixel footprint"] --> DEC
  W[("MLP<br/>per material")] --> DEC
  W --> UNP
```

#### Decisions
- **One decoder per material.** A shared 64-wide MLP for 6 materials costs +37 % FLIP (+18 to +92 %) and saves only 0.04 bits per texel.
- **Paper compares only D (NVFP4 bilerp4, FP4-direct) with A (fp16 bilinear).** D: +11 % FLIP at 3.5x less memory; BC at equal memory: +111 %.
- **INT8 layers 2-3 kept as a negative result.** Exact, but slower: requantization ALU work outweighs the halved MMAs (kernel not Tensor-bound).

#### Results
| 6 materials, mean FLIP | bits per texel | FLIP | vs A |
|---|---|---|---|
| A: fp16 bilinear | 20.0 | 0.0358 | — |
| D: NVFP4 bilerp4, FP4-direct | 5.7 | 0.0399 | +11 % |
| BC1+BC5+BC1, equal memory | 5.7 | 0.0761 | +111 % |
| BC, full resolution | 16.0 | 0.0351 | −2 % |

#### Open
- [ ] Idle-GPU decode time per format (`tools/bench_formats.py`)
- [ ] Bistro: all visible materials, real-time render, split-screen demo (teammate)

### 2026-12-05 · Real-time viewer and a decoder plugin for every format (Loren)

> `build_source` picks the decoder for every fitted Bistro material (v2 FP4-direct / FP16 / INT8 layers, or the unpack path for 7 latent formats). The real-time path decodes only each material's pixels: ~0.5 ms for 14 materials at 1080p. A tornado server streams split-screen frames to a browser over an SSH tunnel.

#### Before
```mermaid
flowchart LR
  GB["G-buffer"] --> SRC["neural_source<br/>v1 / v2 only"]
  SRC --> FULL["full-frame decode<br/>per material"]
  FULL --> PNG["PNG / MP4<br/>offline"]
```

#### After
```mermaid
flowchart LR
  GB["G-buffer<br/>(once per frame)"] --> BS{"build_source<br/>kind"}
  BS -- "neural-v2*" --> V2["decoder v2"]
  BS -- "neural-&lt;fmt&gt;" --> FMT["unpack decoder"]
  BS -- "original*" --> AT["atlas"]
  V2 --> BIN["per-material pixels<br/>(real-time path)"]
  FMT --> BIN
  BIN --> VIEW["viewer: JPEG over WebSocket<br/>split-screen, HUD"]
```

#### Decisions
- **Real-time path decodes only each material's pixels** (seeds from the batch index, material id mixed into the frame). The seed-matched full-frame path stays as `exact_seeds=True` (bit-identical to `MixedSourceV2`) and is the default for `render_bistro`, `bistro_compare` and the demo tools.
- **Other formats on Bistro are requantized previews** until per-format Bistro fits exist: the NVFP4 fit's latents quantized to the format, labelled in the HUD; no quality numbers from them.
- **Viewer streams from the GPU machine** (no display there): one render thread, latest frame wins, token-protected WebSocket on 127.0.0.1.

#### Results
| BistroInterior/entrance, 1920x1080, busy GPU (other jobs at ~95 %) | ms |
|---|---|
| decode, 14 materials, real-time path (neural-v2 / mxfp8 / int8) | 0.49 / 0.50 / 0.47 |
| decode, 14 materials, full-frame path (neural-v2) | ~3.0 |
| texture stage: original (stf) / neural-v2 | 3.78 / 4.55 |
| whole frame incl. TAA: original (stf) / neural-v2 (other jobs at ~33 %) | 14.8 / 17.6 |
| viewer at 720p, split-screen, TAA: stream fps | 27–40 (JPEG encode 8–14 ms is the largest stage) |

#### Open
- [ ] Idle-GPU frame time at 1080p (`tools/bench_frame.py`); the busy-GPU stage times above the decode row are contention noise
- [ ] Per-format Bistro fits so `neural-<fmt>` serves trained models instead of requantized previews
- [ ] Per-pixel resolution selection (neural mips). Not the decoder's footprint jitter: with camera jitter + TAA it would blur twice (`docs/renderer-spec.md` D4)
