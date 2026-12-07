# Real-time viewer

The viewer streams the deferred renderer (`sixteen.render`) from this headless GPU box to a browser. The server
renders the frames and sends them as JPEG over a WebSocket. The browser sends back the camera pose and the settings.

## Start

    pixi run python tools/viewer/server.py --port 8765 --fit out/bistro-v2 --size 1280x720 --scene BistroInterior

At startup the server prints two things:

- the SSH tunnel command to run on your own machine;
- the URL to open, which includes a random access token (`?t=...`).

The server listens on 127.0.0.1 only. Other users of this machine can reach that port, so the WebSocket needs the
token. To pin one, pass `--token SECRET`; `--token ''` turns the check off.

    ssh -N -L 8765:localhost:8765 <user>@<this-host>      # on your machine
    http://localhost:8765/?t=<token>                       # in your browser

Other options:

- `--gpu N` picks the CUDA device. `CUDA_VISIBLE_DEVICES` also works.
- `--quality` sets the JPEG quality (default 80). A slider in the page changes it too.
- `--scale` sets the stream scale (1, 0.75 or 0.5; also in the page).
- `--inflight N` sets how many frames a client may have outstanding: 1, 2, or 0 for automatic (the default). See
  [Latency](#latency).
- `--split-margin F` sets how far past the divider each side is sent while the camera moves (default 0.15 of the
  width; 1 always sends both full sides).
- `--flip cpu` forces the CPU FLIP worker even when `sixteen.flip_torch` imports.
- `--left` / `--right` set the initial sources.
- `--cache` sets how many built sources stay on the GPU (LRU, default 4).
- `--reference` / `--every` set the scoreboard's initial reference source (default `original-stf`) and FLIP
  cadence (default every 4th frame). Both are also in the page. See [Scoreboard](#scoreboard).

Stop the server with Ctrl-C. It renders only while a browser tab is connected. When nothing changes it renders 64
more frames, enough for TAA to converge, then idles.

The page also works with a server started from an older checkout, using that server's protocol. Restart the server
to get the features below. A tab that was opened on an older server needs a reload once the server is restarted.

## Controls

| input | action |
|---|---|
| W A S D | move (along the view direction / sideways) |
| Q / E | down / up |
| Shift | 4x faster; the *Speed* slider sets the base speed |
| drag on the image | look around |
| *Mouse look* button or L | pointer lock; Esc releases it |
| R / *Reset camera* | jump back to the selected preset |
| *Camera* dropdown | camera presets from `tools/render_bistro.py` `CAMERAS` |
| H | toggle the HUD |
| P | toggle the control panel |
| M | open / close the scoreboard (also *Scoreboard* in the panel) |

The control panel has these settings:

- **View.**
  - *Split*: the left source fills the image left of the divider and the right source fills the rest. Drag the
    white handle to move the divider. The browser composites the two sides, so the divider follows the mouse
    without waiting for the server.
  - *Left only* / *Right only*: one source.
  - *FLIP map*: the per-pixel FLIP error between the left source (reference) and the right source (test), coloured
    with magma from 0 to the *FLIP colour max* (0.25, 0.5 or 1). Both sides come from the same raster and are
    TAA-resolved and tone-mapped first, as on screen. A colour bar with the frame's mean FLIP is shown in the
    bottom right corner of the image, and the mean is also in the HUD. Sky pixels are identical on both sides,
    so they are black. The map is computed on the GPU with `sixteen.flip_torch` (about 1.4 ms at 720p). If that
    module does not import, a `flip_evaluator` worker process computes it on the CPU instead, at about 2 maps per
    second. It has to be a separate process because `flip_evaluator` holds the GIL for its whole run (about
    0.5 s at 720p).
- **Sources.** *Left* and *Right* list every kind in `sixteen.render.decoders.SOURCE_KINDS`.
- **TAA.** Each side keeps its own history. The history resets when that side's source changes, when that side
  was not rendered in the previous frame, on resize, on a camera jump, and when TAA is switched back on.
- **Freeze.** Stops the jitter and frame sequence, so TAA stops accumulating and frames are rendered only when
  something changes.
- **Ambient** (default 0.3, as in the demos), **output size** (720p / 1080p), **stream scale** and **JPEG quality**.
  At a stream scale below 1 the server renders at the output size, downscales on the GPU, and the browser scales
  the image back up. This is for slow links. It blurs the image, so don't use it to judge texture quality.

Building a source the first time loads checkpoints and texture atlases. That takes seconds, up to about a minute
for the first atlas. Rendering pauses meanwhile and the page shows "loading <kind>...". Built sources are cached.

A kind that cannot be built shows its error at the bottom of the page and its dropdown reverts. Examples are
`neural-v1` on `out/bistro-v2`, which needs bilinear fits, and `neural-v2-int8mlp` without `mlp_int8` fits.

## How a frame gets to the browser

1. **Render thread.** It takes a snapshot of the state and renders the frame with
   `sixteen.render.realtime.RealtimeRenderer`. The raster runs once on its own stream. Each side the view needs
   is then one CUDA-graph replay (texture, shading, TAA, tone map, 8-bit display image), and there are about 2
   host syncs per frame. Each side keeps one `RealtimeTAA`, which is reset rather than replaced. A source without
   `sample_dense` (`neural-v1`, exact seeds) makes the whole frame use `Renderer.render` and `TAA.resolve`
   instead. `--no-realtime` forces that path. The thread then starts an async copy of the images into pinned
   host memory. Stage times come from CUDA events, so it does not wait for the GPU after each stage. Then it
   starts the next frame. The first frame of a new source pair or a new size captures a graph (a one-off hitch
   of about 13 to 160 ms), and the HUD says "capturing graphs" for that frame.
2. **Encoder thread.** It waits for the copy's event and JPEG-encodes the parts on two threads. The encoder is
   libturbojpeg through ctypes (`fastjpeg.py`), or PIL if that library does not load. Both release the GIL while
   encoding. The finished message goes to the IOLoop.
3. **IOLoop.** It sends one binary WebSocket message per frame:
   `u32 header length | header JSON | JPEG parts`. The header lists the parts with their offsets, sizes and
   first column.

The pipeline keeps no stale frames. The render thread starts a frame only while some client has room for it,
counting frames in the pipeline plus unacked frames against `--inflight`. A frame that is waiting to be encoded is
replaced by a newer one, and so is a frame held back for a client with no free slot. Input is merged into the
state as it arrives and never waits for the frame in progress. The page sends at most one state message per
animation frame.

**Split view.** Both sides go to the browser. While the camera moves, the server sends each side only up to
`--split-margin` past the divider. That is about 1.3 times the bytes of one image. The browser keeps the older
pixels outside the crop. If you drag the divider past the margin, the browser shows that region from an earlier
frame until the next frame arrives. The server sends both sides in full on the last frame before it idles (TAA
settled), with Freeze on, and after a source change, view change or camera jump. After a full frame, moving the
divider needs no new frame at all.

## Latency

The HUD shows two latency numbers. **input->frame** runs from the newest input that a frame includes until the
browser draws that frame. **oldest input** runs from the first input that frame shows for the first time; this is
the worst case. Every state message carries a sequence number and a timestamp. The server echoes the values of
the newest input from that connection that the frame's state snapshot includes.

`--inflight 1` gives the lowest latency when the network round trip is short compared with a frame. Over a slow
tunnel, 2 lets the next frame render while the previous one is still in the network. The default, 0, picks per
client. The server measures the time from sending a frame to its ack and uses 1 while that is below 0.3 of the
snapshot-to-send time, else 2. The HUD shows the current choice. Measure on your own link with
`bench_latency.py`:

    pixi run python tools/viewer/bench_latency.py --port 8765 --token <token> --seconds 10 [--rtt 40 --mbps 50]

It moves the camera at 60 Hz and reports fps, Mbit/s, KiB per frame, and the p50 and p95 of both latency numbers.
`--rtt` and `--mbps` emulate a tunnel on top of the real connection. It also speaks the old protocol, so you can
compare two servers.

## HUD

The HUD shows these numbers:

- **Frame.** The output size, the stream size if it differs, the frame index and the view. "settled, idle" means
  nothing changed for 64 frames and rendering has stopped.
- **stream fps, Mbit/s, KiB/frame.** Frames the browser drew in the last second, and the bytes received.
- **input->frame, oldest input, rtt.** See [Latency](#latency). `rtt` is the WebSocket ping round trip: network
  and tunnel only.
- **GPU ms (events).** GPU timeline time between CUDA events at the stage boundaries. No synchronization is added.
  The heading says which render path made the frame.
  - `side (graph)`: realtime path, the whole per-side graph replay (texture, shading, TAA, uint8). With graphs
    the decoders report no separate decode time.
  - `gbuffer`: realtime path, the G-buffer interpolation after the raster.
  - `texture`, `shade`: `Renderer.render` path, the source's `sample()` (decode included) and the GGX shading,
    per side, from `timing="events"`. A renderer without that API reports only their sum, `tex+shade`.
  - `(decode)`: the CUDA time of the decoder launches inside `texture`.
  - `taa`: `Renderer.render` path, the reprojection and blend, per side.
  - `raster`: the G-buffer, rasterized once per frame and shared by both sides.
  - `convert`, `copy`, `flip`: tone map and 8-bit conversion, the copy to pinned memory, and the GPU FLIP map.
  - `total`: from the first event to the last, with the frame-rate bound it implies.
- **CPU ms.**
  - `submit`: render thread wall time per frame. It includes the host syncs that remain in the renderer: about 2
    on the realtime path; `bool(valid.any())` and one `nonzero()` per side on the `Renderer.render` path.
  - `wait`: the encoder waiting for the copy.
  - `encode`: the JPEG encode of all parts, on two threads.
  - `snapshot->send`: from the state snapshot until the message is ready to send.
  - `FLIP worker`: the CPU FLIP worker time, when it is in use.
  - The size of each part.
- **FLIP.** The mean FLIP of the frame, the colour max and the backend.
- **scoreboard.** With the scoreboard open: whether a hidden reference side is rendered and its ms, and the FLIP
  cadence and its ms. See [Scoreboard](#scoreboard).
- **Memory.** For neural sources, the neural MiB against the BC MiB (top mip level) of the fitted materials, from
  `info["bytes"]`. When some materials' latents were requantized from the NVFP4 fit instead of trained for that
  format, the HUD says "requantized preview". It is not a quality number for that format.
- **GPU.** The GPU name and utilization from `nvidia-smi`, polled every 5 s while a client is connected.

Missing stage numbers show as "-".

### Busy-GPU caveat

The two GPUs on this machine are shared, and other jobs usually keep them at about 95% utilization. Every ms in the
HUD then includes time spent waiting for those jobs, and the numbers jump from frame to frame. The HUD flags
utilization of 80% or more. Use the HUD to compare sources side by side live. For real timings, use the benchmark
tools (`tools/bench_*.py`).

## Scoreboard

Press M (or tick *Scoreboard* in the panel) to open a table that compares every source kind used in this session.
Rows are sorted with the most recently shown first. The NVFP4 baseline row (`neural-v2`) is always there, and the
*Δ nvfp4* columns compare each row against it. Deltas are green when better (smaller), red when worse, and grey
when within 2%. *Export JSON* downloads the table, including the settings it was measured with. *Reset stats*
clears the accuracy and speed numbers; memory stays. The *–* button hides the table, but measuring continues
until the scoreboard is closed. Accuracy is measured only while the scoreboard is open. The speed columns come from
the timing events every frame already records, so they also cover the time before it was opened.

In the source column, `[L]` / `[R]` mark the sides a source is on now. The badges mean:

- **nvfp4 baseline**: the `neural-v2` row.
- **reference**: the reference source; "(hidden side)" means it is being rendered as an extra side.
- **requantized preview**: some of that format's materials have no checkpoint trained for the format. Their
  NVFP4-trained latents are requantized to it instead (`info["requantized"]`). **The accuracy of such a row is NOT
  the accuracy of that format's own trained model.** With `out/bistro-v2` every `neural-<fmt>` row is a preview,
  because only NVFP4 fits exist there. Memory is still that format's real storage.

### Memory (fitted materials)

- **MiB**: the latents and MLP of the fitted materials as stored (`info["bytes"]["neural"]`; see
  `sixteen.render.decoders`). If `neural-v2` was never built, the baseline row's bytes come from the NVFP4 fit
  checkpoints (`NeuralTexture.storage_bits`, the same numbers, read on the CPU in about 0.6 s when the scoreboard
  first opens).
- **vs BC**: neural bytes as a share of the top mip level of the shipped BC files of the same materials
  (`info["bytes"]["bc_top"]`).
- **Δ nvfp4**: MiB minus the baseline's, with the ratio in brackets.
- `original` / `original-stf` have no neural bytes, so they show "-".

### Accuracy: FLIP vs the reference

- **What is compared.** The side's TAA-resolved 8-bit display image is compared with the reference source's image
  of the same raster, jitter and TAA settings. The metric is LDR FLIP from `sixteen.flip_torch`, computed on the
  GPU.
- **Reference.** Picked in the scoreboard header. The default `original-stf` is the fair one: it uses the same
  stochastic single-tap lookup and the same TAA as the neural decoders. `original` (trilinear) is smoother than
  any stochastic source, so it adds the stochastic-filtering noise to every neural row.
- **Pixels.**
  - *fit*: pixels of the source's fitted (neural) materials only. The mask comes from the G-buffer material ids
    and the source's `info["per_material"]` scene indices. Sources without fits use the fit directory's fitted
    materials, so every row is measured on the same pixels.
  - *all*: every pixel of the frame. Sky and unfitted materials match the reference, except within a few pixels of
    the fitted materials, where FLIP's filters and TAA spread error across the border.
- **fit mean / all mean.** Running means over all measured frames, pixel-weighted (sum of FLIP over the sum of
  pixels). **fit last** is the newest measured frame. **fit px** is the share of the frame covered by fitted
  materials, and **n** is the number of measured frames.
- **Δ nvfp4.** The difference from the baseline's fit mean, with the ratio in brackets. Hover over *all mean* for
  the all-pixel delta. The deltas compare like with like only when both rows were measured over similar views.
  The running means cover every frame since the last reset, wherever the camera was.

Where the reference image comes from:

- **From the screen, at no extra cost.** This happens when the other side shows the reference kind: split with the
  reference on the other side, or the FLIP view with the reference on the left. The FLIP view's own map is reused,
  so it is measured every frame.
- **From a hidden extra side otherwise.** The reference is rendered as one more side with its own TAA history. The
  HUD shows "+1 hidden side" and its ms.
  - With TAA on, the hidden side renders **every frame**, and its history is reset together with the measured
    side's. Its history then covers the same frames and jitter offsets. *FLIP every N frames* (default 4) thins
    only the FLIP itself.
  - Why not render the reference only every Nth frame? Every 4th Halton jitter offset falls in the same quarter
    of the pixel. A reference accumulated that way differs from a properly accumulated one by FLIP 0.019 to 0.022
    on the fitted pixels of the first two camera presets with a still camera. That is more than neural-v2's own
    error (0.016 to 0.020), and it inflated neural-v2's number by about 45%. N = 2 is just as bad.
  - With TAA off there is no history, and the hidden side renders only on measured frames.
- Frames are measured only once both images' TAA histories are at least 32 frames old. After a camera jump or a
  source switch the first 32 frames are skipped.
- A source shown next to the reference in split view is measured. The reference itself is not measured there.
- In a single view, the reference kind is measured against its hidden copy. That is 0 with TAA on, because the
  copy follows it frame for frame. It checks the pipeline.
- The hidden side needs the realtime render path. With `neural-v1` or `--no-realtime` only on-screen pairs are
  measured.

How to read the numbers:

- The neural decoders' real-time seeds differ from `original-stf`'s screen-index seeds, so part of a neural row's
  FLIP is independent stochastic noise that TAA did not remove. The part is small. `neural-ref` decodes the same
  fits through the atlas STF path, with `original-stf`'s own seeds. With a still camera, its fit FLIP was 0.0152 and
  0.0190 on the first two camera presets, against neural-v2's 0.0161 and 0.0204. Absolute numbers are therefore a
  little higher than seed-matched ones (`tools/bistro_compare.py`).
- Requantized previews are not the per-format-trained models (see the badge above).

### Speed

Speeds are medians over the last 60 frames that showed the source.

- **side ms**: GPU ms of the source's side, from CUDA events around its graph replay (texture and decode,
  shading, TAA, uint8). The hidden reference side's frames count for the reference row; the tooltip says how many.
- **decode**: the decoders' own ms. The `Renderer.render` path reports it; with CUDA graphs (the realtime path)
  it does not exist, so it shows "-".
- **frame ms**: whole-frame GPU ms, from raster to copy, with all sides on screen. The scoreboard's own work is
  queued after the copy, so it is mostly not included. The previous frame's hidden side and FLIP can still delay
  this frame's G-buffer pass on the same stream, mostly at every = 1. The HUD and the line above the table show
  the scoreboard's cost separately.
- **fps**: frames the server finished and handed to the clients per second while the source was on screen, idle
  gaps excluded. A frame held for a slow client and then replaced by a newer one still counts, so with several
  clients this follows the fastest one. The browser's own rate is *stream*.
- **stream**: frames this browser drew per second while the source was on screen, as the median of 1 s samples.
  This one does include the scoreboard's cost.
- **Δ nvfp4**: side ms minus the baseline's, with the ratio in brackets.

The cost of the scoreboard per frame:

- the hidden side, if one is needed (`original-stf` is about 0.2 ms at 720p on a busy GPU);
- one FLIP per measured pair on every Nth frame (about 1.4 ms at 720p unloaded, 2 to 6 ms with the GPU busy);
- a readback of 3 numbers per measured pair into pinned memory, with its own event after the FLIP.

No host synchronization is added. The render thread polls those events with `event.query()` and never waits on
them. It folds the numbers once they are done and sends them as a separate `scoreboard` message at most 4 times per
second.

## Smoke test

The smoke test needs no browser:

    pixi run python tools/viewer/server.py --port 18765 --token test &
    pixi run python tools/viewer/smoke_client.py --port 18765 --token test --out out/viewer-smoke

The smoke client connects like the browser and runs these steps:

1. With a token set, it connects with a wrong token and sends a state message. The connection must be refused
   before the upgrade and the state must not change.
2. It renders every source kind in the *Left only* view while moving the camera, and checks that each frame echoes
   this connection's input timestamp.
3. It checks the split view at 0.3 with `original | original-stf`, TAA off and Freeze on. It composites the two
   sides the way `viewer.js` does. Both sides must arrive in full. Left of the divider must match a single
   `original` frame, and right of it a single `original-stf` frame. A divider move must not cause a new frame.
4. It renders `original | <neural>` with TAA. While the camera moves, the sides must be cropped around the divider.
   Once TAA has settled, the last frame must carry both sides in full.
5. It checks the FLIP view. `original` against itself must give a black map with mean 0. `original-stf` against
   `neural-mxfp4` (or `original` against the neural source) must give a non-zero mean.
6. It checks stream scale 0.5, then switches to 1080p.
7. It sends invalid values (an unknown kind and view, NaN, wrong types). They must be rejected with an error
   message and the controls reverted.
8. A second client stops acking while frozen. The frame the server held back for it must arrive after its acks.
9. It renders a view with nothing but sky.
10. Scoreboard (run between steps 5 and 6). It opens the scoreboard with reference `original-stf` and cycles
    `neural-v2` → `neural-mxfp8` → `neural-int4` with the camera moving. It checks the following:
    - each frame used the hidden reference side and some frames were measured;
    - each row has finite memory, FLIP and speed numbers, parsed strictly (NaN is rejected, as in the browser);
    - the nvfp4 baseline row is present, and the deltas are computed;
    - the requantized badge matches the frame header;
    - unfitted pixels have much lower FLIP than fitted ones, which a mask flipped vertically would not give;
    - `original-stf` against itself (every frame) is exactly 0;
    - split and the FLIP view reuse the on-screen reference (no hidden side);
    - *Reset stats* clears accuracy but keeps memory.

    It saves the last scoreboard message as `scoreboard.json`. The invalid-values step also sends bad `reference`,
    `every` and `scoreboard` values.

It saves the composited frames and `smoke.json` into `--out` and prints per-source fps and stage ms. A kind that
fails to build is listed as unavailable. The exit code is non-zero on any of these: timeouts, disconnects,
unexpected errors, bad frames, or no source rendering at all.
