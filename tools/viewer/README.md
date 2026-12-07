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

It saves the composited frames and `smoke.json` into `--out` and prints per-source fps and stage ms. A kind that
fails to build is listed as unavailable. The exit code is non-zero on any of these: timeouts, disconnects,
unexpected errors, bad frames, or no source rendering at all.
