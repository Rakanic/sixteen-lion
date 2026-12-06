// Sixteen Wide viewer client: sends camera pose and settings over a WebSocket, draws the JPEG frames it gets back.
//
// Protocol 2 (hello.proto >= 2): one binary message per frame, u32 LE header length | header JSON | JPEG parts.
// Split view gets both side images and composites them here at the divider, so dragging the divider is local.
// While the camera moves the server crops each side to divider +- a margin (part.x0 = first column); the layers
// keep older pixels outside the crop, so a fast drag past the margin shows them until the next frame.
// Older servers (no hello.proto): a JSON "frame" message, then one JPEG composited by the server.
"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("view");
const ctx2d = canvas.getContext("2d");
const token = new URLSearchParams(location.search).get("t") || "";

let ws = null;
let hello = null;
let state = {};            // last known server state (the parts we display)
let pose = null;           // {eye: [x, y, z], yaw, pitch}; owned by the client, sent to the server
let poseDirty = false;
let pending = {};          // settings changed since the last flush; sent at most once per animation frame
let seq = 0;
const sentAt = new Map();  // seq -> performance.now() when sent
let lastSeqSeen = 0;
let pendingStats = null;   // old servers: JSON stats that precede each binary frame
let lastDrawn = 0;
let frameW = 1280, frameH = 720;
const layers = {};         // protocol 2: part name -> offscreen canvas (stream size) holding the newest pixels
let shownView = "split";   // view of the newest drawn frame
let needDraw = false;
const keys = new Set();
const recv = [];           // [time, bytes] of frames drawn in the last second
let latNew = null, latOld = null, rtt = null, lastStats = null, gpu = null;
let statusTimer = null;

const v2 = () => !!(hello && hello.proto >= 2);
const isSplit = () => (v2() ? state.view === "split" : !!state.split);

// ---------------------------------------------------------------- connection

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws?t=${encodeURIComponent(token)}`);
  ws.binaryType = "blob";
  ws.onopen = () => { $("conn").textContent = "connected"; showStatus("connected", "ready", 1500); };
  const sock = ws;
  let retry = false;
  const lost = () => {  // browsers fire error then close; some clients only error: reconnect once either way
    if (retry || ws !== sock) return;
    retry = true;
    $("conn").textContent = "disconnected";
    showStatus("disconnected, retrying… (if this persists: is the server up, and is the ?t= token from its console in the URL?)", "error", 0);
    setTimeout(connect, 2000);
  };
  ws.onclose = lost;
  ws.onerror = lost;
  ws.onmessage = (ev) => (typeof ev.data === "string" ? onJson(JSON.parse(ev.data)) : v2() ? onFrame2(ev.data) : onFrameOld(ev.data));
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

// queue settings; tick() sends them (with the pose) in one message per animation frame
function sendState(partial) {
  Object.assign(pending, partial);
}

function flushState() {
  if (poseDirty && pose) { pending.pose = pose; poseDirty = false; }
  const keys = Object.keys(pending);
  if (!keys.length || !ws || ws.readyState !== WebSocket.OPEN) return;
  if (v2() && keys.length === 1 && keys[0] === "divider") {  // composited here, may never cause a frame: not an input
    send({ type: "state", state: pending });                  // to time (no seq / timestamp)
    pending = {};
    return;
  }
  seq += 1;
  const now = performance.now();
  sentAt.set(seq, now);
  send({ type: "state", state: Object.assign(pending, { seq, t: now }) });
  pending = {};
}

function onJson(msg) {
  switch (msg.type) {
    case "hello": initFromHello(msg); break;
    case "state": Object.assign(state, msg.state); syncControls(); break;
    case "status": showStatus(msg.text, msg.level, msg.level === "error" ? 10000 : msg.level === "ready" ? 2000 : 0); break;
    case "frame": pendingStats = msg; break;
    case "gpu": gpu = msg; break;
    case "pong": rtt = performance.now() - msg.t; break;
  }
}

function resizeCanvas(w, h) {
  if (w === frameW && h === frameH) return;
  frameW = w; frameH = h;
  canvas.width = w; canvas.height = h;
  layout();
}

// a drawn frame: stream fps, bandwidth and input->frame latency (st.seq: newest input of ours the frame includes)
function frameDrawn(st, bytes) {
  const now = performance.now();
  recv.push([now, bytes]);
  while (recv.length && recv[0][0] < now - 1000) recv.shift();
  lastStats = st;
  if (st.seq > lastSeqSeen) {
    const tNew = typeof st.t === "number" ? st.t : sentAt.get(st.seq);  // newest included input (best case)
    let tOld;                                                           // oldest input this frame shows first
    for (const [k, t] of sentAt) if (k > lastSeqSeen) { tOld = t; break; }
    const ema = (a, x) => (a === null ? x : 0.8 * a + 0.2 * x);
    if (tNew !== undefined) latNew = ema(latNew, now - tNew);
    if (tOld !== undefined) latOld = ema(latOld, now - tOld);
    for (const k of sentAt.keys()) if (k <= st.seq) sentAt.delete(k);
    lastSeqSeen = st.seq;
  }
  updateLabels(st);
}

// protocol 2: header + parts in one message
async function onFrame2(blob) {
  let h, got;
  try {
    const n = new DataView(await blob.slice(0, 4).arrayBuffer()).getUint32(0, true);
    h = JSON.parse(await blob.slice(4, 4 + n).text());
    const base = 4 + n;
    got = await Promise.all(h.parts.map((p) => createImageBitmap(blob.slice(base + p.off, base + p.off + p.len, "image/jpeg"))));
  } catch (e) {
    send({ type: "ack" });
    return;
  }
  if (h.id < lastDrawn) {  // out of order: drop, but free the slot
    for (const b of got) b.close();
    send({ type: "ack" });
    return;
  }
  lastDrawn = h.id;
  const [sw, sh] = h.stream || [h.W, h.H];
  h.parts.forEach((p, i) => {
    let L = layers[p.name];
    if (!L) { const c = document.createElement("canvas"); L = layers[p.name] = { c, ctx: c.getContext("2d") }; }
    if (L.c.width !== sw || L.c.height !== sh) { L.c.width = sw; L.c.height = sh; }  // (clears it)
    L.ctx.drawImage(got[i], p.x0 || 0, 0);
    got[i].close();
  });
  shownView = h.view;
  resizeCanvas(h.W, h.H);
  draw();
  send({ type: "ack" });
  frameDrawn(h, blob.size);
  layout();
}

// composite exactly like the server used to: left image, right image right of the divider, 2 px white line
function draw() {
  needDraw = false;
  const W = canvas.width, H = canvas.height;
  const img = (k) => layers[k] && layers[k].c;
  if (shownView === "split" && img("left") && img("right")) {
    const x = Math.round(Math.min(1, Math.max(0, state.divider ?? 0.5)) * W);
    ctx2d.drawImage(img("left"), 0, 0, W, H);
    if (x < W) {
      ctx2d.save();
      ctx2d.beginPath();
      ctx2d.rect(x, 0, W - x, H);
      ctx2d.clip();
      ctx2d.drawImage(img("right"), 0, 0, W, H);
      ctx2d.restore();
    }
    if (x > 0 && x < W) { ctx2d.fillStyle = "#fff"; ctx2d.fillRect(x - 1, 0, 2, H); }
  } else {
    const b = img(shownView);
    if (b) ctx2d.drawImage(b, 0, 0, W, H);
  }
}

// old servers: stats message, then one server-composited JPEG
function onFrameOld(blob) {
  const st = pendingStats;
  pendingStats = null;
  createImageBitmap(blob).then((bmp) => {
    if (st && st.id < lastDrawn) { bmp.close(); send({ type: "ack" }); return; }  // out of order: drop, but free the slot
    resizeCanvas(bmp.width, bmp.height);
    ctx2d.drawImage(bmp, 0, 0);
    bmp.close();
    send({ type: "ack" });
    if (st) { lastDrawn = st.id; frameDrawn(st, blob.size); }
  }, () => send({ type: "ack" }));
}

// ---------------------------------------------------------------- UI setup

function fillSelect(sel, values, labels) {
  sel.innerHTML = "";
  for (const v of values) sel.add(new Option(labels ? labels[v] || v : v, v));
}

function markUnavailable(sel, why) {
  // sources the server cannot build from its fit directory: greyed out, reason in the tooltip
  for (const o of sel.options) {
    if (why && why[o.value]) { o.disabled = true; o.title = why[o.value]; o.text = o.value + " (unavailable)"; }
  }
}

const VIEW_LABELS = { split: "Split", left: "Left only", right: "Right only", flip: "FLIP map (left vs right)" };

function initFromHello(msg) {
  hello = msg;
  state = msg.state;
  // protocol 2 echoes this connection's own seq; old servers echo the shared state's seq (outlives page reloads)
  seq = lastSeqSeen = v2() ? 0 : msg.state.seq || 0;
  lastDrawn = 0;                            // frame ids restart when the server restarts
  pendingStats = null;
  sentAt.clear();
  pending = {};
  fillSelect($("preset"), Object.keys(msg.cameras));
  fillSelect($("left"), msg.kinds);
  fillSelect($("right"), msg.kinds);
  markUnavailable($("left"), msg.unavailable);
  markUnavailable($("right"), msg.unavailable);
  fillSelect($("size"), msg.sizes);
  fillSelect($("viewmode"), v2() ? msg.views : ["split", "left"], VIEW_LABELS);
  fillSelect($("scale"), v2() ? msg.scales.map(String) : ["1"]);
  fillSelect($("flipmax"), v2() ? msg.flip_maxes.map(String) : ["0.5"]);
  $("scale").disabled = !v2();
  if (!pose) pose = msg.state.pose;  // keep our pose across reconnects
  else poseDirty = true;
  syncControls();
}

function syncControls() {
  $("preset").value = state.preset;
  $("left").value = state.left;
  $("right").value = state.right;
  $("viewmode").value = v2() ? state.view : state.split ? "split" : "left";
  if (v2()) {
    $("scale").value = String(state.scale);
    $("flipmax").value = String(state.flip_max);
  }
  $("taa").checked = state.taa;
  $("freeze").checked = state.freeze;
  $("ambient").value = state.ambient;
  $("ambient-v").textContent = Number(state.ambient).toFixed(2);
  $("size").value = state.size;
  $("quality").value = state.quality;
  $("quality-v").textContent = state.quality;
  syncEnabled();
  layout();
  needDraw = true;
}

function syncEnabled() {
  const view = v2() ? state.view : state.split ? "split" : "left";
  $("left").disabled = view === "right";
  $("right").disabled = view === "left";
  $("flipmax-row").style.display = view === "flip" ? "" : "none";
}

function bindControl(id, key, parse, onChange) {
  $(id).addEventListener("input", () => {
    const v = parse($(id));
    state[key] = v;
    sendState({ [key]: v });
    if (onChange) onChange(v);
    if ($(id).tagName === "SELECT") $(id).blur();  // so WASD goes back to the camera
  });
}

bindControl("left", "left", (e) => e.value);
bindControl("right", "right", (e) => e.value);
bindControl("taa", "taa", (e) => e.checked);
bindControl("freeze", "freeze", (e) => e.checked);
bindControl("ambient", "ambient", (e) => parseFloat(e.value), (v) => { $("ambient-v").textContent = v.toFixed(2); });
bindControl("size", "size", (e) => e.value);
bindControl("quality", "quality", (e) => parseInt(e.value, 10), (v) => { $("quality-v").textContent = v; });
bindControl("scale", "scale", (e) => parseFloat(e.value));
bindControl("flipmax", "flip_max", (e) => parseFloat(e.value));
$("viewmode").addEventListener("input", () => {
  const v = $("viewmode").value;
  if (v2()) { state.view = v; sendState({ view: v }); }
  else { state.split = v === "split"; sendState({ split: state.split }); }
  syncEnabled();
  layout();
  $("viewmode").blur();
});
$("speed").addEventListener("input", () => { $("speed-v").textContent = $("speed").value; });
$("hud-on").addEventListener("input", () => { $("hud").style.display = $("hud-on").checked ? "" : "none"; });

function teleport(name) {
  const c = hello.cameras[name];
  const d = c.target.map((t, i) => t - c.eye[i]);
  const n = Math.hypot(...d) || 1;
  pose = { eye: c.eye.slice(), yaw: Math.atan2(d[0], -d[2]), pitch: Math.asin(d[1] / n) };
  state.preset = name;
  state.teleport = (state.teleport || 0) + 1;
  sendState({ preset: name, pose, teleport: state.teleport });
  poseDirty = false;
}
$("preset").addEventListener("input", () => { teleport($("preset").value); $("preset").blur(); });
$("reset").addEventListener("click", () => teleport($("preset").value));
$("lock").addEventListener("click", () => canvas.requestPointerLock());

// ---------------------------------------------------------------- layout, labels, divider

function layout() {
  const s = Math.min(window.innerWidth / frameW, window.innerHeight / frameH);
  canvas.style.width = `${Math.floor(frameW * s)}px`;
  canvas.style.height = `${Math.floor(frameH * s)}px`;
  const r = canvas.getBoundingClientRect();
  const split = isSplit();
  const div = $("divider");
  div.style.display = split ? "block" : "none";
  div.style.top = `${r.top}px`;
  div.style.height = `${r.height}px`;
  div.style.left = `${r.left + (state.divider ?? 0.5) * r.width}px`;
  // bottom corners of the image (the panel and HUD cover the top corners); each label stays on its half
  const half = `${Math.max(120, (split ? r.width / 2 : r.width) - 24)}px`;
  const bottom = `${window.innerHeight - r.bottom + 8}px`;
  $("label-left").style.left = `${r.left + 8}px`;
  $("label-left").style.bottom = bottom;
  $("label-left").style.maxWidth = v2() && shownView === "flip" ? `${Math.max(120, r.width - 340)}px` : half;  // clear of the colour bar
  $("label-right").style.right = `${window.innerWidth - r.right + 8}px`;
  $("label-right").style.bottom = bottom;
  $("label-right").style.maxWidth = half;
  $("label-right").style.display = split ? "" : "none";
  const bar = $("flipbar");
  bar.style.display = v2() && shownView === "flip" ? "" : "none";
  bar.style.right = `${window.innerWidth - r.right + 8}px`;
  bar.style.bottom = bottom;
}
window.addEventListener("resize", layout);

const esc = (t) => String(t).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
function labelHtml(s) {
  if (!s) return "";
  return esc(s.label) + (s.requantized ? ' <span class="warn">(requantized preview)</span>' : "");
}

function updateLabels(st) {
  const src = st.sources || {};
  const view = st.view || (st.split ? "split" : "left");
  if (view === "flip") {
    $("label-left").innerHTML = `FLIP: ${labelHtml(src.left)} (reference) vs ${labelHtml(src.right)} (test)`;
    if (st.flip) {
      $("flipbar-max").textContent = st.flip.vmax;
      $("flipbar-mean").textContent = `mean ${st.flip.mean.toFixed(4)}`;
    }
  } else {
    $("label-left").innerHTML = labelHtml(view === "right" ? src.right : src.left);
  }
  $("label-right").innerHTML = labelHtml(src.right);
}

let draggingDivider = false;
$("divider").addEventListener("pointerdown", (e) => {
  draggingDivider = true;
  $("divider").setPointerCapture(e.pointerId);
  e.stopPropagation();
});
$("divider").addEventListener("pointermove", (e) => {
  if (!draggingDivider) return;
  const r = canvas.getBoundingClientRect();
  if (!(r.width > 0)) return;
  state.divider = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
  layout();
  if (v2()) needDraw = true;  // composited here at the next animation frame, without waiting for the server
  // protocol 2: the server re-centres its side crops on it (and renders nothing if it last sent full sides)
  sendState({ divider: state.divider });
});
$("divider").addEventListener("pointerup", () => { draggingDivider = false; });

// ---------------------------------------------------------------- camera input

const LOOK = 0.003;  // radians per pixel
function look(dx, dy) {
  if (!pose) return;
  pose.yaw += dx * LOOK;
  pose.pitch = Math.max(-1.5, Math.min(1.5, pose.pitch - dy * LOOK));
  poseDirty = true;
}

let dragging = false;
canvas.addEventListener("pointerdown", (e) => {
  if (document.pointerLockElement === canvas) return;
  dragging = true;
  canvas.setPointerCapture(e.pointerId);
  canvas.classList.add("dragging");
});
canvas.addEventListener("pointermove", (e) => {
  if (document.pointerLockElement === canvas) return;  // handled by mousemove below
  if (dragging) look(e.movementX, e.movementY);
});
canvas.addEventListener("pointerup", () => { dragging = false; canvas.classList.remove("dragging"); });
document.addEventListener("mousemove", (e) => {
  if (document.pointerLockElement === canvas) look(e.movementX, e.movementY);
});

const isTyping = (e) => ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) && e.target.type !== "checkbox" && e.target.type !== "range";
document.addEventListener("keydown", (e) => {
  if (isTyping(e) || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") e.target.blur();
  keys.add(e.code);
  if (e.code === "KeyR" && hello) teleport($("preset").value);
  if (e.code === "KeyH") { $("hud-on").checked = !$("hud-on").checked; $("hud-on").dispatchEvent(new Event("input")); }
  if (e.code === "KeyP") $("panel").style.display = $("panel").style.display === "none" ? "" : "none";
  if (e.code === "KeyL") canvas.requestPointerLock();
});
document.addEventListener("keyup", (e) => keys.delete(e.code));
window.addEventListener("blur", () => keys.clear());

let lastTick = performance.now();
function tick(now) {
  const dt = Math.min(0.1, (now - lastTick) / 1000);
  lastTick = now;
  if (pose) {
    const f = (keys.has("KeyW") ? 1 : 0) - (keys.has("KeyS") ? 1 : 0);
    const s = (keys.has("KeyD") ? 1 : 0) - (keys.has("KeyA") ? 1 : 0);
    const u = (keys.has("KeyE") ? 1 : 0) - (keys.has("KeyQ") ? 1 : 0);
    if (f || s || u) {
      const v = parseFloat($("speed").value) * (keys.has("ShiftLeft") || keys.has("ShiftRight") ? 4 : 1) * dt;
      const cy = Math.cos(pose.yaw), sy = Math.sin(pose.yaw), cp = Math.cos(pose.pitch), sp = Math.sin(pose.pitch);
      const fwd = [sy * cp, sp, -cy * cp], right = [cy, 0, sy];
      for (let i = 0; i < 3; i++) pose.eye[i] += v * (f * fwd[i] + s * right[i] + (i === 1 ? u : 0));
      poseDirty = true;
    }
  }
  flushState();  // all input of this animation frame in one message
  if (needDraw) draw();
  requestAnimationFrame(tick);
}

// ---------------------------------------------------------------- HUD and status

function showStatus(text, level, ms) {
  const el = $("status");
  el.textContent = text;
  el.className = level;
  clearTimeout(statusTimer);
  if (ms) statusTimer = setTimeout(() => { el.className = ""; }, ms);
}

const num = (x) => typeof x === "number" && isFinite(x);
const f1 = (x) => (num(x) ? x.toFixed(1).padStart(5) : "  -  ");
const ms0 = (x) => (num(x) ? `${x.toFixed(0)} ms` : "-");
const mib = (b) => (num(b) ? (b / 2 ** 20).toFixed(1) : "-");

function hudSources(lines, st, sides) {
  for (const s of sides) {
    const src = st.sources && st.sources[s];
    if (!src) continue;
    let line = `${s.padEnd(5)} ${src.kind}`;
    if (src.bc_bytes) line += `  neural ${mib(src.neural_bytes)} MiB vs BC ${mib(src.bc_bytes)} MiB`;
    lines.push(line);
    if (src.requantized) lines.push(`      <span class="warn">requantized preview (${src.requantized_n} materials)</span>`);
  }
}

function renderHud() {
  const st = lastStats;
  const lines = [];
  const bytes = recv.reduce((a, r) => a + r[1], 0);
  if (st && v2()) {
    const m = st.ms || {};
    const sides = ["left", "right"].filter((s) => st.sources && st.sources[s]);
    const stream = st.stream && (st.stream[0] !== st.W || st.stream[1] !== st.H) ? ` (stream ${st.stream[0]}x${st.stream[1]})` : "";
    lines.push(`${st.W}x${st.H}${stream}  frame ${st.frame}  ${st.view}${st.static >= 64 ? "  (settled, idle)" : ""}`);
    lines.push(`stream ${recv.length} fps  ${(bytes * 8 / 1e6).toFixed(1)} Mbit/s  ${(st.bytes / 1024).toFixed(0)} KiB/frame`);
    lines.push(`input->frame ${ms0(latNew)} (oldest input ${ms0(latOld)})  rtt ${ms0(rtt)}`);
    lines.push(`divider: composited here (no round trip)  inflight ${st.inflight ?? hello.max_inflight}${hello.max_inflight ? "" : " (auto)"}`);
    lines.push("");
    lines.push(`GPU ms (events) ${sides.map((s) => s.padStart(7)).join(" ")}   ${st.path === "realtime" ? "realtime path" : st.path ? "render() path" : ""}${st.captured ? "  (capturing graphs)" : ""}`);
    const rows = [["side", "side (graph)"], ["texture", "texture"], ["decode", " (decode)"], ["shade", "shade"], ["texshade", "tex+shade"], ["taa", "taa"]];
    for (const [k, label] of rows.filter(([k]) => sides.some((s) => num((m[s] || {})[k])))) {
      lines.push(`  ${label.padEnd(13)} ${sides.map((s) => f1((m[s] || {})[k]).padStart(7)).join(" ")}`);
    }
    lines.push(`  raster ${f1(m.raster)}${num(m.gbuffer) ? `  gbuffer ${f1(m.gbuffer)}` : ""}  convert ${f1(m.convert)}  copy ${f1(m.copy)}${num(m.flip) ? `  flip ${f1(m.flip)}` : ""}`);
    lines.push(`  total  ${f1(m.gpu_total)}  (<= ${num(m.gpu_total) && m.gpu_total > 0 ? (1000 / m.gpu_total).toFixed(0) : "-"} fps)`);
    lines.push(`CPU ms  submit ${f1(m.submit)}  wait ${f1(m.wait)}  encode ${f1(m.encode)}`);
    lines.push(`        snapshot->send ${f1(m.server)}${num(m.flip_cpu) ? `  FLIP worker ${f1(m.flip_cpu)}` : ""}`);
    if (st.parts && st.parts.length > 1) lines.push(`        ${st.parts.map((p) => `${p.name} ${(p.len / 1024).toFixed(0)} KiB`).join("  ")}`);
    if (st.view === "flip" && st.flip) {
      lines.push("");
      lines.push(`FLIP mean ${st.flip.mean.toFixed(4)}  (colour max ${st.flip.vmax}, ${st.flip.backend === "gpu" ? "GPU" : `CPU worker, map ${recv.length} fps`})`);
    }
    lines.push("");
    hudSources(lines, st, sides);
  } else if (st) {  // old server
    const m = st.ms;
    const sides = st.split ? ["left", "right"] : ["left"];
    lines.push(`${st.W}x${st.H}  frame ${st.frame}${st.static >= 64 ? "  (settled, idle)" : ""}   (old server: restart it for the faster protocol)`);
    lines.push(`stream ${recv.length} fps  ${(bytes * 8 / 1e6).toFixed(1)} Mbit/s   input->frame ${ms0(latNew)} (oldest ${ms0(latOld)})   rtt ${ms0(rtt)}`);
    lines.push("");
    lines.push(`GPU ms        ${sides.map((s) => s.padStart(7)).join(" ")}`);
    for (const k of ["texture", "decode", "shade", "taa"]) {
      lines.push(`  ${(k === "decode" ? " (decode)" : k).padEnd(11)} ${sides.map((s) => f1((m[s] || {})[k]).padStart(7)).join(" ")}`);
    }
    lines.push(`  raster      ${f1(m.raster).padStart(7)}  (shared)`);
    lines.push(`readback ms   ${f1(m.readback).padStart(7)}`);
    lines.push(`encode ms     ${f1(m.encode).padStart(7)}   ${(st.bytes / 1024).toFixed(0)} KiB JPEG`);
    lines.push("");
    hudSources(lines, st, sides);
  } else {
    lines.push("waiting for frames…");
  }
  if (gpu && gpu.name) {
    lines.push("");
    const all = (gpu.all || []).map((g) => `${g.index}:${g.util.toFixed(0)}%`).join(" ");
    lines.push(`${gpu.name}${num(gpu.util) ? `  util ${gpu.util.toFixed(0)}%` : ""}  [all ${all || "-"}]`);
    const busy = num(gpu.util) ? gpu.util >= 80 : (gpu.all || []).some((g) => g.util >= 80);
    if (busy) lines.push(`<span class="busy">GPU shared/busy: other jobs inflate and jitter these ms</span>`);
  }
  $("hud").innerHTML = lines.join("\n");
}
setInterval(renderHud, 250);
setInterval(() => send({ type: "ping", t: performance.now() }), 2000);

connect();
layout();
requestAnimationFrame(tick);
