// Sixteen Wide viewer client: sends camera pose and settings over a WebSocket, draws the JPEG frames it gets back.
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
let seq = 0;
const sentAt = new Map();  // seq -> performance.now() when sent
let lastSeqSeen = 0;
let pendingStats = null;   // JSON stats that precede each binary frame
let lastDrawn = 0;
let frameW = 1280, frameH = 720;
const keys = new Set();
const recv = [];           // receive times of recent frames (stream fps)
let latency = null, rtt = null, lastStats = null, gpu = null;
let statusTimer = null;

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
  ws.onmessage = (ev) => (typeof ev.data === "string" ? onJson(JSON.parse(ev.data)) : onFrame(ev.data));
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

function sendState(partial) {
  seq += 1;
  partial.seq = seq;
  sentAt.set(seq, performance.now());
  send({ type: "state", state: partial });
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

function onFrame(blob) {
  const st = pendingStats;
  pendingStats = null;
  createImageBitmap(blob).then((bmp) => {
    if (st && st.id < lastDrawn) { bmp.close(); send({ type: "ack" }); return; }  // out of order: drop, but free the slot
    if (bmp.width !== frameW || bmp.height !== frameH) {
      frameW = bmp.width; frameH = bmp.height;
      canvas.width = frameW; canvas.height = frameH;
      layout();
    }
    ctx2d.drawImage(bmp, 0, 0);
    bmp.close();
    send({ type: "ack" });
    const now = performance.now();
    recv.push(now);
    while (recv.length && recv[0] < now - 1000) recv.shift();
    if (st) {
      lastDrawn = st.id;
      lastStats = st;
      if (st.seq > lastSeqSeen) {  // first frame that reflects input `st.seq`: input-to-frame latency
        const t0 = sentAt.get(st.seq);
        if (t0 !== undefined) latency = latency === null ? now - t0 : 0.8 * latency + 0.2 * (now - t0);
        for (const k of sentAt.keys()) if (k <= st.seq) sentAt.delete(k);
        lastSeqSeen = st.seq;
      }
      updateLabels(st);
    }
  }, () => send({ type: "ack" }));
}

// ---------------------------------------------------------------- UI setup

function fillSelect(sel, values) {
  sel.innerHTML = "";
  for (const v of values) sel.add(new Option(v, v));
}

function initFromHello(msg) {
  hello = msg;
  state = msg.state;
  seq = lastSeqSeen = msg.state.seq || 0;  // the server's state outlives page reloads
  lastDrawn = 0;                            // frame ids restart when the server restarts
  pendingStats = null;
  sentAt.clear();
  fillSelect($("preset"), Object.keys(msg.cameras));
  fillSelect($("left"), msg.kinds);
  fillSelect($("right"), msg.kinds);
  fillSelect($("size"), msg.sizes);
  if (!pose) pose = msg.state.pose;  // keep our pose across reconnects
  else poseDirty = true;
  syncControls();
}

function syncControls() {
  $("preset").value = state.preset;
  $("left").value = state.left;
  $("right").value = state.right;
  $("right").disabled = !state.split;
  $("split").checked = state.split;
  $("taa").checked = state.taa;
  $("freeze").checked = state.freeze;
  $("ambient").value = state.ambient;
  $("ambient-v").textContent = Number(state.ambient).toFixed(2);
  $("size").value = state.size;
  $("quality").value = state.quality;
  $("quality-v").textContent = state.quality;
  layout();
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
bindControl("split", "split", (e) => e.checked, () => { $("right").disabled = !state.split; layout(); });
bindControl("taa", "taa", (e) => e.checked);
bindControl("freeze", "freeze", (e) => e.checked);
bindControl("ambient", "ambient", (e) => parseFloat(e.value), (v) => { $("ambient-v").textContent = v.toFixed(2); });
bindControl("size", "size", (e) => e.value);
bindControl("quality", "quality", (e) => parseInt(e.value, 10), (v) => { $("quality-v").textContent = v; });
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
  const div = $("divider");
  div.style.display = state.split ? "block" : "none";
  div.style.top = `${r.top}px`;
  div.style.height = `${r.height}px`;
  div.style.left = `${r.left + (state.divider ?? 0.5) * r.width}px`;
  // bottom corners of the image (the panel and HUD cover the top corners); each label stays on its half
  const half = `${Math.max(120, (state.split ? r.width / 2 : r.width) - 24)}px`;
  $("label-left").style.left = `${r.left + 8}px`;
  $("label-left").style.bottom = `${window.innerHeight - r.bottom + 8}px`;
  $("label-left").style.maxWidth = half;
  $("label-right").style.right = `${window.innerWidth - r.right + 8}px`;
  $("label-right").style.bottom = `${window.innerHeight - r.bottom + 8}px`;
  $("label-right").style.maxWidth = half;
  $("label-right").style.display = state.split ? "" : "none";
}
window.addEventListener("resize", layout);

function labelHtml(s) {
  if (!s) return "";
  const esc = (t) => String(t).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
  return esc(s.label) + (s.requantized ? ' <span class="warn">(requantized preview)</span>' : "");
}

function updateLabels(st) {
  $("label-left").innerHTML = labelHtml(st.sources.left);
  $("label-right").innerHTML = labelHtml(st.sources.right);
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
  if (poseDirty && ws && ws.readyState === WebSocket.OPEN) {
    sendState({ pose });
    poseDirty = false;
  }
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

const f1 = (x) => (x === null || x === undefined ? "  -  " : x.toFixed(1).padStart(5));
const mib = (b) => (b === null || b === undefined ? "-" : (b / 2 ** 20).toFixed(1));

function renderHud() {
  const st = lastStats;
  const lines = [];
  if (st) {
    const m = st.ms;
    const sides = st.split ? ["left", "right"] : ["left"];
    lines.push(`${st.W}x${st.H}  frame ${st.frame}${st.static >= 64 ? "  (settled, idle)" : ""}`);
    lines.push(`stream ${recv.length} fps   input->frame ${latency === null ? "-" : latency.toFixed(0)} ms   rtt ${rtt === null ? "-" : rtt.toFixed(0)} ms`);
    lines.push("");
    lines.push(`GPU ms        ${sides.map((s) => s.padStart(7)).join(" ")}`);
    for (const k of ["texture", "decode", "shade", "taa"]) {
      lines.push(`  ${(k === "decode" ? " (decode)" : k).padEnd(11)} ${sides.map((s) => f1(m[s][k]).padStart(7)).join(" ")}`);
    }
    let total = m.raster + m.readback + m.encode;
    for (const s of sides) total += m[s].texture + m[s].shade + m[s].taa;
    lines.push(`  raster      ${f1(m.raster).padStart(7)}  (shared)`);
    lines.push(`readback ms   ${f1(m.readback).padStart(7)}`);
    lines.push(`encode ms     ${f1(m.encode).padStart(7)}   ${(st.bytes / 1024).toFixed(0)} KiB JPEG`);
    lines.push(`frame total   ${f1(total).padStart(7)}   (<= ${(1000 / total).toFixed(0)} fps)`);
    lines.push("");
    for (const s of sides) {
      const src = st.sources[s];
      if (!src) continue;
      let line = `${s.padEnd(5)} ${src.kind}`;
      if (src.bc_bytes) line += `  neural ${mib(src.neural_bytes)} MiB vs BC ${mib(src.bc_bytes)} MiB`;
      lines.push(line);
      if (src.requantized) lines.push(`      <span class="warn">requantized preview (${src.requantized_n} materials)</span>`);
    }
  } else {
    lines.push("waiting for frames…");
  }
  if (gpu && gpu.name) {
    lines.push("");
    const all = (gpu.all || []).map((g) => `${g.index}:${g.util.toFixed(0)}%`).join(" ");
    lines.push(`${gpu.name}${gpu.util !== null && gpu.util !== undefined ? `  util ${gpu.util.toFixed(0)}%` : ""}  [all ${all || "-"}]`);
    const busy = gpu.util !== null && gpu.util !== undefined ? gpu.util >= 80 : (gpu.all || []).some((g) => g.util >= 80);
    if (busy) lines.push(`<span class="busy">GPU shared/busy: other jobs inflate and jitter these ms</span>`);
  }
  $("hud").innerHTML = lines.join("\n");
}
setInterval(renderHud, 250);
setInterval(() => send({ type: "ping", t: performance.now() }), 2000);

connect();
layout();
requestAnimationFrame(tick);
