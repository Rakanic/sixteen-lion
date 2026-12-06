"""Per-format scoreboard of the viewer: memory, accuracy (FLIP vs a reference source) and speed of every source kind
used in the session, with deltas against the NVFP4 baseline (`neural-v2`).

Pure bookkeeping on the host; the render thread (server.py) owns the only instance and is its only caller. The GPU
part (FLIP of each measured side against the reference image, sums over the fitted-pixel mask) lives in server.py and
hands per-frame sums here once their copy to pinned memory has completed (event.query(), never a blocking wait).

Definitions (also in README.md, "Scoreboard"):
- memory: info["bytes"]["neural"] of the source's fitted materials (latents + MLP as stored) and info["bytes"]["bc_top"]
  (top mip level of the shipped BC files of the same materials). The baseline row's bytes come from the NVFP4 fit
  checkpoints (NeuralTexture.storage_bits, as decoders.py) when neural-v2 was never built.
- accuracy: FLIP (LDR, sixteen.flip_torch) of the side's TAA-resolved 8-bit display image against the reference
  source's image of the same raster, jitter and TAA settings. "fit": pixels whose material is one of the source's
  fitted materials (sources without fits: the fit directory's fitted materials, so every row is measured on the same
  pixels); "all": every pixel of the frame (sky included: it is identical on both sides). Running means are
  pixel-weighted over all measured frames (sum of FLIP / sum of pixels); "last" is the newest measured frame.
- speed: medians over the last SPEED_WINDOW frames that showed the source: its side's GPU ms (CUDA events around the
  side's graph replay), the decoders' own ms where the render path reports it (not with CUDA graphs), the whole
  frame's GPU ms and the rate of frames sent while it was on screen (frames handed to the clients per second, idle gaps
  excluded; frames the encoder replaced by a newer one do not count).
"""

import collections
import math
import statistics
import time

BASELINE = "neural-v2"
SPEED_WINDOW = 60
MAX_GAP_S = 0.5  # render-rate intervals longer than this are idle gaps (settled view, loading, no client room)
MIB = 2.0 ** 20


def fin(x, nd=None):
    """JSON-safe number: finite float (rounded to nd significant-ish decimals) or None. json.dumps would emit NaN,
    which the browser's JSON.parse rejects."""
    if x is None or isinstance(x, bool):
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return round(x, nd) if nd is not None else x


def _div(a, b):
    a, b = fin(a), fin(b)
    return a / b if a is not None and b not in (None, 0.0) else None


def _sub(a, b):
    a, b = fin(a), fin(b)
    return a - b if a is not None and b is not None else None


def _median(xs):
    xs = [x for x in xs if fin(x) is not None]
    return statistics.median(xs) if xs else None


class Acc:
    """Running FLIP sums of one (kind, reference) pair."""

    def __init__(self):
        self.sum_fit = self.n_fit = self.sum_all = self.n_all = 0.0
        self.frames = 0
        self.last_fit = self.last_all = None
        self.t = 0.0

    def add(self, sum_fit, n_fit, sum_all, n_all):
        self.frames += 1
        self.sum_fit += sum_fit
        self.n_fit += n_fit
        self.sum_all += sum_all
        self.n_all += n_all
        self.last_fit = sum_fit / n_fit if n_fit > 0 else None
        self.last_all = sum_all / n_all if n_all > 0 else None
        self.t = time.time()

    def summary(self):
        return dict(frames=self.frames, flip_fit=_div(self.sum_fit, self.n_fit), flip_fit_last=self.last_fit,
                    flip_all=_div(self.sum_all, self.n_all), flip_all_last=self.last_all, fit_share=_div(self.n_fit, self.n_all))


class Speed:
    def __init__(self):
        self.side = collections.deque(maxlen=SPEED_WINDOW)
        self.decode = collections.deque(maxlen=SPEED_WINDOW)
        self.frame = collections.deque(maxlen=SPEED_WINDOW)
        self.gaps = collections.deque(maxlen=SPEED_WINDOW)  # s between consecutive frames that showed the kind
        self.t_last = None
        self.hidden = 0  # samples from the hidden reference side (side ms only)

    def summary(self):
        # mean rate, not 1 / median interval: with 2 frames in flight frames come in pairs (short, long intervals)
        g = sum(self.gaps)
        return dict(side_ms=_median(self.side), decode_ms=_median(self.decode), frame_ms=_median(self.frame),
                    fps=len(self.gaps) / g if g > 0 else None, n=len(self.side), hidden_samples=self.hidden)


class Scoreboard:
    def __init__(self):
        self.info = {}  # kind -> dict(summary=info_summary dict, fitted=[scene indices])
        self.used = {}  # kind -> time.time() it was last on screen (or rendered as the hidden reference)
        self.acc = {}  # (kind, reference) -> Acc
        self.speed = {}  # kind -> Speed
        self.baseline = None  # dict(neural, bc_top, fits, fitted, source) or dict(error=...)
        self.fit_dir_fitted = []  # scene indices of the fit directory's fitted materials (mask for sources without fits)
        self.cost = dict(ref_ms=collections.deque(maxlen=SPEED_WINDOW), flip_ms=collections.deque(maxlen=SPEED_WINDOW))
        self.reset_seen = 0
        self.t_sent = 0.0
        self.changed = True
        self.notes = []  # e.g. "FLIP unavailable"

    # ---- inputs
    def set_info(self, kind, summary, per_material):
        fitted = sorted({int(i) for p in (per_material or []) for i in p.get("indices", [])})
        self.info[kind] = dict(summary=dict(summary), fitted=fitted)
        if kind == BASELINE and summary.get("neural_bytes"):
            self.baseline = dict(neural=summary["neural_bytes"], bc_top=summary.get("bc_bytes"), fits=summary.get("fits"),
                                 source="built neural-v2 (info bytes)")
        self.changed = True

    def set_baseline_from_checkpoints(self, neural, bc_top, fits, fitted):
        self.fit_dir_fitted = sorted(int(i) for i in fitted)
        if self.baseline is None or "error" in self.baseline:
            self.baseline = dict(neural=float(neural), bc_top=float(bc_top), fits=int(fits), source="NVFP4 checkpoints (storage_bits)")
        self.changed = True

    def fitted(self, kind):
        """Scene indices whose pixels count as "fit" for this kind's accuracy."""
        own = (self.info.get(kind) or {}).get("fitted") or []
        return own or self.fit_dir_fitted

    def mark_used(self, kind):
        self.used[kind] = time.time()

    def add_speed(self, kind, side_ms=None, decode_ms=None, frame_ms=None, t=None, hidden=False):
        sp = self.speed.setdefault(kind, Speed())
        if fin(side_ms) is not None:
            sp.side.append(float(side_ms))
        if fin(decode_ms) is not None:
            sp.decode.append(float(decode_ms))
        if fin(frame_ms) is not None:
            sp.frame.append(float(frame_ms))
        if hidden:
            sp.hidden += 1
        if t is not None:
            if sp.t_last is not None and 0 < t - sp.t_last <= MAX_GAP_S:
                sp.gaps.append(t - sp.t_last)
            sp.t_last = t
        self.changed = True

    def add_flip(self, kind, reference, sum_fit, n_fit, sum_all, n_all):
        self.acc.setdefault((kind, reference), Acc()).add(sum_fit, n_fit, sum_all, n_all)
        self.changed = True

    def add_cost(self, ref_ms=None, flip_ms=None):
        if fin(ref_ms) is not None:
            self.cost["ref_ms"].append(float(ref_ms))
        if fin(flip_ms) is not None:
            self.cost["flip_ms"].append(float(flip_ms))

    def reset_stats(self):
        """Accuracy and speed statistics (memory stays)."""
        self.acc.clear()
        self.speed.clear()
        for d in self.cost.values():
            d.clear()
        self.changed = True

    # ---- output
    def rows(self, reference, on_screen, hidden_ref=None):
        """Rows, most recently used first; the baseline row is always present (at the bottom if never used)."""
        extra = {reference} if reference in self.speed or (reference, reference) in self.acc else set()  # hidden reference
        kinds = sorted(set(self.used) | {BASELINE} | extra, key=lambda k: -self.used.get(k, 0.0))
        base = self._row(BASELINE, reference, on_screen, hidden_ref)
        out = [base if k == BASELINE else self._row(k, reference, on_screen, hidden_ref) for k in kinds]
        bm, ba, bs = base["memory"], base["accuracy"], base["speed"]
        for r in out:
            m, a, s = r["memory"], r["accuracy"], r["speed"]
            m["delta_mib"] = _sub(m["neural_mib"], bm["neural_mib"]) if m["neural_mib"] is not None else None
            m["ratio_vs_base"] = _div(m["neural_mib"], bm["neural_mib"]) if m["neural_mib"] is not None else None
            for k in ("flip_fit", "flip_all"):
                a[f"delta_{k}"] = _sub(a.get(k), ba.get(k)) if a.get("frames") and ba.get("frames") else None
                a[f"ratio_{k}"] = _div(a.get(k), ba.get(k)) if a.get("frames") and ba.get("frames") else None
            s["delta_side_ms"] = _sub(s["side_ms"], bs["side_ms"])
            s["ratio_side"] = _div(s["side_ms"], bs["side_ms"])
        return [self._clean(r) for r in out]

    def _row(self, kind, reference, on_screen, hidden_ref):
        inf = self.info.get(kind)
        summ = inf["summary"] if inf else {}
        neural = summ.get("neural_bytes")
        bc = summ.get("bc_bytes")
        mem_src = "built source (info bytes)" if inf else None
        fits = summ.get("fits") or 0
        if kind == BASELINE and self.baseline and "error" not in self.baseline:
            neural, bc, mem_src = self.baseline["neural"], self.baseline["bc_top"], self.baseline["source"]
            fits = fits or self.baseline.get("fits") or 0
        has_fits = bool(summ.get("fits")) or (kind == BASELINE and self.baseline and "error" not in self.baseline)
        mem = dict(neural_mib=neural / MIB if has_fits and fin(neural) else None, bc_mib=bc / MIB if has_fits and fin(bc) else None,
                   ratio_bc=_div(neural, bc) if has_fits else None, source=mem_src if has_fits else None)
        acc = self.acc.get((kind, reference))
        a = acc.summary() if acc else dict(frames=0)
        a["reference"] = reference
        a["fit_pixels"] = "own fits" if (inf and inf["fitted"]) else ("fit dir's fitted materials" if self.fit_dir_fitted else None)
        sp = self.speed.get(kind)
        s = sp.summary() if sp else dict(n=0, hidden_samples=0)
        for k in ("side_ms", "decode_ms", "frame_ms", "fps"):
            s.setdefault(k, None)
        return dict(kind=kind, label=summ.get("label") or kind, requantized=bool(summ.get("requantized")),
                    requantized_n=summ.get("requantized_n") or 0, fits=fits, built=inf is not None,
                    baseline=kind == BASELINE, reference=kind == reference, hidden_reference=kind == hidden_ref,
                    on_screen=[s_ for s_, k in on_screen.items() if k == kind], last_used=self.used.get(kind),
                    memory=mem, accuracy=a, speed=s)

    @staticmethod
    def _clean(x):
        if isinstance(x, dict):
            return {k: Scoreboard._clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [Scoreboard._clean(v) for v in x]
        if isinstance(x, float):
            return fin(x)
        return x

    def message(self, reference, every, on_screen, hidden_ref, ref_every_frame, flip_backend):
        return dict(type="scoreboard", t=time.time(), reference=reference, every=every, baseline=BASELINE,
                    baseline_source=(self.baseline or {}).get("source") or (self.baseline or {}).get("error"),
                    hidden_ref=hidden_ref, ref_every_frame=ref_every_frame, flip=flip_backend,
                    cost=dict(ref_side_ms=fin(_median(self.cost["ref_ms"])), flip_ms=fin(_median(self.cost["flip_ms"]))),
                    notes=list(self.notes), rows=self.rows(reference, on_screen, hidden_ref))
