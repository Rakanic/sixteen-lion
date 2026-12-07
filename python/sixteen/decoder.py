"""CUDA decoder for one neural texture: packing, PyTorch reference, and binding.

    from sixteen.decoder import CudaDecoder
    dec = CudaDecoder.from_checkpoint("out/.../model.pt")   # NVFP4, default model shape
    rgb9 = dec(uv, frame=0)                                   # [N, 9], one STF tap per grid

The kernel (cuda/ntc_decode.cu) reads NVFP4 latents as stored: E2M1 codes,
one E4M3 scale per texel (16 channels = one block) and one fp32 scale per
grid. `reference` decodes the same taps in PyTorch for testing.
"""

import copy
import functools
import pathlib

import torch

from .model import NeuralTexture
from .quant import E2M1, E4M3, round_minifloat

ROOT = pathlib.Path(__file__).resolve().parents[2]
E2M1_MAG = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6.0])
K_PAD = (48, 64, 64)
N_PAD = (64, 64, 16)


@functools.lru_cache(maxsize=None)
def _ext():
    from torch.utils.cpp_extension import load

    return load(
        name="ntc_decode",
        sources=[str(ROOT / "cuda" / "ntc_decode.cu")],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "--use_fast_math"],
        build_directory=str(_build_dir()),
        verbose=False,
    )


def _src_tag(path):
    """Short hash of a kernel source: its build directory is per source version, so checkouts sharing out/build
    (git worktrees) with different kernels don't rebuild over each other."""
    import hashlib

    return hashlib.sha1(pathlib.Path(path).read_bytes()).hexdigest()[:8]


def _build_dir():
    d = ROOT / "out" / "build" / "ntc_decode"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- packing


def pack_nvfp4(grid):
    """[h, w, 16] fp32 latents -> (codes uint8 [h*w*8], scales uint8 [h*w], gscale, dequantized [h, w, 16]).

    Same arithmetic as sixteen.quant.nvfp4_quant with 16-value blocks = one texel.
    """
    h, w, c = grid.shape
    assert c == 16, "one NVFP4 block per texel needs 16 channels"
    b = grid.reshape(-1, 16).float()
    # Mirror nvfp4_quant op for op (tensor scales, same order): after QAT about a
    # third of the latents sit exactly on a rounding boundary, so a 1-ulp
    # difference in a scale flips their rounding.
    gscale_t = b.abs().amax().clamp(min=1e-12) / (E2M1.max * E4M3.max)
    s = round_minifloat(b.abs().amax(1, keepdim=True) / E2M1.max / gscale_t, E4M3)  # E4M3 value
    bscale_q = s * gscale_t
    keep = bscale_q > 0
    bscale_q = torch.where(keep, bscale_q, torch.ones_like(bscale_q))
    s = torch.where(keep, s, torch.ones_like(s) / gscale_t)
    v = round_minifloat(b / bscale_q, E2M1)
    gscale = gscale_t.item()
    mag = (v.abs()[..., None] == E2M1_MAG.to(v.device)).float().argmax(-1)
    codes = (mag | ((v < 0).long() << 3)).to(torch.uint8)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous().view(-1)
    scales = s.view(-1).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    deq = (v * bscale_q).view(h, w, c)
    return packed, scales, gscale, deq


def pack_weights(mlp):
    """nn.Sequential of 3 Linear layers -> (fragment-ordered fp16 weights as int32, bias fp32 [144])."""
    linears = [m for m in mlp if isinstance(m, torch.nn.Linear)]
    assert [l.in_features for l in linears] == [40, 64, 64] and [l.out_features for l in linears] == [64, 64, 9], \
        "kernel is built for the default model (grids (4,16),(8,16), hidden 64 x 2, 9 outputs)"
    lane = torch.arange(32)
    gq, tq = lane // 4, lane % 4
    frags, biases = [], []
    for lin, kp, np_ in zip(linears, K_PAD, N_PAD):
        W = torch.zeros(kp, np_)
        W[: lin.in_features, : lin.out_features] = lin.weight.detach().float().cpu().T
        Wh = W.half()
        for k in range(kp // 16):
            for n in range(np_ // 8):
                col = n * 8 + gq
                rows = [k * 16 + tq * 2 + o for o in (0, 1, 8, 9)]
                vals = torch.stack([Wh[r, col] for r in rows], dim=1)  # [32 lanes, 4 halves]
                frags.append(vals)
        b = torch.zeros(np_)
        b[: lin.out_features] = lin.bias.detach().float().cpu()
        biases.append(b)
    wfrag = torch.stack(frags).contiguous().view(torch.int32).view(-1)  # per frag: 32 lanes x uint2
    return wfrag, torch.cat(biases)


# ---------------------------------------------------------------- STF taps (bit-exact with the kernel)

M32 = 0xFFFFFFFF


def _pcg(v):
    s = (v * 747796405 + 2891336453) & M32
    w = (((s >> ((s >> 28) + 4)) ^ s) * 277803737) & M32
    return ((w >> 22) ^ w) & M32


def _uniform(seed):
    return (_pcg(seed) >> 8).float() * (1.0 / 16777216.0)


def stf_texels(uv, w, h, seed, footprint=None):
    """footprint: per-pixel box-filter width in texels (minification); jitter as in the kernel's make_taps."""
    x = uv[:, 0] * w - 0.5
    y = uv[:, 1] * h - 0.5
    if footprint is not None:
        m = footprint > 1
        x = torch.where(m, x + (_uniform(seed ^ 0x85EBCA6B) - 0.5) * footprint, x)
        y = torch.where(m, y + (_uniform(seed ^ 0xC2B2AE35) - 0.5) * footprint, y)
    x0, y0 = torch.floor(x), torch.floor(y)
    xi = x0.long() + (_uniform(seed) < (x - x0)).long()
    yi = y0.long() + (_uniform(seed ^ 0x9E3779B9) < (y - y0)).long()
    return (yi % h) * w + (xi % w)


def pixel_seeds(n, frame, device):
    p = torch.arange(n, device=device, dtype=torch.int64)
    s0 = _pcg(((p * 2654435761) & M32) ^ (frame & M32))
    return s0, _pcg(s0)


# ---------------------------------------------------------------- decoder


class CudaDecoder:
    def __init__(self, model: NeuralTexture, device="cuda"):
        self.model = model.to(device).eval()
        self.grids = []
        for g in model.latents:
            codes, scales, gscale, deq = pack_nvfp4(g.detach().to(device))
            h, w, _ = g.shape
            self.grids.append(dict(codes=codes, scales=scales, gscale=gscale, w=w, h=h, deq=deq))
        wfrag, bias = pack_weights(model.mlp)
        self.wfrag, self.bias = wfrag.to(device), bias.to(device)
        sm = torch.cuda.get_device_properties(device).multi_processor_count
        self.blocks = sm * 4

    @classmethod
    def from_checkpoint(cls, path, device="cuda"):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        cfg = ck["cfg"]
        H = W = {"1k": 1024, "2k": 2048, "4k": 4096}[cfg["res"]]
        model = NeuralTexture((H, W), 9, grids=[tuple(g) for g in ck["grids"]], hidden=cfg["hidden"], layers=cfg["layers"],
                             filter=cfg.get("filter", "bilinear"))
        model.load_state_dict(ck["state"])
        return cls(model, device)

    def bytes(self):
        lat = sum(g["codes"].numel() + g["scales"].numel() + 4 for g in self.grids)
        return {"latents": lat, "weights_fp16": self.wfrag.numel() * 4 + self.bias.numel() * 4}

    def __call__(self, uv, frame=0):
        g0, g1 = self.grids
        return _ext().decode(g0["codes"], g0["scales"], g0["gscale"], g0["w"], g0["h"],
                             g1["codes"], g1["scales"], g1["gscale"], g1["w"], g1["h"],
                             uv.contiguous(), int(frame), self.wfrag, self.bias, self.blocks)

    @torch.no_grad()
    def reference(self, uv, frame=0, half=False):
        """PyTorch decode of the same STF taps (fp32, or fp16 weights/activations if half=True)."""
        s0, s1 = pixel_seeds(uv.shape[0], frame, uv.device)
        feats = []
        for g, seed in zip(self.grids, (s0, s1)):
            t = stf_texels(uv, g["w"], g["h"], seed)
            feats.append(g["deq"].reshape(-1, 16)[t])
        x = torch.cat(feats + [self.model.encode_pos(uv)], dim=-1)
        if half:
            return copy.deepcopy(self.model.mlp).half()(x.half()).float()
        return self.model.mlp(x)


# ================================================================ v2: concat4 model, FP4-direct layer 1


@functools.lru_cache(maxsize=None)
def _ext_v2(min_blocks=1, prefetch=0):
    """min_blocks: blocks of 256 threads per SM the compiler must fit (caps registers per thread)."""
    from torch.utils.cpp_extension import load

    name = f"ntc_decode_v2_{_src_tag(ROOT / 'cuda' / 'ntc_decode_v2.cu')}_mb{min_blocks}_pf{prefetch}"
    d = ROOT / "out" / "build" / name
    d.mkdir(parents=True, exist_ok=True)
    return load(
        name=name,
        sources=[str(ROOT / "cuda" / "ntc_decode_v2.cu")],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "--use_fast_math",
                           f"-DMIN_BLOCKS={min_blocks}", f"-DPREFETCH={prefetch}"],
        build_directory=str(d),
        verbose=False,
    )


def nvfp4_rows(x):
    """NVFP4 of a 2-D tensor, blocks of 16 along each row, mirroring nvfp4_quant.

    Returns (codes [R, C] int64 E2M1 codes, scales [R, C/16] E4M3 values,
    gscale (0-dim tensor), dequantized [R, C]).
    """
    R, C = x.shape
    b = x.reshape(-1, 16).float()
    gscale_t = b.abs().amax().clamp(min=1e-12) / (E2M1.max * E4M3.max)
    s = round_minifloat(b.abs().amax(1, keepdim=True) / E2M1.max / gscale_t, E4M3)
    bscale_q = s * gscale_t
    keep = bscale_q > 0
    bscale_q = torch.where(keep, bscale_q, torch.ones_like(bscale_q))
    s = torch.where(keep, s, torch.ones_like(s) / gscale_t)
    v = round_minifloat(b / bscale_q, E2M1)
    mag = (v.abs()[..., None] == E2M1_MAG.to(v.device)).float().argmax(-1)
    codes = mag | ((v < 0).long() << 3)
    return codes.view(R, C), s.view(R, C // 16), gscale_t, (v * bscale_q).view(R, C)


def frag_fp16(Wkn):
    """[K, N] weights (K, N multiples of 16, 8) -> FP16 B fragments as int32, order (k-tile, n-tile, lane, 2 words)."""
    K, N = Wkn.shape
    lane = torch.arange(32)
    gq, tq = lane // 4, lane % 4
    Wh = Wkn.half().cpu()
    frags = []
    for k in range(K // 16):
        for n in range(N // 8):
            rows = [k * 16 + tq * 2 + o for o in (0, 1, 8, 9)]
            frags.append(torch.stack([Wh[r, n * 8 + gq] for r in rows], dim=1))
    return torch.stack(frags).contiguous().view(torch.int32).view(-1)


def i8_perm(j, k):
    """INT8 A fragment (m16n8k32) element k of K tile j -> previous layer's output neuron (see to_i8 in the kernel)."""
    hi, k = divmod(k, 16)
    t, i = divmod(k, 4)
    return (4 * j + 2 * hi + i // 2) * 8 + t * 2 + i % 2


def frag_i8(Wq, n_tiles):
    """int8 weights [out (padded to n_tiles * 8), 64 in] -> B fragments (k tile, n tile, lane, 2 words) as int32."""
    lane = torch.arange(32)
    gq, tq = lane // 4, lane % 4
    frags = []
    for j in range(2):
        for n in range(n_tiles):
            regs = []
            for half in range(2):
                word = torch.zeros(32, dtype=torch.int64)
                for i in range(4):
                    k = half * 16 + tq * 4 + i
                    src = torch.tensor([i8_perm(j, kk) for kk in k.tolist()])
                    word |= (Wq[n * 8 + gq, src].long() & 0xFF) << (8 * i)
                regs.append(word)
            frags.append(torch.stack(regs, 1))
    t = torch.stack(frags).reshape(-1)
    return torch.where(t >= 2**31, t - 2**32, t).to(torch.int32)


class CudaDecoderV2:
    """Decoder for concat4 models with NVFP4 layer-1 weights (train with filter="concat4", w1_fmt="nvfp4"
    or "nvfp4x2", two NVFP4 terms W ~ q(W) + q(W - q(W)), one FP4 MMA each)."""

    MODES = {"fp16": 0, "fp4": 1, "fp4x2": 2}

    def __init__(self, model: NeuralTexture, res, device="cuda"):
        assert model.filter in ("concat4", "bilerp4") and model.w1_fmt in ("nvfp4", "nvfp4x2"), \
            "needs a concat4 or bilerp4 model with w1_fmt nvfp4[x2]"
        self.bilerp = model.filter == "bilerp4"
        if self.bilerp or getattr(model, "mlp_int8", False):
            model.fmt = "nvfp4"  # reference: E4M3 rounding of scale x weight (bilerp4) and the INT8 layers, as the kernel
        self.terms = 2 if model.w1_fmt == "nvfp4x2" else 1
        lin = [m for m in model.mlp if isinstance(m, torch.nn.Linear)]
        assert [l.in_features for l in lin] == [140, 64, 64] and [l.out_features for l in lin] == [64, 64, 9]
        self.model = model.to(device).eval()
        self.H, self.W = res
        self.grids = []
        for g in model.latents:
            h, w, c = g.shape
            codes, s, gs, deq = nvfp4_rows(g.detach().to(device).reshape(-1, 16))
            packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).contiguous().view(-1)
            scales = s.view(-1).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
            self.grids.append(dict(codes=packed, scales=scales, gscale=gs.item(), w=w, h=h, deq=deq.view(h, w, c)))
        # layer 1, latent part: [64 out, 128 in] NVFP4 along the input
        W1 = lin[0].weight.detach().float().to(device)
        terms, rest = [], W1[:, :128].contiguous()
        for _ in range(self.terms):
            terms.append(nvfp4_rows(rest))
            rest = rest - terms[-1][3]
        wdeq = sum(t[3] for t in terms)
        lane = torch.arange(32, device=device)
        gq, tq = lane // 4, lane % 4
        fp4, sf, self.k = [], [], []
        for k, (t, (wc, ws, wgs, _)) in ((k, tt) for k in range(2) for tt in enumerate(terms)):
            self.k.append(self.grids[k]["gscale"] * wgs.item())
            for n in range(8):
                row = n * 8 + gq  # output neuron = MMA column
                regs = []
                for j in range(2):
                    cols = k * 64 + 32 * j + tq * 8  # first K index of this register
                    word = torch.zeros(32, dtype=torch.int64, device=device)
                    for i in range(8):
                        word |= wc[row, cols + i] << (4 * i)
                    regs.append(word)
                fp4.append(torch.stack(regs, dim=1))
                sbytes = ws[row][:, k * 4 : k * 4 + 4].to(torch.float8_e4m3fn).view(torch.uint8).long()
                sf.append(sbytes[:, 0] | (sbytes[:, 1] << 8) | (sbytes[:, 2] << 16) | (sbytes[:, 3] << 24))
        to_i32 = lambda t: (t & 0xFFFFFFFF).to(torch.int64).where(t < 2**31, t - 2**32).to(torch.int32)
        self.w1_fp4 = to_i32(torch.stack(fp4)).contiguous().view(-1)
        self.w1_sf = to_i32(torch.stack(sf)).contiguous().view(-1)
        # FP16-unpack reads the same FP4 registers as the FP4 path; its K-16 tile (grid k, j) holds,
        # at fragment row r, latent input k*64 + texel*16 + ch (see compute<MODE_F16> in the kernel)
        perm = []
        for k in range(2):
            for j in range(4):
                for r in range(16):
                    t, o, hi = (r % 8) // 2, r % 2, r // 8
                    texel = (t >> 1) + (2 if j >= 2 else 0)
                    perm.append(k * 64 + texel * 16 + (t & 1) * 8 + (j & 1) * 4 + hi * 2 + o)
        self.w1_fp16 = frag_fp16(wdeq.T[perm].contiguous()).to(device)  # dequantized, gscale folded in
        pe = torch.zeros(16, 64)
        pe[:12] = W1[:, 128:140].T.cpu()
        self.w1_pe = frag_fp16(pe).to(device)
        W2, W3 = lin[1].weight.detach().float().T.cpu(), torch.zeros(64, 16)
        W3[:, :9] = lin[2].weight.detach().float().T.cpu()
        self.w23 = torch.cat([frag_fp16(W2), frag_fp16(W3)]).to(device)
        b3 = torch.zeros(16)
        b3[:9] = lin[2].bias.detach().float().cpu()
        self.bias = torch.cat([lin[0].bias.detach().float().cpu(), lin[1].bias.detach().float().cpu(), b3]).to(device)
        self.k_t = torch.tensor(self.k, dtype=torch.float32, device=device)
        # INT8 decoder (mlp_int8 models): layers 2-3 as int8 MMAs, quantization as in NeuralTexture.forward
        self.int8 = bool(getattr(model, "mlp_int8", False))
        self.w23_i8 = torch.zeros(2, dtype=torch.int32, device=device)
        self.i8_cs = torch.zeros(80, device=device)
        self.sa = (1.0, 1.0)
        if self.int8:
            sa = model.act_scale.detach().float().clamp(min=1e-8).cpu()
            Ws = [lin[1].weight.detach().float().cpu(), lin[2].weight.detach().float().cpu()]
            ws = [w.abs().amax(1).clamp(min=1e-12) / 127 for w in Ws]
            Wq = [torch.round(w / s[:, None]).clamp(-127, 127) for w, s in zip(Ws, ws)]
            W3q = torch.zeros(16, 64)
            W3q[:9] = Wq[1]
            self.w23_i8 = torch.cat([frag_i8(Wq[0], 8), frag_i8(W3q, 2)]).to(device)
            cs3 = torch.zeros(16)
            cs3[:9] = sa[1] * ws[1]
            self.i8_cs = torch.cat([sa[0] * ws[0], cs3]).float().to(device)
            inv = 1.0 / sa  # fp32 reciprocal, the same value NeuralTexture.forward multiplies by
            self.sa = (inv[0].item(), inv[1].item())
        self.blocks = torch.cuda.get_device_properties(device).multi_processor_count * 4

    @classmethod
    def from_checkpoint(cls, path, device="cuda"):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        cfg = ck["cfg"]
        H = W = {"1k": 1024, "2k": 2048, "4k": 4096}[cfg["res"]]
        model = NeuralTexture((H, W), 9, grids=[tuple(g) for g in ck["grids"]], hidden=cfg["hidden"],
                              layers=cfg["layers"], filter=cfg.get("filter", "bilinear"), w1_fmt=cfg.get("w1_fmt"),
                              mlp_int8=cfg.get("mlp_int8", False))
        model.load_state_dict(ck["state"])
        return cls(model, (H, W), device)

    def __call__(self, uv, frame=0, fp4=True, min_blocks=1, blocks=None, mode=None, prefetch=0, int8=None, footprint=None):
        """mode: "fp16", "fp4" (needs a 1-term model), "fp4x2" (2-term);
        default: the FP4-direct mode matching the model if fp4 else "fp16"."""
        if mode is None:
            mode = ("fp4x2" if self.terms == 2 else "fp4") if fp4 else "fp16"
        assert mode not in ("fp4", "fp4x2") or {"fp4": 1, "fp4x2": 2}[mode] == self.terms, "mode does not match the model"
        g0, g1 = self.grids
        return _ext_v2(min_blocks, prefetch).decode(g0["codes"], g0["scales"], g0["gscale"], g0["w"], g0["h"],
                                g1["codes"], g1["scales"], g1["gscale"], g1["w"], g1["h"],
                                self.W, self.H, uv.contiguous(), int(frame), self.w1_fp4, self.w1_sf, self.w1_fp16,
                                self.w1_pe, self.w23, self.bias, self.k_t, self.MODES[mode],
                                blocks or self.blocks, self.bilerp, self.w23_i8, self.i8_cs, self.sa[0], self.sa[1],
                                self.int8 if int8 is None else bool(int8),
                                torch.empty(0, device=uv.device) if footprint is None else footprint.float().contiguous())

    def decode_range(self, uv, idx, rng, frame_t, frame_xor, out, clamp=True, fp4=True, int8=None, mode=None, blocks=None,
                     min_blocks=1, prefetch=0):
        """Real-time batched decode, no host sync: decodes the pixels idx[rng[0] : rng[0] + rng[1]] of uv [N, 2] into the
        same rows of out [N, 9] (in place; other rows untouched), with kernel frame frame_t[0] ^ frame_xor.
        idx int32 [N], rng int32 [2] and frame_t int32 [1] live on the device. Pixel p of the range gets exactly
        self(uv[idx[off:off + cnt]], frame)[p] (seeded with p), clamped to [0, 1] if clamp (as .clamp(0, 1))."""
        if mode is None:
            mode = ("fp4x2" if self.terms == 2 else "fp4") if fp4 else "fp16"
        assert mode not in ("fp4", "fp4x2") or {"fp4": 1, "fp4x2": 2}[mode] == self.terms, "mode does not match the model"
        g0, g1 = self.grids
        _ext_v2(min_blocks, prefetch).decode_range(
            g0["codes"], g0["scales"], g0["gscale"], g0["w"], g0["h"], g1["codes"], g1["scales"], g1["gscale"], g1["w"], g1["h"],
            self.W, self.H, uv, idx, rng, frame_t, int(frame_xor), out, bool(clamp), self.w1_fp4, self.w1_sf, self.w1_fp16,
            self.w1_pe, self.w23, self.bias, self.k_t, self.MODES[mode], blocks or self.blocks, self.bilerp, self.w23_i8,
            self.i8_cs, self.sa[0], self.sa[1], self.int8 if int8 is None else bool(int8))
        return out

    def stf_centers(self, uv, frame=0, footprint=None):
        """Texel centers picked by the kernel's output-space STF (bit-exact)."""
        s0, _ = pixel_seeds(uv.shape[0], frame, uv.device)
        t = stf_texels(uv, self.W, self.H, s0, footprint)
        return torch.stack([(t % self.W + 0.5) / self.W, (t // self.W + 0.5) / self.H], dim=-1)

    @torch.no_grad()
    def reference(self, uv, frame=0, footprint=None):
        """The PyTorch model (quantized latents and weights, fp32 math) at the same texel centers."""
        return self.model(self.stf_centers(uv, frame, footprint), [g["deq"] for g in self.grids])


# ================================================================ any latent format (unpack path)

FMT_IDS = {"fp16": 0, "mxint8": 1, "mxfp8": 2, "mxfp6": 3, "mxfp4": 4, "int8": 5, "int4": 6}


@functools.lru_cache(maxsize=None)
def _ext_fmt():
    from torch.utils.cpp_extension import load

    name = f"ntc_decode_fmt_{_src_tag(ROOT / 'cuda' / 'ntc_decode_fmt.cu')}"
    d = ROOT / "out" / "build" / name
    d.mkdir(parents=True, exist_ok=True)
    return load(name=name, sources=[str(ROOT / "cuda" / "ntc_decode_fmt.cu")], extra_cflags=["-O3", "-std=c++20"],
                extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "--use_fast_math"],
                build_directory=str(d), verbose=False)


def _minifloat_codes(v, fmt):
    """Exact minifloat values -> sign-magnitude codes (E2M1: 4 bits, E2M3: 6 bits)."""
    from .quant import E2M3

    if fmt is E2M1:
        mags = E2M1_MAG.to(v.device)
        nbits = 3
    else:
        mags = torch.tensor([(m / 8 if e == 0 else 2.0 ** (e - 1) * (1 + m / 8)) for e in range(4) for m in range(8)], device=v.device)
        nbits = 5
    a = v.abs()
    idx = (a[..., None] == mags).float().argmax(-1)
    assert torch.equal(mags[idx], a), "values not on the format grid"
    return idx | ((v < 0).long() << nbits)


def pack_latents(g, fmt):
    """Latent grid [h, w, 16] -> dict(codes uint8, scales uint8, ch float32, deq [h, w, 16]) in the stored layout."""
    from .quant import E2M3, quantize

    h, w, c = g.shape
    dev = g.device
    flat = g.reshape(-1, c).float()
    scales = torch.zeros(1, dtype=torch.uint8, device=dev)
    ch = torch.zeros(16, dtype=torch.float32, device=dev)
    if fmt == "fp16":
        hv = flat.half()
        codes, deq = hv.view(torch.uint8).reshape(-1), hv.float()
    elif fmt in ("int8", "int4"):
        qmax = 127 if fmt == "int8" else 7
        ch = flat.abs().amax(0).clamp(min=1e-12) / qmax
        k = torch.round(flat / ch).clamp(-qmax, qmax).long()
        deq = k * ch
        if fmt == "int8":
            codes = k.to(torch.int8).view(torch.uint8).reshape(-1)
        else:
            nib = k & 0xF
            codes = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8).reshape(-1)
    else:  # MX: blocks of 32 = two consecutive texels
        b = flat.reshape(-1, 32)
        elem = {"mxint8": "int8", "mxfp8": E4M3, "mxfp6": E2M3, "mxfp4": E2M1}[fmt]
        amax = b.abs().amax(1, keepdim=True).clamp(min=2.0**-127)
        shared = (torch.floor(torch.log2(amax)) - (0 if elem == "int8" else elem.emax)).clamp(-127, 127)
        v = b / torch.exp2(shared)
        scales = (shared + 127).to(torch.uint8).reshape(-1)
        if elem == "int8":
            k = torch.round(v * 64).clamp(-127, 127)
            e, codes = k / 64, k.to(torch.int8).view(torch.uint8).reshape(-1)
        else:
            e = round_minifloat(v, elem)
            if elem is E4M3:
                codes = e.to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1)
            elif elem is E2M1:
                k = _minifloat_codes(e, E2M1).reshape(-1, c)
                codes = (k[:, 0::2] | (k[:, 1::2] << 4)).to(torch.uint8).reshape(-1)
            else:  # E2M3, 6 bits packed little-endian, 12 bytes per texel
                k = _minifloat_codes(e, E2M3).reshape(-1, c)
                out = torch.zeros(k.shape[0], 12, dtype=torch.long, device=dev)
                for i in range(c):
                    bit = 6 * i
                    out[:, bit // 8] |= (k[:, i] << (bit % 8)) & 0xFF
                    if bit % 8 > 2:
                        out[:, bit // 8 + 1] |= k[:, i] >> (8 - bit % 8)
                codes = out.to(torch.uint8).reshape(-1)
        deq = (e * torch.exp2(shared)).reshape(-1, c)
    ref = quantize(flat, fmt) if fmt != "fp16" else flat.half().float()
    assert torch.allclose(deq, ref, rtol=0, atol=1e-6 * max(1.0, ref.abs().max().item())), f"{fmt}: packing does not match the quantizer"
    pad = (-codes.numel()) % 4  # 4-byte alignment for the kernel's wide loads (and slack for the 6-bit reader)
    codes = torch.cat([codes, torch.zeros(pad + 4, dtype=torch.uint8, device=dev)])
    return dict(codes=codes.contiguous(), scales=scales.contiguous(), ch=ch.float().contiguous(), w=w, h=h, deq=deq.view(h, w, c))


class CudaDecoderFmt:
    """concat4 / bilerp4 model, latents in any format (unpack path; NVFP4 runs in CudaDecoderV2)."""

    def __init__(self, model: NeuralTexture, res, fmt, device="cuda"):
        from .quant import fake_quant

        assert model.filter in ("concat4", "bilerp4") and fmt in FMT_IDS
        lin = [m for m in model.mlp if isinstance(m, torch.nn.Linear)]
        assert [l.in_features for l in lin] == [140, 64, 64] and [l.out_features for l in lin] == [64, 64, 9]
        self.model, self.fmt = model.to(device).eval(), fmt
        self.H, self.W = res
        self.grids = [pack_latents(g.detach().to(device), fmt) for g in model.latents]
        W1 = lin[0].weight.detach().float().to(device)
        W1lat = fake_quant(W1[:, :128], model.w1_fmt) if model.w1_fmt else W1[:, :128]
        self.w1 = frag_fp16(W1lat.T.contiguous()).to(device)
        pe = torch.zeros(16, 64)
        pe[:12] = W1[:, 128:140].T.cpu()
        self.pe = frag_fp16(pe).to(device)
        W2, W3 = lin[1].weight.detach().float().T.cpu(), torch.zeros(64, 16)
        W3[:, :9] = lin[2].weight.detach().float().T.cpu()
        self.w23 = torch.cat([frag_fp16(W2), frag_fp16(W3)]).to(device)
        b3 = torch.zeros(16)
        b3[:9] = lin[2].bias.detach().float().cpu()
        self.bias = torch.cat([lin[0].bias.detach().float().cpu(), lin[1].bias.detach().float().cpu(), b3]).to(device)
        self.blocks = torch.cuda.get_device_properties(device).multi_processor_count * 4

    def bytes(self):
        return {"latents": sum(g["codes"].numel() - 4 + g["scales"].numel() for g in self.grids)}

    def __call__(self, uv, frame=0, blocks=None):
        a, b = self.grids
        return _ext_fmt().decode(FMT_IDS[self.fmt], a["codes"], a["scales"], a["ch"], a["w"], a["h"],
                                 b["codes"], b["scales"], b["ch"], b["w"], b["h"], self.W, self.H, uv.contiguous(), int(frame),
                                 self.w1, self.pe, self.w23, self.bias, self.model.filter == "bilerp4", blocks or self.blocks)

    def decode_range(self, uv, idx, rng, frame_t, frame_xor, out, clamp=True, blocks=None):
        """Real-time batched decode, no host sync (see CudaDecoderV2.decode_range)."""
        a, b = self.grids
        _ext_fmt().decode_range(FMT_IDS[self.fmt], a["codes"], a["scales"], a["ch"], a["w"], a["h"],
                                b["codes"], b["scales"], b["ch"], b["w"], b["h"], self.W, self.H, uv, idx, rng, frame_t,
                                int(frame_xor), out, bool(clamp), self.w1, self.pe, self.w23, self.bias,
                                self.model.filter == "bilerp4", blocks or self.blocks)
        return out

    def stf_centers(self, uv, frame=0):
        s0, _ = pixel_seeds(uv.shape[0], frame, uv.device)
        t = stf_texels(uv, self.W, self.H, s0)
        return torch.stack([(t % self.W + 0.5) / self.W, (t // self.W + 0.5) / self.H], dim=-1)

    @torch.no_grad()
    def reference(self, uv, frame=0):
        fmt_saved, self.model.fmt = self.model.fmt, None  # weight_taps: exact bilinear weights (no E4M3 step)
        try:
            return self.model(self.stf_centers(uv, frame), [g["deq"] for g in self.grids])
        finally:
            self.model.fmt = fmt_saved
