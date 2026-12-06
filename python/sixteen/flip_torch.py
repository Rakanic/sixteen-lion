"""LDR-FLIP on the GPU in PyTorch, matching the `flip_evaluator` package (NVIDIA FLIP v1.7) per pixel.

    err = flip_error(ref_srgb, test_srgb)   # [H, W] float32 in [0, 1], same device as the inputs
    img = magma_rgb(err, vmax)              # [H, W, 3] uint8, same device
    mean = float(err.mean())                # the number flip.evaluate(..., "LDR") returns

Port of the CPU path of FLIP.h (https://github.com/NVlabs/flip, src/cpp/FLIP.h, `LDR_FLIP`,
`computeColorDifference`, `computeFeatureDifferenceAndFinalError`, `setSpatialFilters`, `setFeatureFilter`),
which is what the pip package's `nbflip` extension runs. Constants, colour matrices, the separable split of the
two-Gaussian blue-yellow CSF and the clamp-to-edge borders follow that file. Andersson et al. 2020,
"FLIP: A Difference Evaluator for Alternating Images".

FLIP is Copyright (c) 2020-2024, NVIDIA CORPORATION & AFFILIATES, BSD-3-Clause:
Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met: 1. Redistributions of source code must retain the above copyright notice, this list
of conditions and the following disclaimer. 2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided
with the distribution. 3. Neither the name of the copyright holder nor the names of its contributors may be used
to endorse or promote products derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

# Default viewing conditions of flip_evaluator: 0.7 m from a 0.7 m wide, 3840 px wide monitor (FLIP::calculatePPD).
DEFAULT_PPD = 0.7 * (3840.0 / 0.7) * (math.pi / 180.0)  # 67.0206

QC, PC, PT, W_FEAT, QF = 0.7, 0.4, 0.95, 0.082, 0.5  # FLIPConstants gqc, gpc, gpt, gw, gqf
# CSF Gaussians (GaussianConstants), channels (achromatic Y, red-green Cx, blue-yellow Cz).
A1, B1 = (1.0, 1.0, 34.1), (0.0047, 0.0053, 0.04)
A2, B2 = (0.0, 0.0, 13.5), (1.0e-5, 1.0e-5, 0.025)

ILLUM = np.array([0.950428545, 1.0, 1.088900371])
INV_ILLUM = np.array([1.052156925, 1.0, 0.918357670])
RGB2XYZ = np.array([[10135552 / 24577794, 8788810 / 24577794, 4435075 / 24577794],
                    [2613072 / 12288897, 8788810 / 12288897, 887015 / 12288897],
                    [1425312 / 73733382, 8788810 / 73733382, 70074185 / 73733382]])
XYZ2RGB = np.array([[3.241003275, -1.537398934, -0.498615861],
                    [-0.969224334, 1.875930071, 0.041554224],
                    [0.055639423, -0.204011202, 1.057148933]])
# XYZ (already divided by the white point) -> (Y, Cx, Cz) linear part; offset (-16, 0, 0).
_OPP = np.array([[0.0, 116.0, 0.0], [500.0, -500.0, 0.0], [0.0, 200.0, -200.0]])


def _xyz_to_lab_np(xyz):
    d = 6 / 29
    t = xyz * INV_ILLUM
    f = np.where(t > d ** 3, np.cbrt(t), t / (3 * d * d) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _hunt_np(lab):
    return np.array([lab[0], 0.01 * lab[0] * lab[1], 0.01 * lab[0] * lab[2]])


def _cmax() -> float:
    """FLIP's computeMaxDistance: HyAB between Hunt-adjusted pure green and pure blue, to the power qc."""
    g = _hunt_np(_xyz_to_lab_np(RGB2XYZ @ np.array([0.0, 1.0, 0.0])))
    b = _hunt_np(_xyz_to_lab_np(RGB2XYZ @ np.array([0.0, 0.0, 1.0])))
    return float((abs(g[0] - b[0]) + math.hypot(g[1] - b[1], g[2] - b[2])) ** QC)


CMAX = _cmax()


def spatial_radius(ppd: float) -> int:
    """calculateSpatialFilterRadius: 3 sigma of the widest CSF Gaussian, in pixels."""
    return int(math.ceil(3.0 * math.sqrt(max(B1 + B2) / (2.0 * math.pi ** 2)) * ppd))


def feature_radius(ppd: float) -> int:
    return int(math.ceil(3.0 * 0.5 * W_FEAT * ppd))


def _spatial_filters(ppd: float) -> np.ndarray:
    """setSpatialFilters: 1D taps [4, K] for (Y, Cx, Cz first Gaussian, Cz second Gaussian).

    Y and Cx are single Gaussians, normalised to sum 1 per axis. Cz is a sum of two 2D Gaussians, each split into
    an outer product of 1D GaussianSqrt factors; both are scaled by 1/sqrt(S1^2 + S2^2) so the summed 2D kernel
    sums to 1 (see misc/separatedConvolutions.pdf in the FLIP repository)."""
    r = spatial_radius(ppd)
    x2 = (np.arange(-r, r + 1) / ppd) ** 2
    pi2 = math.pi ** 2
    gauss = lambda a, b: a * math.sqrt(math.pi / b) * np.exp(-pi2 * x2 / b)
    gauss_sqrt = lambda a, b: math.sqrt(a * math.sqrt(math.pi / b)) * np.exp(-pi2 * x2 / b)
    gy, gcx = gauss(A1[0], B1[0]), gauss(A1[1], B1[1])
    gcz1, gcz2 = gauss_sqrt(A1[2], B1[2]), gauss_sqrt(A2[2], B2[2])
    ncz = 1.0 / math.sqrt(gcz1.sum() ** 2 + gcz2.sum() ** 2)
    return np.stack([gy / gy.sum(), gcx / gcx.sum(), gcz1 * ncz, gcz2 * ncz])


def _feature_filters(ppd: float) -> np.ndarray:
    """setFeatureFilter: 1D taps [3, K] for (Gaussian, 1st derivative, 2nd derivative). The Gaussian sums to 1; the
    derivatives' positive taps sum to 1 and negative taps to -1."""
    sd = 0.5 * W_FEAT * ppd
    r = feature_radius(ppd)
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-(x * x) / (2 * sd * sd))
    dg = -x * g
    ddg = (x * x / (sd * sd) - 1) * g
    norm = lambda h: np.where(h > 0, h / h[h > 0].sum(), h / -h[h < 0].sum())
    return np.stack([g / g.sum(), norm(dg), norm(ddg)])


@lru_cache(maxsize=16)
def _consts(ppd: float, device: torch.device):
    f32 = dict(dtype=torch.float32, device=device)
    # sRGB-linear -> YCxCz as one affine map; YCxCz -> linear RGB as its inverse (via FLIP's own XYZ2RGB matrix).
    m_in = _OPP @ np.diag(INV_ILLUM) @ RGB2XYZ
    off_in = np.array([-16.0, 0.0, 0.0])
    # YCxCz -> XYZ: Yn = (Y+16)/116, X = (Yn + Cx/500) * Xw, Z = (Yn - Cz/200) * Zw
    m_opp_inv = np.diag(ILLUM) @ np.array([[1 / 116, 1 / 500, 0.0], [1 / 116, 0.0, 0.0], [1 / 116, 0.0, -1 / 200]])
    off_opp_inv = np.diag(ILLUM) @ np.array([16 / 116, 16 / 116, 16 / 116])
    m_back = XYZ2RGB @ m_opp_inv
    off_back = XYZ2RGB @ off_opp_inv
    m_lab = np.diag(INV_ILLUM) @ RGB2XYZ  # linear RGB -> XYZ / white
    s = torch.tensor(_spatial_filters(ppd), **f32)
    f = torch.tensor(_feature_filters(ppd), **f32)
    return dict(
        # 3x3 colour matrices as 1x1 convolutions (one kernel each, bias = affine offset)
        m_in=torch.tensor(m_in, **f32).view(3, 3, 1, 1), off_in=torch.tensor(off_in, **f32),
        m_back=torch.tensor(m_back, **f32).view(3, 3, 1, 1), off_back=torch.tensor(off_back, **f32),
        m_lab=torch.tensor(m_lab, **f32).view(3, 3, 1, 1),
        s_h=s.view(4, 1, 1, -1), s_v=s.view(4, 1, -1, 1), rs=spatial_radius(ppd),
        # horizontal pass on gray: (dg, ddg, g); vertical pass on (dg_x, ddg_x, g_x, g_x) with (g, g, dg, ddg)
        f_h=f[[1, 2, 0]].reshape(3, 1, 1, -1), f_v=f[[0, 0, 1, 2]].reshape(4, 1, -1, 1), rf=feature_radius(ppd),
    )


def _conv_h(x: torch.Tensor, w: torch.Tensor, r: int) -> torch.Tensor:
    return F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), w, groups=w.shape[0] if x.shape[1] > 1 else 1)


def _conv_v(x: torch.Tensor, w: torch.Tensor, r: int) -> torch.Tensor:
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), w, groups=w.shape[0])


@torch.no_grad()
def flip_error(ref: torch.Tensor, test: torch.Tensor, ppd: float | None = None) -> torch.Tensor:
    """Per-pixel LDR-FLIP of display-space sRGB images [H, W, 3] in [0, 1]; returns [H, W] float32 in [0, 1].

    Same as flip_evaluator.evaluate(ref, test, "LDR", applyMagma=False)[0][..., 0] (default ppd 67.02)."""
    assert ref.shape == test.shape and ref.dim() == 3 and ref.shape[-1] == 3, (ref.shape, test.shape)
    # YCxCz values reach ~100: a TF32 convolution (10-bit mantissa) would be visibly off, so force full fp32 convs.
    cudnn = torch.backends.cudnn
    with cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark, deterministic=cudnn.deterministic, allow_tf32=False):
        return _flip_error(ref, test, ppd)


def _flip_error(ref: torch.Tensor, test: torch.Tensor, ppd: float | None) -> torch.Tensor:
    c = _consts(float(DEFAULT_PPD if ppd is None else ppd), ref.device)
    x = torch.stack([ref, test]).to(torch.float32).permute(0, 3, 1, 2).clamp(0.0, 1.0)  # [2, 3, H, W]
    x = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    ycxcz = F.conv2d(x, c["m_in"], c["off_in"])

    # --- colour: separable CSF (Y, Cx, Cz-a, Cz-b), clamp in linear RGB, CIELab + Hunt, HyAB, redistribute ---
    rs = c["rs"]
    h = _conv_v(_conv_h(ycxcz[:, [0, 1, 2, 2]], c["s_h"], rs), c["s_v"], rs)
    filt = torch.cat([h[:, :2], h[:, 2:3] + h[:, 3:4]], 1)
    lin = F.conv2d(filt, c["m_back"], c["off_back"]).clamp(0.0, 1.0)
    t = F.conv2d(lin, c["m_lab"])
    d = 6.0 / 29.0
    t = torch.where(t > d ** 3, t.clamp_min(d ** 3) ** (1.0 / 3.0), t / (3 * d * d) + 4.0 / 29.0)
    L = 116.0 * t[:, 1] - 16.0
    a = 0.01 * L * (500.0 * (t[:, 0] - t[:, 1]))
    b = 0.01 * L * (200.0 * (t[:, 1] - t[:, 2]))
    dE = (L[0] - L[1]).abs() + torch.sqrt((a[0] - a[1]) ** 2 + (b[0] - b[1]) ** 2)
    dE = dE ** QC
    pccmax = PC * CMAX
    color = torch.where(dE < pccmax, dE * (PT / pccmax), PT + (dE - pccmax) / (CMAX - pccmax) * (1.0 - PT))

    # --- features: edges (1st derivative) and points (2nd derivative) of the unfiltered, normalised luminance ---
    rf = c["rf"]
    gray = ycxcz[:, :1] * (1.0 / 116.0) + 16.0 / 116.0
    fh = _conv_h(gray, c["f_h"], rf)                                  # (dx, ddx, g) along x
    fv = _conv_v(fh[:, [0, 1, 2, 2]], c["f_v"], rf)                    # (dx, ddx, dy, ddy)
    edge = torch.sqrt(fv[:, 0] ** 2 + fv[:, 2] ** 2)
    point = torch.sqrt(fv[:, 1] ** 2 + fv[:, 3] ** 2)
    feat = (torch.maximum((edge[0] - edge[1]).abs(), (point[0] - point[1]).abs()) * (1.0 / math.sqrt(2.0))) ** QF
    return color ** (1.0 - feat)


@lru_cache(maxsize=8)
def _magma_lut(device: torch.device) -> torch.Tensor:
    import matplotlib
    return torch.tensor(matplotlib.colormaps["magma"](np.arange(256), bytes=True)[:, :3], dtype=torch.uint8, device=device)


@torch.no_grad()
def magma_rgb(err: torch.Tensor, vmax: float = 1.0) -> torch.Tensor:
    """matplotlib 'magma' of err clamped to [0, vmax] / vmax, as [H, W, 3] uint8 on err's device (same LUT index
    rule as matplotlib: floor(x * 256), 1.0 -> 255)."""
    x = err.to(torch.float32).clamp(0.0, float(vmax)) / float(vmax)
    idx = (x * 256.0).long().clamp_(0, 255)
    return _magma_lut(err.device)[idx]
