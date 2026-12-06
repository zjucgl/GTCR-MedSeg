"""Scalar GTCR on a 3D tile, optionally restricted to valid geometry."""

import math

import numpy as np
import torch
import triton
import triton.language as tl

from . import _cuda
from . import tensor_group_wiener as g


@triton.jit
def _neighbors(
    D,
    G,
    V,
    E,
    NZ: tl.constexpr,
    NY: tl.constexpr,
    NX: tl.constexpr,
    SZ: tl.constexpr,
    SY: tl.constexpr,
    SX: tl.constexpr,
    B: tl.constexpr,
):
    ref = tl.program_id(0)
    z = ref // (NY * NX)
    y = ref // NX % NY
    x = ref % NX
    i = tl.arange(0, B)
    zz = z + i // 169 - 6
    yy = y + i // 13 % 13 - 6
    xx = x + i % 13 - 6
    n = (zz * NY + yy) * NX + xx
    live = (
        (i < 2197)
        & (zz >= 0)
        & (yy >= 0)
        & (xx >= 0)
        & (zz < NZ)
        & (yy < NY)
        & (xx < NX)
        & (n != ref)
    )
    # Last anchor on each axis can be off-stride.
    live = (
        live
        & (tl.abs(tl.minimum(4 * z, SZ - 8) - tl.minimum(4 * zz, SZ - 8)) <= 24)
        & (tl.abs(tl.minimum(4 * y, SY - 8) - tl.minimum(4 * yy, SY - 8)) <= 24)
        & (tl.abs(tl.minimum(4 * x, SX - 8) - tl.minimum(4 * xx, SX - 8)) <= 24)
    )
    if E is not None:
        live = live & tl.load(E + n, mask=live, other=0).to(tl.int1)
    dist = tl.full((B,), 0, tl.float64)
    for k in tl.static_range(27):
        v = tl.load(D + k * NZ * NY * NX + n, mask=live, other=0.0) - tl.load(
            D + k * NZ * NY * NX + ref
        )
        dist += v * v
    dist = tl.where(live, dist, float("inf"))
    tl.store(G + ref * 8, ref)
    tl.store(V + ref * 8, 0.0)
    for k in tl.static_range(1, 8):
        val = tl.min(dist, 0)
        slot = tl.min(tl.where(dist == val, i, 2147483647), 0)
        other = (
            ((z + slot // 169 - 6) * NY + y + slot // 13 % 13 - 6) * NX
            + x
            + slot % 13
            - 6
        )
        tl.store(G + ref * 8 + k, tl.where(val < float("inf"), other, ref))
        tl.store(V + ref * 8 + k, val)
        dist = tl.where(i == slot, float("inf"), dist)


@triton.jit
def _blend(
    X,
    R,
    W,
    Y,
    E,
    NZ: tl.constexpr,
    NY: tl.constexpr,
    NX: tl.constexpr,
    Z: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    A: tl.constexpr,
    C: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    z = i // (H * S)
    y = i // S % H
    x = i % S
    lz = tl.where(z >= Z - 8, NZ - 1, z // 4)
    ly = tl.where(y >= H - 8, NY - 1, y // 4)
    lx = tl.where(x >= S - 8, NX - 1, x // 4)
    acc = tl.full((B,), 0, tl.float64)
    den = tl.full((B,), 0, tl.float64)
    for az in tl.static_range(3):
        pz = lz - az
        dz = z - tl.minimum(pz * 4, Z - 8)
        for ay in tl.static_range(3):
            py = ly - ay
            dy = y - tl.minimum(py * 4, H - 8)
            for ax in tl.static_range(3):
                px = lx - ax
                dx = x - tl.minimum(px * 4, S - 8)
                keep = (
                    (i < Z * H * S)
                    & (pz >= 0)
                    & (py >= 0)
                    & (px >= 0)
                    & (dz < 8)
                    & (dy < 8)
                    & (dx < 8)
                )
                if E is not None:
                    keep = keep & tl.load(
                        E + (pz * NY + py) * NX + px, mask=keep, other=0
                    ).to(tl.int1)
                off = (dz * 8 + dy) * 8 + dx
                wt = tl.load(W + off, mask=keep, other=0.0)
                val = tl.load(
                    R + ((pz * NY + py) * NX + px) * 512 + off, mask=keep, other=0.0
                )
                acc += val * wt
                den += wt
    raw = tl.load(X + i, i < Z * H * S, 0).to(tl.float64)
    tl.store(
        Y + i,
        raw
        + A * tl.minimum(C, tl.maximum(-C, tl.where(den > 0, acc / den - raw, 0.0))),
        i < Z * H * S,
    )


def _patches(x, axes):
    return (
        x.unfold(0, 8, 1)
        .unfold(1, 8, 1)
        .unfold(2, 8, 1)[axes[0][:, None, None], axes[1][None, :, None], axes[2]]
        .reshape(-1, 8, 8, 8)
    )


def _dct(x, D):
    for eq in ("ia,nabc->nibc", "jb,nibc->nijc", "kc,nijc->nijk"):
        x = torch.einsum(eq, D, x)
    return x


@torch.no_grad()
def restore_tile(image, valid_geometry):
    device = torch.device("cuda:0")
    raw = torch.as_tensor(np.ascontiguousarray(image), device=device)
    axes = [torch.as_tensor(g._starts(n, 4), device=device) for n in image.shape]
    sizes = tuple(map(len, axes))
    count = math.prod(sizes)
    if count < 64:
        return image.copy()
    obs = _patches(raw, axes).double()
    flag = None
    eligible = obs
    if not valid_geometry.all():
        mask = torch.as_tensor(np.ascontiguousarray(valid_geometry), device=device)
        flag = _patches(mask, axes).reshape(count, -1).all(1)
        eligible = obs[flag]
        if len(eligible) < 64:
            return image.copy()

    # Parseval permits ranking patch energies before the DCT.
    centered = eligible - eligible.mean((1, 2, 3), keepdim=True)
    energy = centered.square().sum((1, 2, 3))
    weak_count = max(64, int(0.2 * len(eligible)))
    order = torch.argsort(energy, stable=True)
    if energy[order[weak_count // 2]].item() == 0:
        return image.copy()
    tied = False
    if weak_count < len(eligible):
        low, high = energy[order[weak_count - 1 : weak_count + 1]].tolist()
        tied = high - low <= 1e-10 * high
    basis = torch.as_tensor(g._D, device=device)
    if tied:
        # DCT rounding can change which patches fall on the noise-estimation cutoff.
        spectrum = g.estimate_noise_spectrum(image, valid_geometry)
        variance = float(spectrum.sum() / 511)
    else:
        weak = (
            _dct(centered[order[:weak_count]], basis).reshape(weak_count, 512).square()
        )
        spectrum = torch.quantile(weak, 0.5, dim=0) / g.CHI2_1_MEDIAN
        variance = (spectrum[1:].sum() / 511).item()
    if variance == 0:
        return image.copy()

    pilot = _cuda.smooth(raw) if flag is None else _cuda.masked_pilot(raw, flag, sizes)
    pp = _patches(pilot, axes)
    mean = pp.mean((1, 2, 3))
    ac = _dct(pp - mean[:, None, None, None], basis[:3]).reshape(count, 27)
    descriptors = torch.cat(
        (mean[:, None], ac[:, 1:] / math.sqrt(512)), dim=1
    ).T.contiguous()
    groups = torch.empty((count, 8), dtype=torch.int64, device=device)
    distances = torch.empty_like(groups, dtype=torch.float64)
    _neighbors[(count,)](
        descriptors,
        groups,
        distances,
        flag,
        *sizes,
        *image.shape,
        4096,
        num_warps=8,
        enable_fp_fusion=False,
    )
    refs = _cuda.group_references(
        obs.reshape(count, 512), pp.reshape(count, 512), groups, distances, variance
    )
    window = torch.as_tensor(g._window(2.0), device=device)
    out = torch.empty_like(raw)
    _blend[(triton.cdiv(raw.numel(), 128),)](
        raw,
        refs,
        window,
        out,
        flag,
        *sizes,
        *image.shape,
        0.25,
        40.0,
        128,
        enable_fp_fusion=False,
    )
    return out.cpu().numpy()
