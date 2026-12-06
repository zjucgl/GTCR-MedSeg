"""FP64 Gaussian pilots and group-axis Wiener shrinkage on CUDA."""

from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _gauss(X, Y, W, N, L, STRIDE, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    coord = i // STRIDE % L
    base = i - coord * STRIDE
    v = tl.load(X + i, i < N, 0).to(tl.float64) * tl.load(W + 4)
    for j in tl.static_range(4):
        k = 4 - j
        left = tl.load(X + base + tl.maximum(coord - k, 0) * STRIDE, i < N, 0).to(
            tl.float64
        )
        right = tl.load(X + base + tl.minimum(coord + k, L - 1) * STRIDE, i < N, 0).to(
            tl.float64
        )
        v += (left + right) * tl.load(W + j)
    tl.store(Y + i, v, i < N)


@lru_cache(maxsize=1)
def _gaussian_weights(device):
    w = np.exp(-0.5 * np.arange(-4, 5, dtype=np.float64) ** 2)
    return torch.as_tensor(w / w.sum(), device=device)


def smooth(x):
    stride = x.numel()
    for length in x.shape:
        stride //= length
        out = torch.empty(x.shape, dtype=torch.float64, device=x.device)
        _gauss[(triton.cdiv(x.numel(), 256),)](
            x,
            out,
            _gaussian_weights(x.device),
            x.numel(),
            length,
            stride,
            256,
            enable_fp_fusion=False,
        )
        x = out
    return x


@triton.jit
def _cover(FLAGS, OUT, NZ, NY, NX, Z, Y, X, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    z = i // (Y * X)
    y = i // X % Y
    x = i % X
    lz = tl.where(z >= Z - 8, NZ - 1, z // 4)
    ly = tl.where(y >= Y - 8, NY - 1, y // 4)
    lx = tl.where(x >= X - 8, NX - 1, x // 4)
    ok = tl.full((B,), 0, tl.int1)
    for a in tl.static_range(3):
        pz = lz - a
        dz = z - tl.minimum(pz * 4, Z - 8)
        for b in tl.static_range(3):
            py = ly - b
            dy = y - tl.minimum(py * 4, Y - 8)
            for c in tl.static_range(3):
                px = lx - c
                dx = x - tl.minimum(px * 4, X - 8)
                inside = (
                    (i < Z * Y * X)
                    & (pz >= 0)
                    & (py >= 0)
                    & (px >= 0)
                    & (dz < 8)
                    & (dy < 8)
                    & (dx < 8)
                )
                ok |= tl.load(FLAGS + (pz * NY + py) * NX + px, inside, 0).to(tl.int1)
    tl.store(OUT + i, ok, i < Z * Y * X)


def masked_pilot(raw, flag, sizes):
    covered = torch.empty_like(raw, dtype=torch.bool)
    _cover[(triton.cdiv(raw.numel(), 128),)](flag, covered, *sizes, *raw.shape, 128)
    return torch.where(
        covered,
        smooth(torch.where(covered, raw, 0.0)) / smooth(covered).clamp_min(1e-30),
        0.0,
    )


@triton.jit
def _shrink(OBS, PIL, IDX, C, BAS, PV, OUT, V: tl.constexpr, B: tl.constexpr):
    j = tl.program_id(0)
    v = tl.program_id(1) * B + tl.arange(0, B)
    k = tl.arange(0, 8)
    idx = tl.load(IDX + j * 8 + k)
    weight = tl.load(C + j * 8 + k)
    av = weight / tl.sum(weight, 0)
    root = tl.sqrt(weight)
    obs = tl.load(OBS + idx[:, None] * V + v[None, :])
    pil = tl.load(PIL + idx[:, None] * V + v[None, :])
    mx = tl.sum(obs * av[:, None], 0)
    mp = tl.sum(pil * av[:, None], 0)
    cx = (obs - mx[None, :]) * root[:, None]
    cp = (pil - mp[None, :]) * root[:, None]
    detail = tl.full((B,), 0, tl.float64)
    for mode in tl.static_range(8):
        q = tl.load(BAS + j * 64 + k * 8 + mode)
        # Coordinates in the pilot eigenbasis, with FP64 gain.
        a = tl.sum(q[:, None] * cx, 0)
        b = tl.sum(q[:, None] * cp, 0)
        var = tl.load(PV + j * 8 + mode)
        power = b * b
        scale = tl.maximum(power, var)
        scale = tl.where(scale > 0, scale, 1.0)
        power = power / scale
        var = var / scale
        den = power + var
        detail += tl.load(BAS + j * 64 + mode) * (
            power / tl.where(den > 0, den, 1.0) * a
        )
    alone = tl.sum((weight > 0).to(tl.int32), 0) == 1
    orig = tl.load(OBS + tl.load(IDX + j * 8) * V + v)
    tl.store(OUT + j * V + v, tl.where(alone, orig, mx + detail))


def _shrink_batch(obs, pp, idx, c, basis, pv):
    out = torch.empty((len(idx), obs.shape[1]), dtype=obs.dtype, device=obs.device)
    _shrink[(len(idx), obs.shape[1] // 64)](
        obs,
        pp,
        idx,
        c,
        basis.contiguous(),
        pv.contiguous(),
        out,
        obs.shape[1],
        64,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def group_references(observed, pilot, groups, distances, variance):
    """Estimate each reference patch in its similarity-weighted group eigenbasis."""
    confidence = torch.exp(-distances / (2 * variance))
    eye = torch.eye(8, dtype=observed.dtype, device=observed.device)[None]
    result = torch.empty_like(observed)
    for start in range(0, len(groups), 4096):
        section = slice(start, start + 4096)
        idx, weights = groups[section], confidence[section]
        average = weights / weights.sum(1, keepdim=True)
        root = weights.sqrt()
        patches = pilot[idx]
        mean = torch.einsum("bk,bkv->bv", average, patches)
        centered = root[..., None] * (patches - mean[:, None])
        _, basis = torch.linalg.eigh(centered @ centered.transpose(1, 2))
        projection = basis.transpose(1, 2) @ (
            root[..., None] * (eye - average[:, None, :])
        )
        projected_variance = variance * projection.square().sum(2)
        result[section] = _shrink_batch(
            observed, pilot, idx, weights, basis, projected_variance
        )
    return result
