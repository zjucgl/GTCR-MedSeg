"""Restore one scalar ultrasound plane with the same mask, lattice and FP64 group basis."""

import numpy as np
import torch
import triton
import triton.language as tl
from scipy import ndimage

from . import _cuda
from . import tensor_group_wiener as g
from .tensor_group_wiener_2d import restore as restore_cpu


@triton.jit
def _near(
    D, F, G, V, NY: tl.constexpr, NX: tl.constexpr, Y: tl.constexpr, X: tl.constexpr
):
    j = tl.program_id(0)
    i = tl.arange(0, 256)
    y = j // NX
    x = j % NX
    yy = y + i // 13 - 6
    xx = x + i % 13 - 6
    k = yy * NX + xx
    use = (i < 169) & (yy >= 0) & (xx >= 0) & (yy < NY) & (xx < NX) & (k != j)
    use = (
        use
        & (tl.abs(tl.minimum(yy * 4, Y - 8) - tl.minimum(y * 4, Y - 8)) <= 24)
        & (tl.abs(tl.minimum(xx * 4, X - 8) - tl.minimum(x * 4, X - 8)) <= 24)
    )
    use = use & tl.load(F + k, use, 0).to(tl.int1)
    e = tl.full((256,), 0, tl.float64)
    for f in tl.static_range(9):
        d = tl.load(D + f * NY * NX + k, use, 0) - tl.load(D + f * NY * NX + j)
        e += d * d
    e = tl.where(use, e, float("inf"))
    tl.store(G + 8 * j, j)
    tl.store(V + 8 * j, 0.0)
    for f in tl.static_range(1, 8):
        v = tl.min(e, 0)
        slot = tl.min(tl.where(e == v, i, 2147483647), 0)
        tl.store(
            G + 8 * j + f,
            tl.where(
                v < float("inf"), (y + slot // 13 - 6) * NX + x + slot % 13 - 6, j
            ),
        )
        tl.store(V + 8 * j + f, v)
        e = tl.where(i == slot, float("inf"), e)


@triton.jit
def _fold(
    R,
    W,
    F,
    RAW,
    O,
    NY: tl.constexpr,
    NX: tl.constexpr,
    Y: tl.constexpr,
    X: tl.constexpr,
    COVER: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    y = i // X
    x = i % X
    ly = tl.where(y >= Y - 8, NY - 1, y // 4)
    lx = tl.where(x >= X - 8, NX - 1, x // 4)
    total = tl.full((B,), 0, tl.float64)
    den = tl.full((B,), 0, tl.float64)
    for ay in tl.static_range(3):
        py = ly - ay
        dy = y - tl.minimum(4 * py, Y - 8)
        for ax in tl.static_range(3):
            px = lx - ax
            dx = x - tl.minimum(4 * px, X - 8)
            p = py * NX + px
            ok = (i < Y * X) & (py >= 0) & (px >= 0) & (dy < 8) & (dx < 8)
            ok = ok & tl.load(F + p, ok, 0).to(tl.int1)
            w = tl.load(W + dy * 8 + dx, ok, 0)
            den += w
            if not COVER:
                total += w * tl.load(R + p * 64 + dy * 8 + dx, ok, 0.0)
    if COVER:
        tl.store(O + i, den > 0, i < Y * X)
    else:
        raw = tl.load(RAW + i, i < Y * X, 0.0).to(tl.float64)
        yhat = raw + 0.25 * tl.maximum(
            -0.16, tl.minimum(0.16, total / tl.maximum(den, 1e-30) - raw)
        )
        tl.store(
            O + i,
            tl.maximum(0.0, tl.minimum(1.0, tl.where(den > 0, yhat, raw))),
            i < Y * X,
        )


@torch.no_grad()
def restore(x):
    h, w = x.shape
    axes = [torch.as_tensor(g._starts(d, 4), device="cuda") for d in x.shape]
    ny, nx = map(len, axes)

    def patch(t):
        return (
            t.unfold(0, 8, 1)
            .unfold(1, 8, 1)[axes[0][:, None], axes[1]]
            .reshape(-1, 8, 8)
        )

    raw = torch.as_tensor(np.ascontiguousarray(x), device="cuda")
    support = ndimage.binary_fill_holes(x > 0)
    flag = patch(torch.as_tensor(support, device="cuda")).reshape(-1, 64).all(1)
    obs = patch(raw).double()
    good = obs[flag]
    n = len(good)
    if n < 64:
        return x.copy()
    D = torch.as_tensor(g._D, device="cuda")
    coeff = (D @ (good - good.mean((1, 2), keepdims=True))) @ D.T
    energy = coeff.square().sum((1, 2))
    order = torch.argsort(energy, stable=True)
    nw = max(64, int(0.2 * n))
    if energy[order[nw // 2]].item() == 0:
        return x.copy()
    if (
        nw < n
        and energy[order[nw]] - energy[order[nw - 1]] <= 1e-10 * energy[order[nw]]
    ):
        return np.clip(restore_cpu(x, support), 0, 1)
    var = torch.quantile(coeff[order[:nw]].reshape(nw, 64).square(), 0.5, dim=0)[
        1:
    ].sum() / (g.CHI2_1_MEDIAN * 63)
    if var.item() == 0:
        return x.copy()
    win = np.exp(-((np.arange(8) - 3.5) ** 2) / 8.0)
    window = torch.as_tensor(win[:, None] * win[None, :], device="cuda")
    covered = torch.empty_like(raw, dtype=torch.bool)
    launch = (triton.cdiv(raw.numel(), 128),)
    _fold[launch](
        raw, window, flag, raw, covered, ny, nx, h, w, True, 128, enable_fp_fusion=False
    )
    pilot = torch.where(
        covered,
        _cuda.smooth(torch.where(covered, raw, 0.0))
        / _cuda.smooth(covered).clamp_min(1e-30),
        0.0,
    )
    pp = patch(pilot)
    means = pp.mean((1, 2))
    desc = ((D[:3] @ (pp - means[:, None, None])) @ D[:3].T).reshape(-1, 9)
    desc = torch.cat((means[:, None], desc[:, 1:] / 8), 1).T.contiguous()
    n = nx * ny
    groups = torch.empty((n, 8), dtype=torch.int64, device="cuda")
    dist = torch.empty_like(groups, dtype=torch.float64)
    _near[(n,)](desc, flag, groups, dist, ny, nx, h, w, enable_fp_fusion=False)
    refs = _cuda.group_references(
        obs.reshape(n, 64), pp.reshape(n, 64), groups, dist, var
    )
    out = torch.empty_like(raw)
    _fold[launch](
        refs, window, flag, raw, out, ny, nx, h, w, False, 128, enable_fp_fusion=False
    )
    return out.cpu().numpy()
