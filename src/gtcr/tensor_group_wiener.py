"""Local patch grouping and group-mode Wiener restoration in 3D."""
import math
from itertools import product

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage
from scipy.fft import dctn, idctn
from scipy.spatial import cKDTree

PATCH = 8
CHI2_1_MEDIAN = 0.45493642311957283


def _masked_filter(values, valid, function, *args, **kwargs):
    if valid.all():
        return function(values, *args, **kwargs)
    numerator = function(np.where(valid, values, 0.0), *args, **kwargs)
    denominator = function(valid.astype(np.float64), *args, **kwargs)
    return np.where(valid, numerator / np.maximum(denominator, 1e-30), 0.0)


def _dct_matrix(n=PATCH):
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    d = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    d[0] /= np.sqrt(2.0)
    return d


_D = _dct_matrix()


def _starts(length, stride):
    values = list(range(0, length - PATCH + 1, stride))
    if values[-1] != length - PATCH:
        values.append(length - PATCH)
    return np.asarray(values)


def _extract(volume, stride):
    grid = tuple(_starts(n, stride) for n in volume.shape)
    view = sliding_window_view(volume, (PATCH,) * 3)[np.ix_(*grid)]
    return np.ascontiguousarray(view.reshape(-1, PATCH, PATCH, PATCH)), grid


def _patch_coverage(valid, stride):
    if min(valid.shape) < PATCH:
        return np.zeros(valid.shape, bool)
    if valid.all():
        return np.ones(valid.shape, bool)
    patches, grid = _extract(valid.astype(np.uint8), stride)
    eligible = patches.reshape(len(patches), -1).all(axis=1)
    eligible = eligible.reshape(tuple(len(axis) for axis in grid))
    covered = np.zeros(valid.shape, bool)
    for offsets in product(range(PATCH), repeat=3):
        index = np.ix_(*(axis + offset for axis, offset in zip(grid, offsets)))
        covered[index] |= eligible
    return covered


def _overlap_add(values, weights, grid, shape):
    sz, sy, sx = grid
    n = (len(sz), len(sy), len(sx))
    # Offset-major storage avoids repeatedly walking patch-sized memory strides.
    vals = np.ascontiguousarray(values.reshape(*n, PATCH, PATCH, PATCH).transpose(3, 4, 5, 0, 1, 2))
    w = np.ascontiguousarray(weights.reshape(*n, PATCH, PATCH, PATCH).transpose(3, 4, 5, 0, 1, 2))
    acc = np.zeros(shape, np.float64)
    den = np.zeros(shape, np.float64)
    steps = tuple(int(axis[1] - axis[0]) if len(axis) > 1 else 1 for axis in grid)
    regular = all(step > 0 and np.all(np.diff(axis) == step) for axis, step in zip(grid, steps))
    for a in range(PATCH):
        for b in range(PATCH):
            for c in range(PATCH):
                # Regular grids use views instead of advanced-index gather/scatter.
                # Keep the same offset order and arithmetic for exact accumulation.
                idx = (tuple(slice(int(axis[0]) + offset, int(axis[-1]) + offset + 1, step)
                             for axis, offset, step in zip(grid, (a, b, c), steps)) if regular
                       else np.ix_(sz + a, sy + b, sx + c))
                wv = w[a, b, c]
                acc[idx] += wv * vals[a, b, c]
                den[idx] += wv
    return acc, den


def _dct3(p):
    return dctn(np.asarray(p, dtype=np.float64), axes=(-3, -2, -1), norm="ortho", workers=1)


def _window(sigma):
    c = (PATCH - 1) / 2.0
    g = np.exp(-((np.arange(PATCH) - c) ** 2) / (2 * sigma ** 2))
    window = g[:, None, None] * g[None, :, None] * g[None, None, :]
    return window


def estimate_noise_spectrum(x, valid, quantile=0.2, stride=4):
    P, _ = _extract(x, stride)
    V, _ = _extract(valid.astype(np.uint8), stride)
    P = P[V.reshape(len(V), -1).all(1)].astype(np.float64)
    C = _dct3(P - P.mean((1, 2, 3), keepdims=True))
    energy = (C ** 2).sum((1, 2, 3))
    weak = np.argsort(energy)[:max(int(quantile * len(C)), 64)]
    S = np.median(C[weak] ** 2, axis=0) / CHI2_1_MEDIAN
    S[0, 0, 0] = 0.0
    return S


def _group_reference_wiener(observed, pilot, confidence, noise_variance, *, noise_spectrum=None):
    """Restore self (member0) with complete group and spatial bases.

    Arrays have shape B,K,V; confidence is B,K with self exactly1. Spatial
    dimensions use the identity by default or a full DCT with frequency noise
    power. Scalar noise_variance may also be a B-vector of group powers.
    Weighted centering is applied to the noise covariance in both cases.
    """
    weights = confidence / confidence.sum(1, keepdims=True)
    root = np.sqrt(confidence)
    mean_x = np.einsum("bk,bkv->bv", weights, observed)
    mean_p = np.einsum("bk,bkv->bv", weights, pilot)
    centered_x = root[..., None] * (observed - mean_x[:, None])
    centered_p = root[..., None] * (pilot - mean_p[:, None])
    covariance = centered_p @ centered_p.swapaxes(1, 2)
    _, basis = np.linalg.eigh(covariance)
    core_x = basis.swapaxes(1, 2) @ centered_x
    core_p = basis.swapaxes(1, 2) @ centered_p
    centering = np.eye(observed.shape[1])[None] - weights[:, None, :]
    operator = root[..., None] * centering
    projected_noise = basis.swapaxes(1, 2) @ operator
    factor = np.sum(projected_noise ** 2, axis=2)
    if noise_spectrum is None:
        power = np.asarray(noise_variance)
        variance = (power[:, None] if power.ndim else power) * factor
        denominator = core_p ** 2 + variance[..., None]
        gain = np.divide(core_p ** 2, denominator, out=np.zeros_like(core_p), where=denominator > 0)
        reference = mean_x + np.einsum("bk,bkv->bv", basis[:, 0], gain * core_x)
    else:
        shape = core_x.shape
        spatial_shape = noise_spectrum.shape
        axes = tuple(range(1, len(spatial_shape) + 1))
        core_x = dctn(core_x.reshape(-1, *spatial_shape), axes=axes, norm="ortho").reshape(shape)
        core_p = dctn(core_p.reshape(-1, *spatial_shape), axes=axes, norm="ortho").reshape(shape)
        variance = factor[..., None] * noise_spectrum.reshape(1, 1, -1)
        power = core_p ** 2
        # Zero estimated noise must retain that coefficient, including DC.
        gain = np.divide(power, power + variance, out=np.ones_like(power), where=variance > 0)
        detail = np.einsum("bk,bkv->bv", basis[:, 0], gain * core_x)
        reference = mean_x + idctn(detail.reshape(-1, *spatial_shape), axes=axes,
                                   norm="ortho").reshape(mean_x.shape)
    alone = np.count_nonzero(confidence[:, 1:], axis=1) == 0
    if noise_spectrum is None:
        alone |= np.asarray(noise_variance) == 0
    reference[alone] = observed[alone, 0]
    return reference


def _match_groups(descriptors, coordinates, noise_variance, chunk=32):
    """Bounded local searches; never allocate the all-patch distance matrix."""
    count = len(coordinates)
    groups = np.repeat(np.arange(count)[:, None], 8, axis=1)
    confidence = np.zeros((count, 8), np.float64)
    confidence[:, 0] = 1.
    tree = cKDTree(coordinates)
    for start in range(0, count, chunk):
        nearby = tree.query_ball_point(coordinates[start:start + chunk], r=24, p=np.inf, workers=1,
                                       return_sorted=True)
        for offset, candidates in enumerate(nearby):
            index = start + offset
            candidates = np.asarray([item for item in candidates if item != index], dtype=np.int64)
            if not len(candidates):
                continue
            distance = np.sum((descriptors[candidates] - descriptors[index]) ** 2, axis=1)
            chosen = np.argsort(distance, kind="stable")[:7]
            size = len(chosen)
            groups[index, 1:1 + size] = candidates[chosen]
            confidence[index, 1:1 + size] = np.exp(-distance[chosen] / (2 * noise_variance))
    return groups, confidence


def restore(observed_hu, valid_geometry=None, *, alpha=.25, residual_bound_hu=40., noise_model="scalar"):
    """Restore a float32 HU block on its original grid."""
    x = np.asarray(observed_hu)
    valid = np.ones(x.shape, bool) if valid_geometry is None else np.asarray(valid_geometry)
    patches, grid = _extract(x, 4)
    geometry, _ = _extract(valid.astype(np.uint8), 4)
    eligible = geometry.reshape(len(geometry), -1).all(1)
    count = int(eligible.sum())
    if count < 64:
        return x.copy()
    spectrum = estimate_noise_spectrum(x, valid)
    variance = float(spectrum.sum() / (spectrum.size - 1))
    if variance == 0:
        return x.copy()
    window = _window(2.)
    weights = eligible[:, None, None, None] * window[None]
    covered = _patch_coverage(valid, 4)
    pilot = _masked_filter(x.astype(np.float64), covered, ndimage.gaussian_filter, 1., mode="nearest")
    pilot_patches, _ = _extract(pilot, 4)
    observed_patches = patches[eligible].reshape(count, -1).astype(np.float64)
    pilot_patches = pilot_patches[eligible].astype(np.float64)
    mean = pilot_patches.mean((1, 2, 3))
    coefficients = _dct3(pilot_patches - mean[:, None, None, None])[:, :3, :3, :3].reshape(count, 27)
    descriptors = np.concatenate((mean[:, None], coefficients[:, 1:] / math.sqrt(PATCH ** 3)), axis=1)
    positions = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)[eligible]
    groups, confidence = _match_groups(descriptors, positions, variance)
    pilot_flat = pilot_patches.reshape(count, -1)
    restored = patches.astype(np.float64)
    references = np.flatnonzero(eligible)
    for start in range(0, count, 128):
        end = min(count, start + 128)
        restored[references[start:end]] = _group_reference_wiener(
            observed_patches[groups[start:end]], pilot_flat[groups[start:end]], confidence[start:end], variance,
            noise_spectrum=spectrum if noise_model == 'dct' else None,
        ).reshape(-1, PATCH, PATCH, PATCH)
    accumulation, denominator = _overlap_add(restored, weights, grid, x.shape)
    estimate = accumulation / np.maximum(denominator, 1e-30)
    residual = estimate - x
    if residual_bound_hu is not None:
        residual = np.clip(residual, -residual_bound_hu, residual_bound_hu)
    output = x.astype(np.float64) + alpha * residual
    output[~covered] = x[~covered]
    output = output.astype(np.float32)
    return output
