"""2D patch grouping and restoration for grayscale images."""
from itertools import product

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage
from scipy.fft import dctn

from .tensor_group_wiener import (
    PATCH, CHI2_1_MEDIAN, _group_reference_wiener, _masked_filter,
    _match_groups, _starts,
)


def _extract(image):
    grid = tuple(_starts(n, 4) for n in image.shape)
    patches = sliding_window_view(image, (PATCH, PATCH))[np.ix_(*grid)]
    return np.ascontiguousarray(patches.reshape(-1, PATCH, PATCH)), grid


def _overlap_add(patches, weights, grid, shape):
    grid_shape = tuple(len(axis) for axis in grid)
    patches = patches.reshape(*grid_shape, PATCH, PATCH)
    weights = weights.reshape(*grid_shape, PATCH, PATCH)
    total, denominator = np.zeros(shape, np.float64), np.zeros(shape, np.float64)
    for y, x in product(range(PATCH), repeat=2):
        index = np.ix_(grid[0] + y, grid[1] + x)
        weight = weights[..., y, x]
        total[index] += weight * patches[..., y, x]
        denominator[index] += weight
    return total, denominator


def _local_group_power(patches, groups, confidence):
    """Robust HH power pooled within the existing matched groups.

    Nonoverlapping 2x2 Haar HH coefficients have unit noise gain and reject
    axis-aligned steps. Texture and correlated noise can still bias this proxy.
    Matching and confidence retain the original global-power calculation.
    """
    hh = (patches[:, 0::2, 0::2] - patches[:, 0::2, 1::2]
          - patches[:, 1::2, 0::2] + patches[:, 1::2, 1::2]) / 2.
    squared = hh.reshape(len(patches), -1)[groups] ** 2
    squared = np.where(confidence[..., None] > 0, squared, np.nan)
    return np.nanmedian(squared.reshape(len(groups), -1), axis=1) / CHI2_1_MEDIAN


def restore(image, valid_geometry=None, *, alpha=.25, residual_bound=.16, noise_model="scalar"):
    """Restore a finite FP32 plane without labels, resampling, or a log transform."""
    x = np.asarray(image)
    valid = np.ones(x.shape, bool) if valid_geometry is None else np.asarray(valid_geometry)
    patches, grid = _extract(x)
    geometry, _ = _extract(valid)
    eligible = geometry.reshape(len(geometry), -1).all(1)
    count = int(eligible.sum())
    if count < 64:
        return x.copy()
    observed = patches[eligible].astype(np.float64)
    coefficients = dctn(observed - observed.mean((1, 2), keepdims=True), axes=(1, 2), norm="ortho")
    energy = np.sum(coefficients ** 2, axis=(1, 2))
    weak = np.argsort(energy)[:max(int(.2 * count), 64)]
    spectrum = np.median(coefficients[weak] ** 2, axis=0) / CHI2_1_MEDIAN
    spectrum[0, 0] = 0.
    variance = float(spectrum.sum() / (PATCH ** 2 - 1))
    if variance == 0:
        return x.copy()
    gaussian = np.exp(-((np.arange(PATCH) - (PATCH - 1) / 2.) ** 2) / 8.)
    weights = eligible[:, None, None] * (gaussian[:, None] * gaussian[None, :])
    _, denominator = _overlap_add(np.zeros_like(patches), weights, grid, x.shape)
    covered = denominator > 0
    pilot = _masked_filter(x.astype(np.float64), covered, ndimage.gaussian_filter, 1., mode="nearest")
    pilot_patches, _ = _extract(pilot)
    pilot_patches = pilot_patches[eligible]
    mean = pilot_patches.mean((1, 2))
    coefficients = dctn(pilot_patches - mean[:, None, None], axes=(1, 2), norm="ortho")[:, :3, :3]
    descriptors = np.concatenate((mean[:, None], coefficients.reshape(count, 9)[:, 1:] / PATCH), axis=1)
    coordinates = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 2)[eligible]
    groups, confidence = _match_groups(descriptors, coordinates, variance)
    local_power = _local_group_power(observed, groups, confidence) if noise_model == "group_local" else None
    observed, pilot_patches = observed.reshape(count, -1), pilot_patches.reshape(count, -1)
    restored = patches.astype(np.float64)
    references = np.flatnonzero(eligible)
    for start in range(0, count, 128):
        end = min(count, start + 128)
        restored[references[start:end]] = _group_reference_wiener(
            observed[groups[start:end]], pilot_patches[groups[start:end]], confidence[start:end],
            variance if local_power is None else local_power[start:end],
            noise_spectrum=spectrum if noise_model == "dct" else None,
        ).reshape(-1, PATCH, PATCH)
    total, denominator = _overlap_add(restored, weights, grid, x.shape)
    residual = total / np.maximum(denominator, 1e-30) - x
    output = (x.astype(np.float64) + alpha * np.clip(residual, -residual_bound, residual_bound)).astype(np.float32)
    output[~covered] = x[~covered]
    return output
