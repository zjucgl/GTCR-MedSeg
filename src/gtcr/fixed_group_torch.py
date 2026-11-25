"""FP64 Torch implementation of the 3D group-mode Wiener operator."""
import math
from contextlib import nullcontext
from threading import BoundedSemaphore

import numpy as np
from scipy import ndimage
import torch

from .tensor_group_wiener import (
    PATCH, _D, _dct3, _extract, _masked_filter, _overlap_add, _patch_coverage,
    _window, estimate_noise_spectrum,
)


# Limit concurrent GPU patch banks while CPU tile work overlaps.
_CUDA_STAGE = BoundedSemaphore(4)


def _spatial_dct(values, *, inverse=False):
    matrix = torch.as_tensor(_D.T if inverse else _D, dtype=values.dtype, device=values.device)
    block = values.reshape(-1, PATCH, PATCH, PATCH)
    for equation in ("ia,nabc->nibc", "jb,nabc->najc", "kc,nabc->nabk"):
        block = torch.einsum(equation, matrix, block)
    return block.reshape(values.shape)


def _reference_chunk(observed, pilot, groups, confidence, basis, projected_variance, noise_spectrum=None):
    """Compute one chunk of fixed group reference patches."""
    c = confidence
    average = c / c.sum(1, keepdim=True)
    root = c.sqrt()
    x, p = observed[groups], pilot[groups]
    mean_x = torch.einsum("bk,bkv->bv", average, x)
    mean_p = torch.einsum("bk,bkv->bv", average, p)
    cx = basis.transpose(1, 2) @ (root[..., None] * (x - mean_x[:, None]))
    cp = basis.transpose(1, 2) @ (root[..., None] * (p - mean_p[:, None]))
    if noise_spectrum is not None:
        cx, cp = _spatial_dct(cx), _spatial_dct(cp)
    power = cp.square()
    variance = projected_variance[..., None]
    if noise_spectrum is not None:
        variance = variance * noise_spectrum
    # Rescale both terms together to avoid subnormal division.
    scale = torch.maximum(power, variance)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    power, variance = power / scale, variance / scale
    denominator = power + variance
    # Zero-power, zero-variance modes have zero gain.
    gain = power / torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    if noise_spectrum is not None:
        gain = torch.where(variance > 0, gain, torch.ones_like(gain))
    detail = torch.einsum("bk,bkv->bv", basis[:, 0], gain * cx)
    reference = mean_x + (detail if noise_spectrum is None else _spatial_dct(detail, inverse=True))
    alone = torch.count_nonzero(c[:, 1:], dim=1) == 0
    return torch.where(alone[:, None], x[:, 0], reference)


def _match_groups(descriptors, coordinates, noise_variance, device):
    """Match the stride4 lattice with the oracle's radius and index tie order."""
    count = len(coordinates)
    reference = torch.arange(count, device=device)
    groups = reference[:, None].expand(-1, 8).clone()
    confidence = torch.zeros((count, 8), dtype=torch.float64, device=device)
    confidence[:, 0] = 1.
    descriptor = torch.as_tensor(np.vstack((descriptors, np.zeros((1, descriptors.shape[1])))),
                                 dtype=torch.float64, device=device)
    axes, inverse = zip(*(np.unique(coordinates[:, axis], return_inverse=True) for axis in range(3)))
    shape = tuple(len(axis) for axis in axes)
    coordinate_index = np.column_stack(inverse)
    index_grid = np.full(shape, count, np.int64)
    index_grid[tuple(coordinate_index.T)] = np.arange(count)
    index_grid = torch.as_tensor(index_grid, device=device)
    coordinate_index = torch.as_tensor(coordinate_index, device=device)
    physical = torch.as_tensor(np.vstack((coordinates, np.zeros((1, 3), np.int64))), device=device)
    # Any seven index intervals span >=6*4+1=25 voxels, including the final
    # irregular edge. Removing geometry-invalid levels only increases gaps.
    # Lexicographic offsets retain the original sorted patch-index tie order.
    offsets = torch.stack(torch.meshgrid(*(torch.arange(-min(6, n - 1), min(6, n - 1) + 1,
        device=device) for n in shape), indexing="ij"), dim=-1).reshape(-1, 3)
    extent = torch.tensor(shape, device=device)
    for start in range(0, count, 256):
        end = min(count, start + 256)
        nearby = coordinate_index[start:end, None] + offsets[None]
        inside = ((nearby >= 0) & (nearby < extent)).all(-1)
        indices = index_grid[tuple(nearby[..., axis].clamp(0, shape[axis] - 1) for axis in range(3))]
        radius = (physical[indices] - physical[start:end, None]).abs().amax(-1) <= 24
        distance = (descriptor[indices] - descriptor[start:end, None]).square().sum(-1)
        distance.masked_fill_(~inside | ~radius | (indices == count)
                              | (indices == reference[start:end, None]), math.inf)
        chosen = torch.argsort(distance, dim=1, stable=True)[:, :7]
        selected = indices.gather(1, chosen)
        power = distance.gather(1, chosen)
        size = chosen.shape[1]
        groups[start:end, 1:1 + size] = torch.where(torch.isfinite(power), selected,
                                                   reference[start:end, None])
        confidence[start:end, 1:1 + size] = torch.exp(-power / (2 * noise_variance))
    return groups, confidence


def _group_references(observed, pilot_patches, descriptors, positions, variance, device, noise_spectrum=None):
    """Return host results and release all device intermediates before assembly."""
    count = len(observed)
    with torch.autocast(device_type=device.type, enabled=False):
        groups, confidence = _match_groups(descriptors, positions, variance, device)
        observed_device = torch.as_tensor(observed, device=device)
        pilot_device = torch.as_tensor(pilot_patches.reshape(count, -1), device=device)
        references = torch.empty_like(observed_device)
        spectrum = None if noise_spectrum is None else torch.as_tensor(
            noise_spectrum.reshape(1, 1, -1), dtype=torch.float64, device=device)
        chunk = 4096 if device.type == "cuda" else 128
        identity = torch.eye(8, dtype=torch.float64, device=device)[None]
        for start in range(0, count, chunk):
            end = min(count, start + chunk)
            c = confidence[start:end]
            average = c / c.sum(1, keepdim=True)
            root = c.sqrt()
            p = pilot_device[groups[start:end]]
            centered = root[..., None] * (p - torch.einsum("bk,bkv->bv", average, p)[:, None])
            _, basis = torch.linalg.eigh(centered @ centered.transpose(1, 2))
            operator = root[..., None] * (identity - average[:, None, :])
            projected_variance = (basis.transpose(1, 2) @ operator).square().sum(2)
            if spectrum is None:
                projected_variance = variance * projected_variance
            references[start:end] = _reference_chunk(observed_device, pilot_device, groups[start:end], c, basis, projected_variance, spectrum)
    return references.cpu().numpy()


@torch.no_grad()
def restore(observed_hu, valid_geometry=None, *, device="cpu", alpha=.25, residual_bound_hu=40., noise_model="scalar"):
    """Return fixed-recipe FP32 HU using FP64 matching and group calculations."""
    x = np.asarray(observed_hu)
    valid = np.ones(x.shape, bool) if valid_geometry is None else np.asarray(valid_geometry)
    device = torch.device(device)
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
    weights = eligible[:, None, None, None] * _window(2.)[None]
    covered = _patch_coverage(valid, 4)
    pilot = _masked_filter(x.astype(np.float64), covered, ndimage.gaussian_filter, 1., mode="nearest")
    pilot_patches, _ = _extract(pilot, 4)
    observed = patches[eligible].reshape(count, -1).astype(np.float64)
    pilot_patches = pilot_patches[eligible]
    mean = pilot_patches.mean((1, 2, 3))
    coefficients = _dct3(pilot_patches - mean[:, None, None, None])[:, :3, :3, :3].reshape(count, 27)
    descriptors = np.concatenate((mean[:, None], coefficients[:, 1:] / math.sqrt(PATCH ** 3)), axis=1)
    positions = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)[eligible]
    with _CUDA_STAGE if device.type == "cuda" else nullcontext():
        references = _group_references(observed, pilot_patches, descriptors, positions, variance, device,
                                         noise_spectrum=spectrum if noise_model == 'dct' else None)
    restored = patches.astype(np.float64)
    restored[np.flatnonzero(eligible)] = references.reshape(-1, PATCH, PATCH, PATCH)
    accumulation, denominator = _overlap_add(restored, weights, grid, x.shape)
    estimate = accumulation / np.maximum(denominator, 1e-30)
    residual = estimate - x
    if residual_bound_hu is not None:
        residual = np.clip(residual, -residual_bound_hu, residual_bound_hu)
    output = x.astype(np.float64) + alpha * residual
    output[~covered] = x[~covered]
    output = output.astype(np.float32)
    return output
