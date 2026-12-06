"""Restore a volume on a fixed tile grid and blend overlapping residuals."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np

from . import tensor_group_wiener as group

_CUDA_INITIALIZED = False


def _initialize_cuda():
    global _CUDA_INITIALIZED
    if _CUDA_INITIALIZED:
        return
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Load the lazy eigensolver before several tile threads can reach it.
    matrix = torch.diag(torch.arange(1, 9, dtype=torch.float64, device="cuda:0"))
    torch.linalg.eigh(matrix)
    torch.cuda.synchronize(0)
    _CUDA_INITIALIZED = True


def _starts(length, core, overlap):
    if length <= core:
        return (0,)
    starts = list(range(0, length - core + 1, core - overlap))
    if starts[-1] != length - core:
        starts.append(length - core)
    return starts


def _weights(shape, overlap):
    axes = []
    for length, width in zip(shape, overlap):
        distance = np.minimum(np.arange(1, length + 1), np.arange(length, 0, -1))
        axes.append(np.minimum(distance / (width + 1.), 1.))
    return axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]


def restore_full_volume(image, *, backend="cpu", valid_geometry=None,
                        tile_shape=(128, 128, 128), halo=(32, 32, 32), overlap=(16, 16, 16),
                        tile_workers=1, output_bounds=None):
    """Return FP32 restoration, optionally cropped to start/stop ZYX bounds."""
    raw = np.asarray(image)
    valid = np.broadcast_to(True, raw.shape) if valid_geometry is None else np.asarray(valid_geometry)
    core = tuple(size - 2 * margin for size, margin in zip(tile_shape, halo))
    low, high = ((0, 0, 0), raw.shape) if output_bounds is None else output_bounds
    region = tuple(slice(a, b) for a, b in zip(low, high))
    original = raw[region]
    accumulation = np.zeros(original.shape, np.float64)
    denominator = np.zeros(original.shape, np.float32)
    lattice = [_starts(n, c, o) for n, c, o in zip(raw.shape, core, overlap)]
    if backend in ("torch_cuda", "triton"):
        _initialize_cuda()
    if backend == "triton":
        from ._cuda_volume import restore_tile as restore_cuda_tile

    def contributes(position):
        return all(start < stop and min(start + size, length) > begin
                   for start, size, length, begin, stop in zip(position, core, raw.shape, low, high))

    def restore_tile(position):
        end = tuple(min(start + size, length) for start, size, length in zip(position, core, raw.shape))
        source_start = tuple(max(0, start - margin) for start, margin in zip(position, halo))
        source_end = tuple(min(length, stop + margin) for stop, margin, length in zip(end, halo, raw.shape))
        source = tuple(slice(a, b) for a, b in zip(source_start, source_end))
        begin = tuple(max(a, b) for a, b in zip(position, low))
        stop = tuple(min(a, b) for a, b in zip(end, high))
        destination = tuple(slice(a - origin, b - origin) for a, b, origin in zip(begin, stop, low))
        inner = tuple(slice(a - origin, b - origin) for a, b, origin in zip(begin, stop, source_start))
        weight_slice = tuple(slice(a - origin, b - origin) for a, b, origin in zip(begin, stop, position))
        tile, geometry = raw[source], valid[source]
        if min(tile.shape) < group.PATCH:
            restored = tile
        elif backend == "cpu":
            restored = group.restore(tile, geometry)
        elif backend == "triton":
            restored = restore_cuda_tile(tile, geometry)
        else:
            from .fixed_group_torch import restore
            restored = restore(tile, geometry, device="cuda:0" if backend == "torch_cuda" else "cpu")
        weight = _weights(tuple(b - a for a, b in zip(position, end)), overlap)[weight_slice]
        residual = restored[inner].astype(np.float64) - tile[inner]
        return destination, residual, weight

    def tiles():
        positions = (p for p in product(*lattice) if contributes(p))
        if tile_workers == 1:
            for position in positions:
                yield restore_tile(position)
            return
        # Bound memory to one pending tile per worker and retain lattice summation order.
        with ThreadPoolExecutor(max_workers=tile_workers) as executor:
            pending = deque()
            try:
                for _ in range(tile_workers):
                    position = next(positions, None)
                    if position is None:
                        break
                    pending.append(executor.submit(restore_tile, position))
                while pending:
                    result = pending.popleft().result()
                    position = next(positions, None)
                    if position is not None:
                        pending.append(executor.submit(restore_tile, position))
                    yield result
            finally:
                for future in pending:
                    future.cancel()

    for destination, residual, weight in tiles():
        accumulation[destination] += residual * weight
        denominator[destination] += weight.astype(np.float32)
    output = original.copy()
    # Finalize by plane to avoid another full-volume FP64 allocation.
    for z in range(output.shape[0]):
        output[z] = (original[z].astype(np.float64) + accumulation[z] / denominator[z]).astype(np.float32)
    output[~valid[region]] = original[~valid[region]]
    return output
