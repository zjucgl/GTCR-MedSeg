"""Intensity handling for prepared T2 MRI and ultrasound images."""
import numpy as np
from scipy import ndimage

from .tensor_group_wiener_2d import restore as restore_2d
from .volume_restoration import restore_full_volume


def restore_ultrasound(image, *, noise_model="scalar"):
    """Restore a grayscale float32 image in [0, 1]."""
    image = np.asarray(image)
    support = ndimage.binary_fill_holes(image > 0)
    restored = restore_2d(image, support, alpha=.25, residual_bound=.16, noise_model=noise_model)
    return np.clip(restored, 0, 1)


def normalize_mri(image):
    """Z-score original nonzero voxels and retain their support mask."""
    image = np.asarray(image, dtype=np.float32)
    support = image != 0
    values = image[support].astype(np.float64)
    mean, std = values.mean(), values.std()
    normalized = np.zeros(image.shape, np.float32)
    normalized[support] = ((values - mean) / std).astype(np.float32)
    return normalized, support


def restore_mri(normalized, support, *, backend="cpu", tile_workers=1):
    """Apply GTCR in normalized MRI units, preserving the zero background."""
    image = np.asarray(normalized)
    # A ten-unit internal change corresponds to 0.1 original-image standard deviations.
    scaled = (image * np.float32(100.)).astype(np.float32)
    restored = restore_full_volume(scaled, backend=backend, valid_geometry=support,
                                   tile_workers=tile_workers)
    return (image.astype(np.float64) + (restored.astype(np.float64) - scaled) / 100.).astype(np.float32)
