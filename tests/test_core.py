import numpy as np
import pytest

from gtcr import normalize_mri, restore_3d, restore_full_volume, restore_mri, restore_ultrasound


def test_ct_preserves_geometry_input_and_residual_bound():
    image = np.random.default_rng(5).normal(-800, 20, (28, 28, 28)).astype(np.float32)
    before = image.copy()
    valid = np.ones(image.shape, bool)
    valid[0] = False
    output = restore_3d(image, valid)
    assert np.any(output != image)
    assert output.dtype == np.float32 and output.shape == image.shape
    assert np.max(np.abs(output - image)) <= 10.0001
    np.testing.assert_array_equal(output[~valid], image[~valid])
    np.testing.assert_array_equal(image, before)


def test_constant_and_small_blocks_are_identity():
    for image in [np.full((24, 24, 24), 100, np.float32), np.ones((8, 8, 8), np.float32)]:
        result = restore_3d(image)
        np.testing.assert_array_equal(result, image)


def test_ultrasound_support_and_bound():
    image = np.zeros((48, 48), np.float32)
    image[4:-4, 4:-4] = np.random.default_rng(6).uniform(.2, .8, (40, 40))
    result = restore_ultrasound(image)
    assert np.any(result != image)
    assert result.dtype == np.float32 and np.isfinite(result).all()
    assert np.max(np.abs(result - image)) <= .040001
    np.testing.assert_array_equal(result[image == 0], 0)


def test_mri_uses_original_nonzero_statistics_and_support():
    image = np.zeros((28, 28, 28), np.float32)
    image[2:-2, 2:-2, 2:-2] = np.random.default_rng(7).normal(100, 15, (24, 24, 24))
    normalized, support = normalize_mri(image)
    values = image[support].astype(np.float64)
    expected = (values - values.mean()) / values.std()
    np.testing.assert_allclose(normalized[support], expected, atol=2e-7, rtol=1e-7)
    result = restore_mri(normalized, support)
    assert result.dtype == np.float32
    assert np.max(np.abs(result - normalized)) <= .10001
    np.testing.assert_array_equal(result[~support], 0)


def test_volume_crop_matches_full_fixed_lattice():
    image = np.random.default_rng(8).normal(30, 10, (32, 24, 24)).astype(np.float32)
    config = dict(tile_shape=(24,)*3, halo=(4,)*3, overlap=(4,)*3)
    full = restore_full_volume(image, **config)
    crop = restore_full_volume(image, **config,
                               output_bounds=((0, 0, 0), (8, 8, 8)), tile_workers=2)
    np.testing.assert_array_equal(crop, full[:8, :8, :8])
    threaded = restore_full_volume(image, **config, tile_workers=2)
    np.testing.assert_array_equal(threaded, full)


def test_torch_cpu_matches_numpy():
    torch = pytest.importorskip('torch')
    from gtcr.fixed_group_torch import restore
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        image = np.random.default_rng(9).normal(-700, 20, (24, 24, 24)).astype(np.float32)
        expected = restore_3d(image)
        actual = restore(image, device='cpu')
        np.testing.assert_allclose(actual, expected, rtol=0, atol=.003)
    finally:
        torch.set_num_threads(previous)
