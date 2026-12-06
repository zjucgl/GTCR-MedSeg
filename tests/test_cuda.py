import numpy as np
import pytest

from gtcr import normalize_mri, restore_full_volume, restore_mri, restore_ultrasound


@pytest.fixture(scope="module", autouse=True)
def cuda():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")


def test_ct_cropped_tiles_match_reference():
    x = np.random.default_rng(5).normal(-700, 30, (37, 32, 35)).astype(np.float32)
    opts = {
        "tile_shape": (32,) * 3,
        "halo": (4,) * 3,
        "overlap": (4,) * 3,
        "output_bounds": ((2, 3, 4), (30, 31, 32)),
        "tile_workers": 2,
    }
    expected = restore_full_volume(x, backend="torch_cuda", **opts)
    result = restore_full_volume(x, backend="triton", **opts)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-3)


def test_masked_mri_matches_reference():
    x = np.random.default_rng(6).normal(100, 15, (31, 30, 33)).astype(np.float32)
    x[:4] = 0
    x[:, :2] = 0
    image, mask = normalize_mri(x)
    expected = restore_mri(image, mask, backend="torch_cuda")
    result = restore_mri(image, mask, backend="triton")
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(result[~mask], image[~mask])


def test_ultrasound_matches_reference():
    x = np.zeros((62, 57), dtype=np.float32)
    x[2:-3, 4:-1] = np.random.default_rng(7).uniform(0.2, 0.8, (57, 52))
    x[24:27, 35:38] = 0
    result = restore_ultrasound(x, backend="triton")
    np.testing.assert_allclose(result, restore_ultrasound(x), rtol=0, atol=1e-6)
