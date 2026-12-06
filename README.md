# GTCR-MedSeg

GTCR restores CT, T2 MRI and ultrasound images on a prepared image grid. It runs on CPU or NVIDIA GPU.

## Setup

Use Python 3.10 or later:

```bash
python -m pip install -e ".[io]"
```

NumPy and SciPy run the CPU implementation. For the optimized GPU backend on Linux, install a CUDA-enabled PyTorch build and then run:

```bash
python -m pip install -e ".[cuda,io]"
```

## Process an image

Prepare the image on your chosen working grid first. The script keeps that grid and does not resample it.

```bash
python examples/restore_image.py --dataset nsclc --input ct.nii.gz --output ct_gtcr.nii.gz
python examples/restore_image.py --dataset rcc-aid --input ct.nii.gz --output ct_gtcr.nii.gz
python examples/restore_image.py --dataset msd-pancreas --input ct.nii.gz --output ct_gtcr.nii.gz
python examples/restore_image.py --dataset vs-seg --input t2.nii.gz --output t2_gtcr.nii.gz
python examples/restore_image.py --dataset breast --input image.png --output image_gtcr.npy
```

CT input and output use unclipped HU. T2 is normalized over the original nonzero voxels; its output stays in those normalized units. Ultrasound is converted to grayscale on a black background and returns a float32 array in [0, 1].

For accelerated CT and MRI, add `--backend triton --tile-workers 4`. For ultrasound, add `--backend triton`. The first call compiles kernels for the image shapes in use.

## GPU timings

| Test set | Cases | Mean GTCR time per case |
| --- | ---: | ---: |
| NSCLC (CT, lung ROI output) | 63 | 4.09 s |
| VS-Seg (T2 MRI) | 36 | 4.05 s |
| BrEaST (ultrasound) | 38 | 24.9 ms |

We timed one case per GPU on four A100 40 GB cards processing cases concurrently, with PyTorch 2.7.1 and Triton 3.3.1. Each case was warmed up before timing. Times include transfers from host memory to the GPU and back. File I/O, compilation and segmentation are outside the timed interval.

## Use from Python

```python
import numpy as np
from gtcr import restore_3d, restore_full_volume

x = np.random.default_rng(0).normal(-800, 20, (24, 24, 24)).astype(np.float32)
y = restore_3d(x)
y = restore_full_volume(x, backend="triton", tile_workers=4)
```

The functions return the restored array. Supply finite float32 inputs; block restoration needs at least 8 pixels/voxels along each axis. MRI normalization needs nonconstant nonzero intensities. Optional boolean geometry masks preserve invalid locations. Patch sizes are measured in pixels/voxels, so image spacing matters.

For a CT region of interest, pass the full working volume and `output_bounds=(start_zyx, stop_zyx)` to `restore_full_volume`. The stop indices are exclusive. This keeps the original tile grid and returns the requested crop. The CT command-line example processes the full volume.

## Tests

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

The tests use synthetic images. With CUDA and Triton installed, they also compare cropped CT, masked MRI and ultrasound outputs with the reference implementations.
