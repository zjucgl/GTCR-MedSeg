# GTCR-MedSeg

GTCR image restoration for CT, T2 MRI and ultrasound. This repository contains the core algorithm, a PyTorch backend, and an example for NSCLC, RCC-AID, MSD Pancreas, VS-Seg and BrEaST.

The scope is image preprocessing. Segmentation models, training code and datasets are not included.

## Setup

Use Python 3.10 or later:

```bash
python -m pip install -e ".[io]"
```

NumPy and SciPy run the core algorithm. The file example also needs SimpleITK and Pillow. For GPU processing, install a CUDA-compatible PyTorch build.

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

For 3D CUDA processing, add `--backend torch_cuda --tile-workers 4`. The 2D implementation runs on CPU.

## Use from Python

```python
import numpy as np
from gtcr import restore_3d, restore_full_volume

x = np.random.default_rng(0).normal(-800, 20, (24, 24, 24)).astype(np.float32)
y = restore_3d(x)
y = restore_full_volume(x, backend="torch_cuda", tile_workers=4)
```

The functions return the restored array. Supply finite float32 inputs; block restoration needs at least 8 pixels/voxels along each axis. MRI normalization needs nonconstant nonzero intensities. Optional boolean geometry masks preserve invalid locations. Patch sizes are measured in pixels/voxels, so image spacing matters.

The implementation lives in `src/gtcr`: the two `tensor_group_wiener` modules hold the NumPy kernels, `fixed_group_torch.py` provides the Torch backend, `volume_restoration.py` handles tiles, and `adapters.py` handles MRI and ultrasound intensities.

## Tests

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

The tests use synthetic images. They cover intensity bounds, geometry, tiled crops and NumPy/Torch CPU agreement.
