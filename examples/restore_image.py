"""Apply GTCR to one prepared CT, T2 MRI or ultrasound image."""
import argparse

import numpy as np

from gtcr import normalize_mri, restore_full_volume, restore_mri, restore_ultrasound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True,
                        choices=['nsclc', 'rcc-aid', 'msd-pancreas', 'vs-seg', 'breast'])
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--backend', choices=['cpu', 'torch_cpu', 'torch_cuda', 'triton'], default='cpu')
    parser.add_argument('--tile-workers', type=int, default=1)
    args = parser.parse_args()

    if args.dataset == 'breast':
        from PIL import Image
        with Image.open(args.input) as source:
            black = Image.new('RGBA', source.size, (0, 0, 0, 255))
            gray = Image.alpha_composite(black, source.convert('RGBA')).convert('L')
            image = np.asarray(gray).astype(np.float32) / np.float32(255)
        np.save(args.output, restore_ultrasound(image, backend=args.backend), allow_pickle=False)
    else:
        import SimpleITK as sitk
        source = sitk.ReadImage(args.input, sitk.sitkFloat32)
        image = sitk.GetArrayFromImage(source)
        if args.dataset == 'vs-seg':
            normalized, support = normalize_mri(image)
            result = restore_mri(normalized, support, backend=args.backend,
                                 tile_workers=args.tile_workers)
        else:
            result = restore_full_volume(image, backend=args.backend, tile_workers=args.tile_workers)
        output = sitk.GetImageFromArray(result)
        output.CopyInformation(source)
        sitk.WriteImage(output, args.output)


if __name__ == '__main__':
    main()
