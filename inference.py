"""Dehaze a folder (or a single image) with DualGDN2.

    python inference.py --input test_imgs --output results
    python inference.py --input my_photo.jpg --output results --device cpu
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dualgdn2 import load_dualgdn2

EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


@torch.inference_mode()
def dehaze(model, img, device, max_size=1024):
    """img: PIL RGB -> PIL RGB. Square bicubic resize to a multiple of 16 (capped at max_size), G, resize back."""
    w, h = img.size
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)[None].to(device) * 2 - 1
    size = ((max(h, w) + 15) // 16) * 16
    if max_size:
        size = min(size, max_size)
    y = model(F.interpolate(x, size=(size, size), mode='bicubic', align_corners=False))
    y = F.interpolate(y, size=(h, w), mode='bicubic', align_corners=False)
    y = ((y[0].clamp(-1, 1) + 1) / 2 * 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)   # as in training code
    return Image.fromarray(y)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', type=Path, default=Path('test_imgs'), help='image file or folder of hazy images')
    p.add_argument('--output', type=Path, default=Path('results'), help='output folder (PNG files)')
    p.add_argument('--weights', type=Path, default=Path(__file__).parent / 'weights' / 'DualGDN2_weights.pth')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', help='cuda | cpu')
    p.add_argument('--max_size', type=int, default=1024,
                   help='upper bound of the processing size (multiple of 16) to limit memory; 0 = no limit')
    args = p.parse_args()

    files = [args.input] if args.input.is_file() else sorted(f for f in args.input.iterdir() if f.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f'No images found in {args.input}')
    model = load_dualgdn2(args.weights, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    for f in files:
        with Image.open(f) as im:
            out = dehaze(model, im.convert('RGB'), args.device, args.max_size)
        out.save(args.output / f'{f.stem}.png')
        print(f'{f.name} -> {args.output / (f.stem + ".png")}')
    print(f'Done: {len(files)} image(s) on {args.device}.')


if __name__ == '__main__':
    main()
