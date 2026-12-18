# DualGDN2: Unsupervised Image Dehazing with Dual Gated DeltaNet-2 Mixing in Latent Space

Official inference code and pretrained weights for **DualGDN2**, an unpaired (unsupervised) image dehazing model.
DualGDN2 uses a convolutional encoder–decoder with a latent bottleneck of six **Dual-GDN2 blocks**. Each block
pairs a Gated DeltaNet-2 (GDN-2) *token* mixer, which scans across spatial tokens, with a GDN-2 *channel* mixer,
which scans across feature channels.

The implementation is pure PyTorch, with no CUDA extensions or Triton kernels, so it runs on GPU or CPU under
Linux, Windows and macOS.

## Repository structure

```
.
├── dualgdn2/
│   ├── model.py            # DualGDN2 generator (encoder, Dual-GDN2 bottleneck, decoder)
│   └── gdn2.py             # GDN-2 mixer (chunkwise recurrence, pure PyTorch)
├── weights/
│   └── DualGDN2_weights.pth
├── test_imgs/              # sample hazy images from SOTS-Outdoor and RTTS
├── inference.py
└── requirements.txt
```

## Installation

You need Python 3.9 or later and PyTorch 2.0 or later.

```bash
git clone <this-repo-url>
cd <this-repo>
pip install -r requirements.txt
```

For GPU inference, install a CUDA build of PyTorch by following the instructions at https://pytorch.org.

## Quick start

To dehaze the sample images:

```bash
python inference.py --input test_imgs --output results
```

To dehaze your own folder or a single image:

```bash
python inference.py --input path/to/hazy_folder --output path/to/results
python inference.py --input path/to/image.jpg  --output results --device cpu
```

Each result is saved as `<output>/<image name>.png`.

| Argument | Default | Description |
|---|---|---|
| `--input` | `test_imgs` | Hazy image file or folder (jpg, png, bmp, tif or webp) |
| `--output` | `results` | Output folder |
| `--weights` | `weights/DualGDN2_weights.pth` | Path to the checkpoint |
| `--device` | `cuda` if available | `cuda` or `cpu` |
| `--max_size` | `1024` | Maximum processing size in pixels, to limit memory use; `0` means no limit |

## How images of any size are processed

The model was trained on 256 × 256 crops, but it is applied to whole images at test time, with no tiling:

1. The image is resized with bicubic interpolation to a square whose side is the image's longest side, rounded up
   to a multiple of 16. If that side is larger than `--max_size`, `--max_size` is used instead.
2. The image is dehazed in a single forward pass.
3. The output is resized with bicubic interpolation back to the original resolution.

This is the protocol used for all results in the paper.

## Using the model in Python

```python
import torch
from PIL import Image
from dualgdn2 import load_dualgdn2
from inference import dehaze

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = load_dualgdn2('weights/DualGDN2_weights.pth', device)
out = dehaze(model, Image.open('test_imgs/SOTS_0248.jpg').convert('RGB'), device)
out.save('SOTS_0248_dehazed.png')
```

The network takes and returns tensors of shape `(B, 3, H, W)` with values in `[-1, 1]`. H and W must be
multiples of 16.

## Citation

If you find this work useful, please cite:

```bibtex
@article{dualgdn2,
  title   = {Unsupervised Image Dehazing with Dual Gated DeltaNet-2 Mixing in Latent Space},
  author  = {Anh Le Van Quoc, Le-Anh Tran, Nhan Cach Dang}
}
```
