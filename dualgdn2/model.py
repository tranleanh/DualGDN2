"""DualGDN2 generator (inference only, pure PyTorch).

    hazy image -> conv encoder (x1, x1/2, x1/4) -> Dual-GDN2 bottleneck (k = 6 blocks) -> conv decoder with skips -> clean image

Each Dual-GDN2 block = pre-norm GDN-2 token mixer (scan over the spatial tokens)
                     + pre-norm GDN-2 channel mixer (scan over the channels), both residual.
Module / parameter names match the training code, so the released checkpoint loads with strict=True.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gdn2 import GDN2Mixer


# ---------------------------------------------------------------------------------------------- SC bottleneck
class SCConv(nn.Module):
    def __init__(self, planes, pooling_r):
        super().__init__()
        self.k2 = nn.Sequential(nn.AvgPool2d(kernel_size=pooling_r, stride=pooling_r), nn.Conv2d(planes, planes, 3, 1, 1))
        self.k3 = nn.Sequential(nn.Conv2d(planes, planes, 3, 1, 1))
        self.k4 = nn.Sequential(nn.Conv2d(planes, planes, 3, 1, 1), nn.LeakyReLU(0.2))

    def forward(self, x):
        out = torch.sigmoid(x + F.interpolate(self.k2(x), x.shape[2:]))
        return self.k4(self.k3(x) * out)


class SCBottleneck(nn.Module):
    pooling_r = 4

    def __init__(self, in_planes, planes):
        super().__init__()
        planes = planes // 2
        self.conv1_a = nn.Conv2d(in_planes, planes, 1, 1)
        self.k1 = nn.Sequential(nn.Conv2d(planes, planes, 3, 1, 1), nn.LeakyReLU(0.2))
        self.conv1_b = nn.Conv2d(in_planes, planes, 1, 1)
        self.scconv = SCConv(planes, self.pooling_r)
        self.conv3 = nn.Conv2d(planes * 2, planes * 2, 1, 1)
        self.relu = nn.LeakyReLU(0.2)

    def forward(self, x):
        a = self.k1(self.relu(self.conv1_a(x)))
        b = self.scconv(self.relu(self.conv1_b(x)))
        return self.relu(self.conv3(torch.cat([a, b], 1)) + x)


# ---------------------------------------------------------------------------------------------- Dual-GDN2 bottleneck
class DualGDN2Block(nn.Module):
    def __init__(self, num_tokens, dim, gdn2_cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mixer = GDN2Mixer(dim, **gdn2_cfg)              # scans over the N tokens
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mixer = GDN2Mixer(num_tokens, **gdn2_cfg)     # scans over the C channels
        self.grid = math.isqrt(num_tokens)                         # trained token grid (16 x 16)

    def _channel_mix(self, y, hw):
        """The channel mixer works on the trained token grid; other grids are resampled to it and back."""
        h, w = hw
        g = self.grid
        if (h, w) == (g, g):
            return self.channel_mixer(y.transpose(1, 2)).transpose(1, 2)
        B, N, C = y.shape
        y = y.transpose(1, 2).reshape(B, C, h, w)
        y = F.interpolate(y, size=(g, g), mode='bilinear', align_corners=False, antialias=(h > g or w > g))
        y = self.channel_mixer(y.flatten(2))
        y = F.interpolate(y.reshape(B, C, g, g), size=(h, w), mode='bilinear', align_corners=False)
        return y.flatten(2).transpose(1, 2)

    def forward(self, x, hw):
        x = x + self.token_mixer(self.norm1(x))
        return x + self._channel_mix(self.norm2(x), hw)


class DualGDN2Bottleneck(nn.Module):
    """Patch-embed (P x P conv) -> n x DualGDN2Block -> 1x1 conv + PixelShuffle(P)."""

    def __init__(self, channels, feat_size=64, patch_size=4, n_blocks=6, gdn2_cfg=None):
        super().__init__()
        self.patch_size = patch_size
        num_tokens = (feat_size // patch_size) ** 2
        self.embed = nn.Conv2d(channels, channels, patch_size, stride=patch_size)
        self.blocks = nn.ModuleList([DualGDN2Block(num_tokens, channels, gdn2_cfg) for _ in range(n_blocks)])
        self.unembed = nn.Sequential(nn.Conv2d(channels, channels * patch_size ** 2, 1), nn.PixelShuffle(patch_size))

    def forward(self, x):
        _, _, H, W = x.shape
        hw = (H // self.patch_size, W // self.patch_size)
        t = self.embed(x).flatten(2).transpose(1, 2)               # (B, N, C)
        for blk in self.blocks:
            t = blk(t, hw)
        B, N, C = t.shape
        return self.unembed(t.transpose(1, 2).reshape(B, C, *hw))


# ---------------------------------------------------------------------------------------------- generator
class DualGDN2(nn.Module):
    """Input/output in [-1, 1], shape (B, 3, H, W) with H and W multiples of 16."""

    def __init__(self, ngf=32, n_blocks=6, crop_size=256, patch_size=4, gdn2_heads=4, gdn2_head_dim_k=64,
                 gdn2_head_dim_v=80, gdn2_gate_rank=32, gdn2_chunk_size=64, gdn2_bidirectional=True):
        super().__init__()
        n2, n4 = ngf * 2, ngf * 4
        act = lambda: nn.SiLU(inplace=True)
        self.conv_1 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(3, ngf, 7), nn.InstanceNorm2d(ngf), act(),
                                    SCBottleneck(ngf, ngf))
        self.conv_2 = nn.Sequential(nn.Conv2d(ngf, n2, 3, 2, 1), nn.InstanceNorm2d(n2), act(), SCBottleneck(n2, n2))
        self.conv_3 = nn.Sequential(nn.Conv2d(n2, n4, 3, 2, 1), nn.InstanceNorm2d(n4), act(), SCBottleneck(n4, n4))
        cfg = dict(num_heads=gdn2_heads, head_dim_k=gdn2_head_dim_k, head_dim_v=gdn2_head_dim_v,
                   gate_rank=gdn2_gate_rank, chunk_size=gdn2_chunk_size, bidirectional=gdn2_bidirectional)
        self.bottleneck = DualGDN2Bottleneck(n4, crop_size // 4, patch_size, n_blocks, cfg)
        self.conv_5 = nn.Sequential(nn.ConvTranspose2d(n4 * 2, n2, 3, 2, 1, output_padding=1), nn.InstanceNorm2d(n2),
                                    act(), SCBottleneck(n2, n2))
        self.conv_6 = nn.Sequential(nn.ConvTranspose2d(n2 * 2, ngf, 3, 2, 1, output_padding=1), nn.InstanceNorm2d(ngf),
                                    act(), SCBottleneck(ngf, ngf))
        self.conv_7 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(ngf * 2, 3, 7), nn.Tanh())

    def forward(self, x):
        c1 = self.conv_1(x)
        c2 = self.conv_2(c1)
        c3 = self.conv_3(c2)
        c4 = self.bottleneck(c3)
        d1 = self.conv_5(torch.cat((c3, c4), 1))
        d2 = self.conv_6(torch.cat((c2, d1), 1))
        return self.conv_7(torch.cat((c1, d2), 1))


def load_dualgdn2(weights, device='cpu'):
    model = DualGDN2()
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()}, strict=True)
    return model.to(device).eval()
