import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import Backbone
from .modules.cga import SpatialAttention, ChannelAttention


def _rgb_to_yuv_stats(img: torch.Tensor) -> torch.Tensor:
    """Compute global mean, min, max, std in RGB and YUV spaces (24-dim vector per image)."""
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.14713 * r - 0.28886 * g + 0.436 * b
    v = 0.615 * r - 0.51499 * g - 0.10001 * b
    yuv = torch.cat([y, u, v], dim=1)
    both = torch.cat([img, yuv], dim=1)  # (B, 6, H, W)
    flat = both.flatten(2)  # (B, 6, HW)
    mean = flat.mean(dim=2)
    mn = flat.min(dim=2).values
    mx = flat.max(dim=2).values
    std = flat.std(dim=2, unbiased=False)
    return torch.cat([mean, mn, mx, std], dim=1)  # (B, 24)


def _box_filter(x: torch.Tensor, r: int) -> torch.Tensor:
    """Fast box filter via avg_pool2d."""
    k = 2 * r + 1
    return F.avg_pool2d(x, kernel_size=k, stride=1, padding=r, count_include_pad=False)


def _guided_filter(guide: torch.Tensor, src: torch.Tensor, r: int = 15, eps: float = 1e-3) -> torch.Tensor:
    """Fast grayscale guided filter implemented in pure PyTorch."""
    mean_I = _box_filter(guide, r)
    mean_p = _box_filter(src, r)
    corr_I = _box_filter(guide * guide, r)
    corr_Ip = _box_filter(guide * src, r)

    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = _box_filter(a, r)
    mean_b = _box_filter(b, r)
    return mean_a * guide + mean_b


class ModifiedDCP(nn.Module):
    """GUSL-Dehaze Modified Dark Channel Prior with learned adaptive omega regressor."""

    def __init__(self, patch_size: int = 15, top_ratio: float = 0.001, t0: float = 0.1, guide_r: int = 15):
        super().__init__()
        self.patch_size = patch_size
        self.top_ratio = top_ratio
        self.t0 = t0
        self.guide_r = guide_r

        # Replaces the external RandomForest regressor with a lightweight differentiable MLP
        # taking the 24 global RGB+YUV statistics (mean, min, max, std) -> omega in (0.4, 0.98).
        self.omega_net = nn.Sequential(
            nn.Linear(24, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )
        # Initialize bias so initial omega ~ 0.90 (close to standard DCP)
        nn.init.zeros_(self.omega_net[-1].weight)
        nn.init.constant_(self.omega_net[-1].bias, 2.0)

    def forward(self, img: torch.Tensor):
        """Return (j_dcp, t_refined) for hazy input img in [0, 1]."""
        B, C, H, W = img.shape
        pad = self.patch_size // 2

        # 1. Dark channel
        min_c = img.min(dim=1, keepdim=True).values
        dark = -F.max_pool2d(-min_c, kernel_size=self.patch_size, stride=1, padding=pad)

        # 2. Atmospheric light A from top brightest pixels in dark channel
        num_pixels = H * W
        k = max(1, int(math.floor(num_pixels * self.top_ratio)))
        dark_flat = dark.view(B, -1)
        _, top_idx = torch.topk(dark_flat, k=k, dim=1)
        img_flat = img.view(B, C, -1)
        top_pixels = torch.gather(img_flat, 2, top_idx.unsqueeze(1).expand(-1, C, -1))
        A = top_pixels.max(dim=2).values.clamp(min=0.1, max=1.0).view(B, C, 1, 1)

        # 3. Adaptive omega from RGB + YUV global statistics
        stats = _rgb_to_yuv_stats(img)
        omega = 0.4 + 0.58 * torch.sigmoid(self.omega_net(stats)).view(B, 1, 1, 1)

        # 4. Initial transmission map & guided filter refinement
        norm_img = img / A
        norm_min = norm_img.min(dim=1, keepdim=True).values
        norm_dark = -F.max_pool2d(-norm_min, kernel_size=self.patch_size, stride=1, padding=pad)
        t_raw = (1.0 - omega * norm_dark).clamp(0.05, 1.0)

        gray = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
        t_ref = _guided_filter(gray, t_raw, r=self.guide_r, eps=1e-3).clamp(self.t0, 1.0)

        # 5. Scene radiance recovery
        j_dcp = ((img - A) / t_ref + A).clamp(0.0, 1.0)
        return j_dcp, t_ref


class SaabPriorBank(nn.Module):
    """Frozen, zero-backprop orthonormal 3x3 Saab/DCT-like DC+AC spatial-spectral filter bank."""

    def __init__(self, in_channels: int = 6):
        super().__init__()
        # 9 orthonormal 3x3 2D-DCT basis kernels (1 DC + 8 AC directional/frequency filters)
        basis_1d = []
        for k in range(3):
            row = [math.cos(math.pi * (n + 0.5) * k / 3.0) for n in range(3)]
            norm = math.sqrt(sum(v * v for v in row))
            basis_1d.append([v / norm for v in row])

        kernels = []
        for u in range(3):
            for v in range(3):
                k2d = torch.tensor(
                    [[basis_1d[u][i] * basis_1d[v][j] for j in range(3)] for i in range(3)],
                    dtype=torch.float32,
                )
                kernels.append(k2d)
        # Shape: (9, 1, 3, 3) -> repeated per input channel for depthwise conv
        bank = torch.stack(kernels, dim=0).unsqueeze(1).repeat(in_channels, 1, 1, 1)
        self.register_buffer("weight", bank)
        self.in_channels = in_channels
        self.out_channels = in_channels * 9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight, bias=None, stride=1, padding=1, groups=self.in_channels)
