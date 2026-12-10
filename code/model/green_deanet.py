import torch
import torch.nn as nn

from .backbone import Backbone
from .green_prior import ModifiedDCP, SaabPriorBank
from .modules.cga import SpatialAttention, ChannelAttention, PixelAttention


class GreenDEANet(nn.Module):
    """Hybrid Physics-Guided Green-Deep Dehazing Network (GUSL-Dehaze + DEA-Net).

    Combines:
      1. ModifiedDCP (adaptive omega + guided-filtered transmission)
      2. Frozen SaabPriorBank (zero-backprop DC+AC spatial-spectral features)
      3. Pre-trained DEA-Net Backbone
      4. CGA-guided residual fusion (zero-initialized so epoch-0 matches Backbone)
    """

    def __init__(self, base_dim: int = 32, fuse_dim: int = 32):
        super().__init__()
        self.dcp = ModifiedDCP()
        self.saab = SaabPriorBank(in_channels=6)  # [I_hazy, J_dcp] -> 54 channels
        self.backbone = Backbone(base_dim=base_dim)

        # 3 (out_backbone) + 3 (j_dcp) + 1 (t_ref) + 54 (saab) = 61 channels
        in_fuse = 3 + 3 + 1 + self.saab.out_channels
        self.prior_proj = nn.Sequential(
            nn.Conv2d(in_fuse, fuse_dim, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.ReLU(inplace=True),
            nn.Conv2d(fuse_dim, fuse_dim, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.ReLU(inplace=True),
        )
        self.sa = SpatialAttention()
        self.ca = ChannelAttention(fuse_dim, reduction=4)
        self.pa = PixelAttention(fuse_dim)
        self.res_head = nn.Conv2d(fuse_dim, 3, kernel_size=3, padding=1, padding_mode="reflect")

        # Zero-init residual head so initial output == pretrained DEA-Net output
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

    def load_pretrained_backbone(self, ckpt_path: str):
        state = torch.load(ckpt_path, map_location="cpu")
        self.backbone.load_state_dict(state, strict=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        j_dcp, t_ref = self.dcp(x)
        with torch.no_grad():
            saab_feats = self.saab(torch.cat([x, j_dcp], dim=1))

        out_base = self.backbone(x)

        feat = self.prior_proj(torch.cat([out_base, j_dcp, t_ref, saab_feats], dim=1))
        cattn = self.ca(feat)
        sattn = self.sa(feat)
        sim = self.pa(feat, cattn + sattn)
        delta = self.res_head(feat * sim)
        return out_base + delta
