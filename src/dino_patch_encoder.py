# Encoder from experiments/vit_ad/vit_ad.py at f63d297 (team DINOv2 experiment).

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

WEIGHTS_HASH = "a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97"
DINO_HASH = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
WEIGHTS_BY_MODEL = {"deit_tiny": WEIGHTS_HASH, "dinov2_small": DINO_HASH}
LONG_EDGE = 256
RESAMPLE = getattr(Image, "Resampling", Image).BILINEAR


class LayerScale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return x * self.gamma


class Block(nn.Module):
    """Pre-norm attention/MLP block. DINOv2 adds learned residual scaling."""
    def __init__(self, width, use_layerscale):
        super().__init__()
        self.heads = width // 64
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.attn = nn.ModuleDict(dict(qkv=nn.Linear(width, width * 3), proj=nn.Linear(width, width)))
        self.mlp = nn.ModuleDict(dict(fc1=nn.Linear(width, width * 4), fc2=nn.Linear(width * 4, width)))
        self.ls1 = LayerScale(width) if use_layerscale else nn.Identity()
        self.ls2 = LayerScale(width) if use_layerscale else nn.Identity()

    def forward(self, x):
        b, n, width = x.shape
        q, k, v = self.attn.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, 64).permute(2, 0, 3, 1, 4).unbind()
        attention = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, width)
        x = x + self.ls1(self.attn.proj(attention))
        return x + self.ls2(self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x)))))


class PatchEncoder(nn.Module):
    def __init__(self, backbone="deit_tiny", *, long_edge=LONG_EDGE):
        super().__init__()
        if backbone not in WEIGHTS_BY_MODEL:
            raise ValueError(f"Unknown backbone: {backbone}")
        self.dino = backbone == "dinov2_small"
        self.long_edge = long_edge
        width, self.patch_size, self.pos_side, self.taps = (
            (384, 14, 37, (6, 12)) if self.dino else (192, 16, 14, (3, 6)))
        self.patch_embed = nn.ModuleDict(dict(proj=nn.Conv2d(3, width, self.patch_size, self.patch_size)))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.pos_side**2, width))
        self.blocks = nn.ModuleList(Block(width, self.dino) for _ in range(self.taps[-1]))
        self.norm = nn.LayerNorm(width, eps=1e-6) if self.dino else nn.Identity()
        self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("rgb_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def positional_grid(self, gh, gw):
        field = self.pos_embed[:, 1:].transpose(1, 2).reshape(1, -1, self.pos_side, self.pos_side)
        if self.dino:
            if (gh, gw) == (self.pos_side, self.pos_side):
                return field
            # The original non-register DINOv2 checkpoint uses a 0.1 interpolation offset.
            factors = ((gh + 0.1) / self.pos_side, (gw + 0.1) / self.pos_side)
            return F.interpolate(field, scale_factor=factors, mode="bicubic", align_corners=False)
        return F.interpolate(field, (gh, gw), mode="bicubic", align_corners=False)

    def extract_layers(self, image, taps):
        image = image.convert("RGB")
        w, h = image.size
        scale = self.long_edge / max(w, h)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        pixels = np.array(image.resize((rw, rh), RESAMPLE))
        x = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(self.cls_token.device, torch.float32) / 255
        x = F.pad((x - self.rgb_mean) / self.rgb_std, (0, -rw % self.patch_size, 0, -rh % self.patch_size), mode="replicate")
        patches = self.patch_embed.proj(x)
        gh, gw = patches.shape[-2:]
        position = self.positional_grid(gh, gw)
        x = torch.cat((self.cls_token + self.pos_embed[:, :1], (patches + position).flatten(2).transpose(1, 2)), 1)
        features = {}
        for index, block in enumerate(self.blocks, 1):
            x = block(x)
            if index in taps:
                features[index] = F.normalize(self.norm(x[0, 1:]), dim=-1)
        return features, (gh, gw), (rh, rw)

    def forward(self, image):
        features, shape, resized = self.extract_layers(image, self.taps)
        return F.normalize(torch.cat(list(features.values()), dim=-1), dim=-1), shape, resized
