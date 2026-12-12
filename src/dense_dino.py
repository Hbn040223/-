"""Whole-image DINOv2 matching with an optional penalty for distant matches."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F


def locations(grid, size, device):
    axes = [(torch.arange(n, device=device, dtype=torch.float32) + .5) * 14 / extent
            for n, extent in zip(grid, size)]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)


def distances(features, pos, bank, coords, penalty=.35, chunk=384):
    """1 - cosine and 1 - cosine + penalty * squared displacement."""
    result = []
    bias = -penalty * coords.square().sum(1)
    for x, p in zip(features.split(chunk), pos.split(chunk)):
        sim = (x @ bank.T).float()
        plain = 1 - sim.amax(1)
        sim.addmm_(p, coords.T, alpha=2 * penalty)
        sim.add_(bias)
        local = 1 - sim.amax(1) + penalty * p.square().sum(1)
        result.append(torch.stack([plain, local]))
    return torch.cat(result, dim=1).clamp_(0, 2).div_(2)


class Dense:
    def __init__(self, encoder):
        self.encoder = encoder

    def encode(self, image):
        device = self.encoder.cls_token.device
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            features, grid, size = self.encoder(image)
        features = F.normalize(features.float(), dim=-1)
        if device.type == "cuda":
            features = features.half()
        return features, locations(grid, size, device), grid, size

    def fit(self, images):
        features, coords = [], []
        for image in images:
            f, p, _, _ = self.encode(image)
            features.append(f)
            coords.append(p)
        self.bank, self.coords = torch.cat(features), torch.cat(coords)

    def predict(self, image):
        f, p, grid, (h, w) = self.encode(image)
        maps = distances(f, p, self.bank, self.coords).reshape(1, 2, *grid)
        maps = F.interpolate(maps, scale_factor=14, mode="bilinear", align_corners=False)
        return [cv2.resize(m, image.size, interpolation=cv2.INTER_LINEAR)
                for m in maps[0, :, :h, :w].cpu().numpy()]


def candidates(base, plain, local):
    # A bounded multiplicative fusion preserves the ordering within a single map.
    combined = (plain + local) * np.float32(.5)
    mixed = combined * base ** 3
    # Use within-image context to suppress confusing but frequently repeated textures.
    bg = cv2.GaussianBlur(cv2.resize(combined, (96, 96), interpolation=cv2.INTER_AREA), (0, 0), 5)
    relative = combined / (combined + cv2.resize(bg, combined.shape[::-1]) + np.float32(1e-6))
    return dict(reference=base, dense=plain, spatial=local, fused=mixed,
                detail=mixed * relative ** 2)
