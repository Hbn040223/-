"""Frozen ImageNet features and per-location normal statistics for a first baseline."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


WEIGHT_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


class NormalFeatureModel(nn.Module):
    def __init__(self, image_size: int = 256):
        super().__init__()
        if image_size < 32 or image_size % 8:
            raise ValueError("image_size must be a positive multiple of 8, at least 32")
        self.image_size = image_size
        network = resnet18(weights=None)
        self.encoder = nn.Sequential(*list(network.children())[:6])
        shape = (1, 128, image_size // 8, image_size // 8)
        self.register_buffer("feature_mean", torch.zeros(shape))
        self.register_buffer("feature_variance", torch.ones(shape))
        self.register_buffer("normal_scale", torch.ones(()))
        self.requires_grad_(False)
        self.eval()

    @property
    def device(self):
        return self.feature_mean.device

    def prepare_image(self, image: Image.Image):
        width, height = image.size
        scale = self.image_size / max(width, height)
        resized = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = image.resize(resized, Image.Resampling.BILINEAR)
        padded = Image.new("RGB", (self.image_size, self.image_size))
        padded.paste(image, (0, 0))
        tensor = torch.from_numpy(np.array(padded)).permute(2, 0, 1).float().div_(255)
        return tensor, resized

    def extract_features(self, tensor):
        tensor = tensor.unsqueeze(0)
        mean = tensor.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = tensor.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return self.encoder((tensor - mean) / std)

    def encode(self, image: Image.Image):
        tensor, resized = self.prepare_image(image)
        return self.extract_features(tensor.to(self.device)), resized

    def distance(self, features):
        return ((features - self.feature_mean).square() / self.feature_variance).mean(1, keepdim=True).sqrt()

    @torch.inference_mode()
    def fit(self, images):
        features = torch.cat([self.encode(image)[0] for image in images])
        if features.shape[0] < 2:
            raise ValueError("Fit requires at least two normal training images")
        self.feature_mean.copy_(features.mean(0, keepdim=True))
        self.feature_variance.copy_(features.var(0, unbiased=False, keepdim=True).clamp_min(0.01))
        self.normal_scale.copy_(torch.quantile(self.distance(features).flatten(), 0.99).clamp_min(1e-6))
        return float(self.distance(features).mean())

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> tuple[float, np.ndarray]:
        """Use only RGB pixels and frozen training statistics."""
        features, resized = self.encode(image)
        return self.score_image(features, resized, image.size)

    def score_image(self, features, resized, original_size):
        width, height = resized
        distance = self.distance(features)
        scores = distance / (distance + self.normal_scale)
        square = F.interpolate(scores, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        restored = F.interpolate(square[:, :, :height, :width], size=(original_size[1], original_size[0]), mode="bilinear", align_corners=False)
        valid = square[:, :, :height, :width].flatten()
        image_score = torch.topk(valid, max(1, valid.numel() // 100)).values.mean()
        return float(image_score), restored[0, 0].cpu().numpy().astype(np.float32)


def load_pretrained(model: NormalFeatureModel, path: Path):
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != WEIGHT_SHA256:
        raise ValueError("The ImageNet weight file does not match the recorded official SHA-256")
    network = resnet18(weights=None)
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.encoder.load_state_dict(nn.Sequential(*list(network.children())[:6]).state_dict())


def load_model(path: Path, device: str = "cpu") -> NormalFeatureModel:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported baseline checkpoint version")
    model = NormalFeatureModel(checkpoint["image_size"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval()
