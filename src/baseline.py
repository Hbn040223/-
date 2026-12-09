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


def feature_distance(features, mean, variance):
    return ((features - mean).square() / variance).mean(1, keepdim=True).sqrt()


def fit_normal_statistics(features, mean, variance, scale):
    if features.shape[0] < 2:
        raise ValueError("Fit requires at least two normal training images")
    mean.copy_(features.mean(0, keepdim=True))
    variance.copy_(features.var(0, unbiased=False, keepdim=True).clamp_min(0.01))
    distances = feature_distance(features, mean, variance)
    scale.copy_(torch.quantile(distances.flatten(), 0.99).clamp_min(1e-6))
    return distances.mean()


class NormalFeatureModel(nn.Module):
    feature_mode = "layer2"
    method = "frozen ResNet18 layer2, per-location diagonal normal statistics"

    def __init__(self, image_size: int = 256):
        super().__init__()
        if image_size < 32 or image_size % 8:
            raise ValueError("image_size must be a positive multiple of 8, at least 32")
        self.image_size = image_size
        self.copy_output = True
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

    @staticmethod
    def normalize_input(tensor):
        tensor = tensor.unsqueeze(0)
        mean = tensor.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = tensor.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return (tensor - mean) / std

    def extract_features(self, tensor):
        return self.encoder(self.normalize_input(tensor))

    def encode(self, image: Image.Image):
        tensor, resized = self.prepare_image(image)
        return self.extract_features(tensor.to(self.device)), resized

    @torch.inference_mode()
    def fit(self, images):
        features = torch.cat([self.encode(image)[0] for image in images])
        return float(fit_normal_statistics(features, self.feature_mean, self.feature_variance, self.normal_scale))

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> tuple[float, np.ndarray]:
        """Use only RGB pixels and frozen training statistics."""
        features, resized = self.encode(image)
        return self.score_image(features, resized, image.size)

    def score_grid(self, features, mean, variance, scale):
        distance = feature_distance(features, mean, variance)
        scores = distance / (distance + scale)
        return F.interpolate(scores, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)

    def score_square(self, features):
        return self.score_grid(features, self.feature_mean, self.feature_variance, self.normal_scale)

    def scoring_grids(self, features):
        grid = self.score_square(features)
        return grid, grid

    def score_image(self, features, resized, original_size):
        width, height = resized
        location_grid, image_grid = self.scoring_grids(features)
        cropped = location_grid[:, :, :height, :width]
        restored = F.interpolate(cropped, size=(original_size[1], original_size[0]), mode="bilinear", align_corners=False)
        valid = image_grid[:, :, :height, :width].flatten()
        image_score = torch.topk(valid, max(1, valid.numel() // 100)).values.mean()
        return float(image_score), restored[0, 0].cpu().numpy().astype(np.float32, copy=self.copy_output)


class MultilayerNormalFeatureModel(NormalFeatureModel):
    feature_mode = "layer1_layer2"
    method = "frozen ResNet18 layer1 and layer2, equal average of normalized anomaly maps"

    def __init__(self, image_size: int = 256):
        super().__init__(image_size)
        shape = (1, 64, image_size // 4, image_size // 4)
        self.register_buffer("shallow_mean", torch.zeros(shape))
        self.register_buffer("shallow_variance", torch.ones(shape))
        self.register_buffer("shallow_scale", torch.ones(()))

    def extract_features(self, tensor):
        shallow = self.normalize_input(tensor)
        for index in range(len(self.encoder) - 1):
            shallow = self.encoder[index](shallow)
        return shallow, self.encoder[-1](shallow)

    @torch.inference_mode()
    def fit(self, images):
        examples = [self.encode(image)[0] for image in images]
        if len(examples) < 2:
            raise ValueError("Fit requires at least two normal training images")
        shallow, deep = zip(*examples)
        shallow_residual = fit_normal_statistics(
            torch.cat(shallow), self.shallow_mean, self.shallow_variance, self.shallow_scale
        )
        deep_residual = fit_normal_statistics(
            torch.cat(deep), self.feature_mean, self.feature_variance, self.normal_scale
        )
        return float((shallow_residual + deep_residual) / 2)

    def fusion_and_deep_grids(self, features):
        shallow, deep = features
        shallow_scores = self.score_grid(shallow, self.shallow_mean, self.shallow_variance, self.shallow_scale)
        deep_scores = super().score_square(deep)
        return (shallow_scores + deep_scores) / 2, deep_scores

    def score_square(self, features):
        return self.fusion_and_deep_grids(features)[0]


class FusionWithDeepImageScore(MultilayerNormalFeatureModel):
    feature_mode = "layer1_layer2_deep_score"
    method = "equal layer1/layer2 localization maps with a layer2 image score"

    def scoring_grids(self, features):
        return self.fusion_and_deep_grids(features)


MODEL_TYPES = {
    NormalFeatureModel.feature_mode: NormalFeatureModel,
    MultilayerNormalFeatureModel.feature_mode: MultilayerNormalFeatureModel,
    FusionWithDeepImageScore.feature_mode: FusionWithDeepImageScore,
}


def load_pretrained(model: NormalFeatureModel, path: Path):
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != WEIGHT_SHA256:
        raise ValueError("The ImageNet weight file does not match the recorded official SHA-256")
    network = resnet18(weights=None)
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.encoder.load_state_dict(nn.Sequential(*list(network.children())[:6]).state_dict())


def load_model(path: Path, device: str = "cpu") -> NormalFeatureModel:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "format_version" not in checkpoint and checkpoint.get("version") in (1, 2):
        from vit_ad import Detector
        return Detector(path, device, checkpoint=checkpoint)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported baseline checkpoint version")
    feature_mode = checkpoint.get("feature_mode", NormalFeatureModel.feature_mode)
    if feature_mode not in MODEL_TYPES:
        raise ValueError(f"Unsupported checkpoint feature mode: {feature_mode}")
    model = MODEL_TYPES[feature_mode](checkpoint["image_size"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval()
