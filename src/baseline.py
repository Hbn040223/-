"""Frozen ImageNet features and per-location normal statistics for a first baseline."""

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


WEIGHT_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def feature_distance(features, mean, variance):
    return ((features - mean).square() / variance).mean(1, keepdim=True).sqrt()


def top_percent_score(grid):
    valid = grid.flatten()
    return torch.topk(valid, max(1, valid.numel() // 100)).values.mean()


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

    def extract_shallow_and_deep(self, tensor):
        shallow = self.normalize_input(tensor)
        for index in range(len(self.encoder) - 1):
            shallow = self.encoder[index](shallow)
        return shallow, self.encoder[-1](shallow)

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
        image_score = top_percent_score(image_grid[:, :, :height, :width])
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
        return self.extract_shallow_and_deep(tensor)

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


class PatchCoreNormalFeatureModel(NormalFeatureModel):
    """Score layer2 patches against a compact bank of normal descriptors."""

    feature_mode = "patchcore_layer2"
    method = "frozen ResNet18 layer2, nearest patch in a normal feature coreset"
    bank_size = 2048
    descriptor_channels = 128
    descriptor_stride = 8

    def __init__(self, image_size=256):
        super().__init__(image_size)
        self.register_buffer("bank", torch.zeros(self.bank_size, self.descriptor_channels))

    def training_crops(self, image):
        return (image,)

    @staticmethod
    def coreset(points, count, generator):
        """Approximate the greedy k-center search in a fixed random projection."""
        projection = torch.randn(points.shape[1], 16, generator=generator).to(points)
        projected = points @ projection
        distance = points.new_full((len(points),), float("inf"))
        choices = torch.empty(count, dtype=torch.long, device=points.device)
        center = (projected - projected.mean(0)).square().sum(1).argmin()
        for index in range(count):
            choices[index] = center
            selected = projected.index_select(0, center.reshape(1))
            distance = torch.minimum(distance, (projected - selected).square().sum(1))
            distance.scatter_(0, center.reshape(1), -1.0)
            center = distance.argmax()
        return choices

    def encoded_crops(self, images):
        for image_id, image in enumerate(images):
            for crop in self.training_crops(image):
                features, resized = self.encode(crop)
                yield image_id, features, resized

    @torch.inference_mode()
    def fit(self, images):
        return self.fit_bank(self.encoded_crops(images))

    def fit_bank(self, encoded_crops):
        generator = torch.Generator().manual_seed(0)
        patches, image_ids = [], []
        stride = self.descriptor_stride
        for image_id, features, (width, height) in encoded_crops:
            valid = features[0, :, :(height + stride - 1) // stride, :(width + stride - 1) // stride]
            valid = valid.flatten(1).T
            indices = torch.randperm(len(valid), generator=generator)[:64].to(valid.device)
            patches.append(valid[indices])
            image_ids.extend([image_id] * len(indices))
        if not image_ids or image_ids[-1] < 1:
            raise ValueError("Fit requires at least two normal training images")
        points = torch.cat(patches)
        return self.fit_sampled_bank(points, image_ids, generator)

    def fit_sampled_bank(self, points, image_ids, generator):
        origins = torch.tensor(image_ids, device=points.device)
        candidates = torch.randperm(len(points), generator=generator)[:8192].to(points.device)
        if len(candidates) > self.bank_size:
            candidates = candidates[self.coreset(points[candidates], self.bank_size, generator)]
        # Repeating a small bank leaves nearest-neighbor distances unchanged.
        stored = candidates.repeat((self.bank_size + len(candidates) - 1) // len(candidates))[:self.bank_size]
        self.bank.copy_(points[stored])
        sample = torch.randperm(len(points), generator=generator)[:4096].to(points.device)
        distances = []
        for indices in sample.split(256):
            pair = torch.cdist(points[indices], self.bank)
            pair.masked_fill_(origins[indices, None] == origins[stored], float("inf"))
            distances.append(pair.amin(1))
        residual = torch.cat(distances) / self.bank.shape[1] ** 0.5
        self.normal_scale.copy_(torch.quantile(residual, 0.99).clamp_min(1e-6))
        return float(residual.mean())

    def score_square(self, features):
        patches = features.flatten(2).transpose(1, 2)
        distance = torch.cdist(patches, self.bank).amin(-1) / self.bank.shape[1] ** 0.5
        scores = (distance / (distance + self.normal_scale)).reshape(1, 1, *features.shape[2:])
        return F.interpolate(scores, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)


class PatchCoreWithStatisticalImageScore(PatchCoreNormalFeatureModel):
    feature_mode = "patchcore_statistical_image_score"
    method = "frozen ResNet18 layer2, PatchCore localization and per-location statistical image score"

    def __init__(self, image_size=256):
        super().__init__(image_size)
        self.register_buffer("statistical_scale", torch.ones(()))

    @torch.inference_mode()
    def fit(self, images):
        encoded_images = []

        def collect_features():
            for image_id, features, resized in self.encoded_crops(images):
                encoded_images.append(features)
                yield image_id, features, resized

        bank_residual = self.fit_bank(collect_features())
        fit_normal_statistics(
            torch.cat(encoded_images), self.feature_mean, self.feature_variance, self.statistical_scale
        )
        return bank_residual

    def scoring_grids(self, features):
        location_grid = self.score_square(features)
        image_grid = self.score_grid(features, self.feature_mean, self.feature_variance, self.statistical_scale)
        return location_grid, image_grid


class FusedPatchCoreNormalFeatureModel(PatchCoreNormalFeatureModel):
    feature_mode = "patchcore_layer1_layer2"
    method = "frozen ResNet18 layer1/layer2 concatenation with nearest normal patch scoring"
    descriptor_channels = 192

    def extract_features(self, tensor):
        shallow, deep = self.extract_shallow_and_deep(tensor)
        shallow, deep = self.align_features(shallow, deep)
        # Give the per-channel mean squared distance of each feature level equal weight.
        shallow_weight = (self.descriptor_channels / (2 * shallow.shape[1])) ** 0.5
        deep_weight = (self.descriptor_channels / (2 * deep.shape[1])) ** 0.5
        return torch.cat((shallow * shallow_weight, deep * deep_weight), dim=1)

    @staticmethod
    def align_features(shallow, deep):
        return F.avg_pool2d(shallow, kernel_size=2, stride=2), deep


class FineFusedPatchCoreNormalFeatureModel(FusedPatchCoreNormalFeatureModel):
    feature_mode = "patchcore_layer1_layer2_fine"
    method = "frozen ResNet18 layer1/layer2 concatenation at layer1 resolution with nearest normal patch scoring"
    descriptor_stride = 4

    @staticmethod
    def align_features(shallow, deep):
        aligned = F.interpolate(deep, size=shallow.shape[-2:], mode="bilinear", align_corners=False)
        return shallow, aligned


class TiledPatchCoreNormalFeatureModel(PatchCoreNormalFeatureModel):
    feature_mode = "patchcore_layer2_tiles"
    method = "frozen ResNet18 layer2 PatchCore-style scoring with overlapping crops"

    @staticmethod
    def crop_boxes(size):
        width, height = size
        crop_width = min(width, max((width + 2) // 2, round(width * 0.6)))
        crop_height = min(height, max((height + 2) // 2, round(height * 0.6)))
        for top in sorted({0, height - crop_height}):
            for left in sorted({0, width - crop_width}):
                yield left, top, left + crop_width, top + crop_height

    def training_crops(self, image):
        return (image.crop(box) for box in self.crop_boxes(image.size))

    def tiled_image_score(self, image, heat):
        return top_percent_score(heat)

    def blend_axis(self, start, end, total):
        length = end - start
        weights = self.bank.new_ones(length)
        overlap = 2 * length - total
        if overlap > 0 and length < total:
            ramp = (torch.arange(overlap, device=self.device) + 0.5) / overlap
            if start:
                weights[:overlap] = ramp
            else:
                weights[-overlap:] = ramp.flip(0)
        return weights

    @torch.inference_mode()
    def predict(self, image):
        boxes = tuple(self.crop_boxes(image.size))
        crop_width, crop_height = boxes[0][2:]
        scale = self.image_size / max(crop_width, crop_height)
        tile_w, tile_h = max(1, round(crop_width * scale)), max(1, round(crop_height * scale))
        width, height = image.size
        canvas_w = min(2 * tile_w, max(tile_w, round(width * scale)))
        canvas_h = min(2 * tile_h, max(tile_h, round(height * scale)))
        heat = self.bank.new_zeros((1, 1, canvas_h, canvas_w))
        weights = torch.zeros_like(heat)
        for box in boxes:
            x = 0 if box[0] == 0 else canvas_w - tile_w
            y = 0 if box[1] == 0 else canvas_h - tile_h
            features, (resized_w, resized_h) = self.encode(image.crop(box))
            grid = self.score_square(features)[:, :, :resized_h, :resized_w]
            blend = self.blend_axis(y, y + tile_h, canvas_h)[:, None] * self.blend_axis(x, x + tile_w, canvas_w)[None, :]
            y_slice, x_slice = slice(y, y + tile_h), slice(x, x + tile_w)
            heat[:, :, y_slice, x_slice] += grid * blend
            weights[:, :, y_slice, x_slice] += blend
        heat = heat / weights
        image_score = self.tiled_image_score(image, heat)
        restored = F.interpolate(heat, size=(height, width), mode="bilinear", align_corners=False)
        return float(image_score), restored[0, 0].cpu().numpy().astype(np.float32, copy=self.copy_output)


def line_contrast(image, *, dark_only=False):
    width, height = image.size
    scale = 1024 / max(width, height)
    rgb = cv2.resize(np.asarray(image), (max(1, round(width*scale)), max(1, round(height*scale))),
                     interpolation=cv2.INTER_AREA).astype(np.float32)
    rgb = cv2.GaussianBlur(rgb, (3, 3), 0.8)
    dark = -cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if dark_only:
        channels = dark
    else:
        red = rgb[:, :, 0] - (rgb[:, :, 1] + rgb[:, :, 2]) / 2
        channels = np.stack((dark, red), axis=-1)
    h, w = dark.shape
    padded = cv2.copyMakeBorder(channels, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    response = np.zeros_like(channels)
    for radius in (4, 8):
        diagonal = round(radius / np.sqrt(2))
        for dy, dx in ((0, radius), (radius, 0), (diagonal, diagonal), (diagonal, -diagonal)):
            first = padded[8+dy:8+dy+h, 8+dx:8+dx+w]
            second = padded[8-dy:8-dy+h, 8-dx:8-dx+w]
            np.maximum(response, channels - np.maximum(first, second), out=response)
    return response


def weight_heat(base, signal, scale):
    weight = 0.25 + 0.75 * signal / (signal + scale)
    return base * cv2.resize(weight, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_LINEAR)


class TiledPatchCoreWithStatisticalImageScore(TiledPatchCoreNormalFeatureModel):
    feature_mode = "patchcore_tiles_statistical_image_score"
    method = "overlapping layer2 PatchCore crops for localization and full-image layer2 statistics for scoring"

    def __init__(self, image_size=256):
        super().__init__(image_size)
        self.register_buffer("statistical_scale", torch.ones(()))
        self.dark_contrast_scale = None

    def enable_dark_contrast(self, extra, scale):
        if (not isinstance(extra, torch.Tensor) or extra.ndim != 2 or extra.shape[0] == 0
                or extra.shape[1] != self.bank.shape[1] or extra.dtype != self.bank.dtype
                or not torch.isfinite(extra).all() or not np.isfinite(scale) or scale <= 0):
            raise ValueError("Invalid calibrated bank or dark-line contrast scale")
        self.bank = torch.cat((self.bank, extra.to(self.bank.device)))
        self.dark_contrast_scale = float(scale)

    @torch.inference_mode()
    def predict(self, image):
        score, heat = super().predict(image)
        if self.dark_contrast_scale is not None:
            heat = weight_heat(heat, line_contrast(image, dark_only=True), self.dark_contrast_scale)
        return score, heat

    @torch.inference_mode()
    def fit(self, images):
        full_features = []

        def collect_images():
            for image in images:
                full_features.append(self.encode(image)[0])
                yield image

        residual = super().fit(collect_images())
        fit_normal_statistics(torch.cat(full_features), self.feature_mean, self.feature_variance, self.statistical_scale)
        return residual

    def tiled_image_score(self, image, heat):
        features, (width, height) = self.encode(image)
        grid = self.score_grid(features, self.feature_mean, self.feature_variance, self.statistical_scale)
        return top_percent_score(grid[:, :, :height, :width])


MODEL_TYPES = {
    NormalFeatureModel.feature_mode: NormalFeatureModel,
    MultilayerNormalFeatureModel.feature_mode: MultilayerNormalFeatureModel,
    FusionWithDeepImageScore.feature_mode: FusionWithDeepImageScore,
    PatchCoreNormalFeatureModel.feature_mode: PatchCoreNormalFeatureModel,
    PatchCoreWithStatisticalImageScore.feature_mode: PatchCoreWithStatisticalImageScore,
    FusedPatchCoreNormalFeatureModel.feature_mode: FusedPatchCoreNormalFeatureModel,
    FineFusedPatchCoreNormalFeatureModel.feature_mode: FineFusedPatchCoreNormalFeatureModel,
    TiledPatchCoreNormalFeatureModel.feature_mode: TiledPatchCoreNormalFeatureModel,
    TiledPatchCoreWithStatisticalImageScore.feature_mode: TiledPatchCoreWithStatisticalImageScore,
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
    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported baseline checkpoint version")
    feature_mode = checkpoint.get("feature_mode", NormalFeatureModel.feature_mode)
    if feature_mode == "dinov2_multilayer_tiles_resnet_image":
        from dino_patchcore import DinoTilesWithResNetScore
        model = DinoTilesWithResNetScore(checkpoint["image_size"], checkpoint["dark_scale"],
                                         tile_edge=checkpoint["tile_edge"], layers=checkpoint["layers"])
    elif feature_mode in ("dinov2_tiles_resnet_image", "dinov2_full_resnet_image"):
        from dino_patchcore import DinoTilesWithResNetScore, DinoFullWithResNetScore
        cls = DinoTilesWithResNetScore if feature_mode == DinoTilesWithResNetScore.feature_mode else DinoFullWithResNetScore
        model = cls(checkpoint["image_size"], checkpoint["dark_scale"])
    elif feature_mode in MODEL_TYPES:
        model = MODEL_TYPES[feature_mode](checkpoint["image_size"])
    else:
        raise ValueError(f"Unsupported checkpoint feature mode: {feature_mode}")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if "ceramic_dark_contrast" in checkpoint:
        if type(model) is not TiledPatchCoreWithStatisticalImageScore:
            raise ValueError("Ceramic dark contrast requires the integrated tiled checkpoint")
        config = checkpoint["ceramic_dark_contrast"]
        model.enable_dark_contrast(config["extra_descriptors"], config["scale"])
    return model.to(device).eval()
