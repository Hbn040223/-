"""DINOv2 patch localization and an independent ResNet image score."""
import numpy as np
import torch
from torch.nn import functional as F

from baseline import (NormalFeatureModel, TiledPatchCoreNormalFeatureModel,
                      line_contrast, top_percent_score, weight_heat)
from dino_patch_encoder import LONG_EDGE, PatchEncoder


class DinoPatchCore(TiledPatchCoreNormalFeatureModel):
    descriptor_stride = 14
    descriptor_channels = 768
    feature_mode = "dinov2_s14_patchcore"

    def __init__(self, encoder, tiled):
        torch.nn.Module.__init__(self)
        self.image_size = getattr(encoder, "long_edge", LONG_EDGE)
        if hasattr(encoder, "taps"):
            self.descriptor_channels = len(getattr(self, "layers", encoder.taps)) * 384
        self.copy_output = False
        self.encoder = encoder
        self.tiled = tiled
        self.register_buffer("bank", torch.zeros(self.bank_size, self.descriptor_channels))
        self.register_buffer("normal_scale", torch.ones(()))
        self.eval().requires_grad_(False)

    @property
    def device(self):
        return self.bank.device

    def encode(self, image):
        tokens, (gh, gw), (rh, rw) = self.encoder(image)
        return tokens.T.reshape(1, -1, gh, gw), (rw, rh)

    def training_crops(self, image):
        return super().training_crops(image) if self.tiled else (image,)

    def score_square(self, features):
        patches = features.flatten(2).transpose(1, 2)
        distance = torch.cdist(patches, self.bank).amin(-1) / self.descriptor_channels ** 0.5
        score = (distance / (distance + self.normal_scale)).reshape(1, 1, *features.shape[-2:])
        # Restore the complete patch grid first. The caller strips right/bottom padding.
        return F.interpolate(score, scale_factor=self.descriptor_stride, mode="bilinear", align_corners=False)

    def predict(self, image):
        return super().predict(image) if self.tiled else NormalFeatureModel.predict(self, image)


class DinoTilesWithResNetScore(NormalFeatureModel):
    """One self-contained checkpoint. No filename, category or mask is used at prediction."""

    feature_mode = "dinov2_tiles_resnet_image"
    tiled = True

    def __init__(self, image_size, dark_scale, *, tile_edge=LONG_EDGE, layers=(6, 12)):
        if image_size != LONG_EDGE:
            raise ValueError("Expected a 256-pixel long edge")
        if dark_scale is not None and (not np.isfinite(dark_scale) or dark_scale <= 0):
            raise ValueError("Expected a positive dark contrast scale")
        super().__init__(image_size)
        if tile_edge not in (256, 336) or tuple(layers) not in ((6, 12), (3, 6, 9, 12)):
            raise ValueError("Unsupported tile edge or feature layers")
        encoder = PatchEncoder("dinov2_small", long_edge=tile_edge)
        encoder.taps = tuple(layers)
        self.localizer = DinoPatchCore(encoder, tiled=self.tiled)
        self.dark_scale = dark_scale

    @torch.inference_mode()
    def predict(self, image):
        features, (width, height) = self.encode(image)
        score = top_percent_score(self.score_square(features)[:, :, :height, :width])
        self.localizer.copy_output = self.copy_output
        _, heat = self.localizer.predict(image)
        if self.dark_scale is not None:
            heat = weight_heat(heat, line_contrast(image, dark_only=True), self.dark_scale)
        return float(score), heat


class DinoFullWithResNetScore(DinoTilesWithResNetScore):
    """Keep the same image score but use a bank fitted on whole images."""

    feature_mode = "dinov2_full_resnet_image"
    tiled = False
