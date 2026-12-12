"""Rebuild one selected class from normal training data. No evaluation files needed."""
from pathlib import Path
import json

import torch

from dense_dino import Dense, candidates
from gpu_blend import Reference, dino_encoder, digest, load_rgb


class FrozenDense:
    @torch.inference_mode()
    def __init__(self, category, normal_dir, bundle_path=Path("blend.pt"),
                 recipe_path=Path("reports/dino-dense/recipe.json"), device="cuda"):
        recipe = json.loads(Path(recipe_path).read_text(encoding="utf-8"))
        if digest(Path(bundle_path)) != recipe["bundle"]:
            raise ValueError("Expected the original reference model")
        bundle = torch.load(bundle_path, weights_only=True, map_location="cpu")
        self.ref = Reference(bundle, category, device)
        cfg = recipe["categories"][category]
        self.method = cfg["selected"]
        if self.method != "reference":
            self.dense = Dense(dino_encoder(bundle, recipe["edge"], device))
            paths = [Path(normal_dir)/name for name in cfg["train"]]
            if any(path.parent != Path(normal_dir) or path.suffix != ".png" for path in paths):
                raise ValueError("Invalid normal training filenames")
            self.dense.fit(load_rgb(path) for path in paths)
            if len(self.dense.bank) != cfg["patches"]:
                raise ValueError("Patch count differs from the training run")

    @torch.inference_mode()
    def predict(self, rgb_image):
        score, ref = self.ref.predict(rgb_image)
        if self.method == "reference":
            return score, ref
        return score, candidates(ref, *self.dense.predict(rgb_image))[self.method]
