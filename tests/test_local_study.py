"""Check the layer comparison, interpolated geometry and PR aggregation."""
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dino_local_study import LocalModel, extract, pixel_pr
from dino_patch_encoder import PatchEncoder
from dino_patchcore import DinoPatchCore
from run_local_study import METHODS, choose


class LocalStudyTests(unittest.TestCase):
    def test_pr_matches_sklearn_including_ties(self):
        rng = np.random.default_rng(27)
        for values in (1, 5, 256, 65536):
            ys = [rng.random((11, 31)) < .1, np.zeros((18, 9), dtype=bool)]
            scores = [rng.integers(values, size=y.shape) / values for y in ys]
            result = pixel_pr(ys, scores)
            labels, pred = [np.concatenate([x.ravel() for x in seq]) for seq in (ys, scores)]
            p, r, _ = precision_recall_curve(labels, pred)
            self.assertAlmostEqual(result["pixel_ap"], average_precision_score(labels, pred), places=12)
            self.assertAlmostEqual(result["pixel_f1"], np.max(2*p*r/(p+r+1e-7)), places=12)

    def test_development_selection(self):
        scores = {m: {"pixel_ap": 0.2, "pixel_f1": 0.3} for m in METHODS}
        self.assertEqual(choose(scores), "previous")
        scores["336_pair"]["pixel_ap"] = .4
        self.assertEqual(choose(scores), "336_pair")
        scores["336_fusion"]["pixel_ap"] = .5
        self.assertEqual(choose(scores), "336_fusion")

    @torch.inference_mode()
    def test_shared_layers_match_standalone_outputs(self):
        torch.manual_seed(5)
        enc = PatchEncoder("dinov2_small", long_edge=336).eval()
        models = {variant: LocalModel(enc, variant) for variant in ("pair", "fusion")}
        image = Image.new("RGB", (301, 43), "gray")
        fields = extract(models, image)
        self.assertEqual(len(fields), 4)
        for m in models.values():
            m.bank.normal_()
            shared = m.predict_cached(image, fields)
            enc.taps = m.layers
            direct = DinoPatchCore(enc, True)
            direct.bank.copy_(m.bank)
            self.assertEqual(direct.image_size, 336)
            self.assertEqual(shared.shape, (43, 301))
            np.testing.assert_array_equal(shared, direct.predict(image)[1])


if __name__ == "__main__":
    unittest.main()
