from pathlib import Path
import sys
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dense_dino import candidates, distances, locations
from run_dense_dino import dev_subset, select
from frozen_dense import FrozenDense, digest
from dino_patch_encoder import PatchEncoder


class DenseTests(unittest.TestCase):
    def test_matches_exhaustive_search(self):
        rng = torch.Generator().manual_seed(9)
        f, b = [F.normalize(torch.randn(n, 8, generator=rng)) for n in (7, 31)]
        p, q = [torch.rand(n, 2, generator=rng) for n in (7, 31)]
        actual = distances(f, p, b, q, chunk=3)
        raw = 1 - f @ b.T
        expected = torch.stack([raw.amin(1), (raw + .35 * torch.cdist(p,q).square()).amin(1)])
        torch.testing.assert_close(actual, expected.clamp(0,2) / 2)

    def test_geometry_and_scores(self):
        positions = locations((2,3), (28,42), "cpu")
        torch.testing.assert_close(positions[3], torch.tensor([.75, 1/6]))
        x = np.random.default_rng(33).random((37, 13), dtype=np.float32)
        for value in candidates(x, x, x).values():
            self.assertEqual(value.shape, x.shape)
            self.assertTrue(np.logical_and(value >= 0, value <= 1).all())
        for value in candidates(x, x*0, x*0).values():
            self.assertTrue(np.isfinite(value).all())

    def test_dev_only_selection(self):
        rows = [{"image":str(i), "label":int(i>0)} for i in range(100)]
        sub = dev_subset(rows, 20)
        self.assertEqual(len(sub), 20)
        self.assertIn(rows[0], sub)
        self.assertEqual(sub, dev_subset(rows[::-1], 20))
        metrics = dict(reference={"pixel_ap":.5}, fused={"pixel_ap":.509})
        self.assertEqual(select(metrics), "reference")
        metrics["fused"]["pixel_ap"] = .55
        self.assertEqual(select(metrics), "fused")

    @patch("frozen_dense.Reference")
    @patch("frozen_dense.dino_encoder")
    def test_frozen_rebuild_needs_only_normal_images(self, encoder, ref):
        encoder.return_value = PatchEncoder("dinov2_small", long_edge=42).eval()
        ref.return_value.predict.return_value = (.4, np.ones((24, 42), dtype=np.float32))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model, recipe = folder/"blend.pt", folder/"recipe.json"
            torch.save({}, model)
            normal = Image.new("RGB", (42, 24), "red")
            normal.save(folder/"0.png")
            cfg = {"selected":"detail", "train":["0.png"], "patches":6}
            recipe.write_text(json.dumps(dict(bundle=digest(model), edge=42, categories={"a":cfg})))
            frozen = FrozenDense("a", folder, model, recipe, device="cpu")
            score, heat = frozen.predict(Image.new("RGB",(42,24),"blue"))
            self.assertEqual(score, .4)
            self.assertEqual(heat.shape, (24,42))
            self.assertTrue(np.isfinite(heat).all())
            self.assertGreater(heat.max(), 0)


if __name__ == "__main__":
    unittest.main()
