"""Small CPU-only checks. No competition data, downloaded weights or GPU required."""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import local_match as lm


class TestMatcher(unittest.TestCase):
    def test_normal_selection(self):
        torch.manual_seed(123)
        desc = torch.nn.functional.normalize(torch.randn(39, 9), dim=1)
        ids = lm.diverse_examples(desc)
        self.assertEqual(ids, lm.diverse_examples(desc))
        self.assertEqual(len(set(ids)), lm.REFERENCES_PER_PRODUCT)
        self.assertEqual(lm.diverse_examples(desc[:3]), [0, 1, 2])
        self.assertEqual(len(set(lm.diverse_examples(torch.ones_like(desc)))), len(ids))

    def test_aspect_and_color_evidence(self):
        for h, w in [(64, 64), (36, 240), (750, 257)]:
            image = np.zeros((h, w, 3), np.uint8)
            for side in (lm.GRID_SIDE, lm.FINE_SIDE):
                out = lm.prepare_rgb(image, side)
                self.assertEqual(out.shape[0] % 14, 0)
                self.assertEqual(out.shape[1] % 14, 0)
                self.assertLess(abs(out.shape[0] * out.shape[1] / (14*side)**2 - 1), .05)
        gray = np.full((17, 21, 3), 112, np.uint8)
        altered = gray.copy()
        altered[8:10, 10:12, 0] = 190
        references = [gray, gray, gray]
        np.testing.assert_array_equal(lm.color_weight(gray, references), np.ones(gray.shape[:2]))
        w = lm.color_weight(altered, references)
        self.assertGreater(w[8, 10], w[0, 0])
        self.assertGreater(w[8, 10], lm.color_weight(altered, [altered, gray])[8, 10])

    def test_smooth_surface_and_normal_borders(self):
        gray = np.full((96, 128, 3), 120, np.uint8)
        template = gray.copy()
        template[:12] = 40
        local = np.full(gray.shape[:2], .1, np.float32)
        rgb = gray.copy()
        rgb[40:44, 36:90, 0] = 160
        rgb[1:5, 36:90, 0] = 160
        field = lm.refine_smooth_surface(rgb, local, [template] * 6)
        self.assertTrue(np.isfinite(field).all() and field.min() >= 0 and field.max() <= 1)
        self.assertGreater(field[41, 64], field[3, 64])
        self.assertEqual(lm.central_contrast(gray), 0.0)
        textured = np.full_like(gray, 220)
        textured[:, ::2] = 30
        self.assertGreater(lm.central_contrast(textured), 8.)

    def test_two_scales_are_frozen_and_order_independent(self):
        gen = torch.Generator().manual_seed(101)
        tokens = [torch.randn(6, 12, generator=gen) for _ in range(3)]
        first = lm.project_bank(tokens, [(2, 3)] * 3, 8, 1)
        second = lm.project_bank(tokens, [(2, 3)] * 3, 9, 1)
        templates = [torch.full((8, 12, 3), 30 * i, dtype=torch.uint8) for i in range(3)]
        bank = dict(**first, fine=second, descriptions=torch.eye(3), templates=templates)
        matcher = lm.LocalMatcher(bank, "cpu")
        saved = [matcher.references.clone(), matcher.fine_references.clone()]
        with patch.object(lm, "prepare_rgb", return_value=np.zeros((28, 42, 3), np.uint8)), \
             patch.object(lm, "embed", return_value=(torch.tensor([[1., 0., 0.]]), tokens[1][None])):
            src = Image.new("RGB", (47, 31), (90, 80, 70))
            x, f = matcher.predict(None, src)
            matcher.predict(None, Image.new("RGB", (65, 65)))
            y, g = matcher.predict(None, np.asarray(src))
        self.assertTrue(0 <= x <= 1 and np.isfinite(f).all() and f.min() >= 0 and f.max() <= 1)
        self.assertEqual(f.shape, (31, 47))
        self.assertEqual(f.dtype, np.float32)
        self.assertEqual(x, y)
        np.testing.assert_array_equal(f, g)
        self.assertTrue(torch.equal(saved[0], matcher.references))
        self.assertTrue(torch.equal(saved[1], matcher.fine_references))

    def test_matches_direct_spatial_distance(self):
        # Three references with different grid sizes, padded with a sentinel.
        gen = torch.Generator().manual_seed(45)
        unit = lambda *shape: torch.nn.functional.normalize(torch.randn(*shape, generator=gen), dim=-1)
        query = unit(1, 6, 8)
        bank = torch.zeros(3, 8, 8+4)
        bank[:, :, -1] = -10
        direct = []
        for i, shape in enumerate([(2, 2), (1, 3), (2, 4)]):
            xy = lm.coordinates(shape, "cpu")
            t = unit(len(xy), 8)
            bank[i, :len(t), :8] = t
            bank[i, :len(t), 8:10] = xy * (2*lm.POSITION_COST)**.5
            bank[i, :len(t), -1] = -lm.POSITION_COST * xy.square().sum(1)
            penalty = lm.POSITION_COST * torch.cdist(lm.coordinates((2, 3), "cpu"), xy).square()
            direct.append((1 - query[0] @ t.T + penalty).amin(dim=1))
        data = dict(descriptions=unit(3, 4), projection=torch.eye(8), references=bank)
        matcher = lm.LocalMatcher(data, "cpu")
        snapshot = bank.clone()
        with patch.object(lm, "prepare_rgb", return_value=np.zeros((28, 42, 3), np.uint8)), \
             patch.object(lm, "embed", return_value=(unit(1, 4), query)):
            score, field = matcher.predict(None, Image.new("RGB", (3, 2)))
            score2, field2 = matcher.predict(None, np.zeros((2, 3, 3), np.uint8))
        expected = torch.stack(direct).amin(0).mul(.5).clamp(0, 1).view(2, 3)
        np.testing.assert_allclose(field, expected.numpy(), atol=2e-7)
        np.testing.assert_array_equal(field, field2)
        self.assertEqual(score, score2)
        self.assertTrue(0 <= score <= 1)
        self.assertTrue(torch.equal(snapshot, matcher.references))


if __name__ == "__main__":
    unittest.main()
