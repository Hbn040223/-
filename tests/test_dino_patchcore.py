"""Check DINO patch-grid restoration and padding without downloading weights."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline import NormalFeatureModel, TiledPatchCoreWithStatisticalImageScore, load_model
from dino_patchcore import DinoPatchCore
from run_dino_holdout import package
from select_dino_modes import select_mode


class ConstantEncoder(torch.nn.Module):
    def forward(self, image):
        w, h = image.size
        rw, rh = [max(1, round(x * 256 / max(w, h))) for x in (w, h)]
        gh, gw = (rh + 13) // 14, (rw + 13) // 14
        tokens = torch.zeros(gh * gw, 768)
        tokens[:, 0] = 1
        return tokens, (gh, gw), (rh, rw)


class RestorationTests(unittest.TestCase):
    @patch("dino_patchcore.PatchEncoder", return_value=ConstantEncoder())
    def test_packaged_model_keeps_image_score_and_uses_new_bank(self, _encoder):
        image = Image.new("RGB", (93, 73), "gray")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bank = root / "bank.pt"
            torch.save({"bank": torch.zeros(2048, 768), "scale": torch.tensor(1.)}, bank)
            for cls, dark, mode in ((NormalFeatureModel, None, "full"), (NormalFeatureModel, None, "tiles"),
                                    (TiledPatchCoreWithStatisticalImageScore, 2.2, "tiles")):
                old = cls()
                if dark is not None:
                    old.statistical_scale.fill_(0.35)
                checkpoint = dict(format_version=1, image_size=256, state_dict=old.state_dict())
                # The original dumplings2 statistical checkpoint predates feature_mode.
                if cls != NormalFeatureModel or mode != "tiles":
                    checkpoint["feature_mode"] = old.feature_mode
                torch.save(checkpoint, root / "old.bin")
                package(root / "old.bin", root / "output.bin", {}, bank, dark, mode)
                model = load_model(root / "output.bin")
                self.assertEqual(model.localizer.tiled, mode == "tiles")
                score, heat = model.predict(image)
                self.assertEqual(score, old.predict(image)[0])
                expected = (0.25 if dark else 1.0) / (1 + np.sqrt(768))
                np.testing.assert_allclose(heat, expected, rtol=1e-5)

    def test_rectangles_and_crop_seams(self):
        for tiled in (False, True):
            model = DinoPatchCore(ConstantEncoder(), tiled)
            for size in ((191, 303), (401, 95), (117, 117)):
                with self.subTest(tiled=tiled, size=size):
                    score, heat = model.predict(Image.new("RGB", size))
                    self.assertEqual(heat.shape, size[::-1])
                    expected = 1 / (1 + np.sqrt(768))
                    np.testing.assert_allclose(heat, expected, rtol=1e-5)
                    self.assertAlmostEqual(score, expected, places=6)

    def test_selection_uses_ap_and_preserves_existing_model_on_ties(self):
        scores = {m: dict(pixel_ap=0.2, pixel_f1=0.4) for m in ("previous", "full", "tiles")}
        scores["tiles"]["pixel_f1"] = 0.6
        self.assertEqual(select_mode(scores), "previous")
        scores["full"]["pixel_ap"] = 0.25
        self.assertEqual(select_mode(scores), "full")
        scores["tiles"]["pixel_ap"] = 0.26
        self.assertEqual(select_mode(scores), "tiles")
        scores["full"]["pixel_ap"] = float("nan")
        with self.assertRaises(ValueError):
            select_mode(scores)


if __name__ == "__main__":
    unittest.main()
