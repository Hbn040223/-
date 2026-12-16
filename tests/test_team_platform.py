import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]
from team_fit import stage, make_index
from team_bundle import pack, unpack
from diagnose_platform import RegionCurve
from rebuild_c import verify_source
import platform_entry


class PlatformTeamTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.flat = self.root/'flat'
        self.flat.mkdir()
        self.img = self.root/'trainset'/'nameplate7/train/good/001.png'
        self.img.parent.mkdir(parents=True)
        Image.new('RGB', (8,8), (100,2,3)).save(self.img)
        self.idx = self.root/'index.json'
        self.idx.write_text(json.dumps(make_index(self.root/'trainset')))

    def test_unnamed_flat_has_no_product_route(self):
        (self.flat/'123.png').write_bytes(self.img.read_bytes())
        self.assertEqual(stage(self.flat, self.root/'generic'), 1)
        self.assertTrue((self.root/'generic/generic_00000/train/good/00000000.png').is_file())

    def test_index_recovers_opaque_name(self):
        (self.flat/'123.png').write_bytes(self.img.read_bytes())
        self.assertEqual(stage(self.flat, self.root/'restored', self.idx), 1)
        self.assertTrue((self.root/'restored/nameplate7/train/good/001.png').is_file())

    def test_unknown_or_duplicate_image_rejected(self):
        (self.flat/'0.png').write_bytes(b'unexpected')
        with self.assertRaises(ValueError):
            stage(self.flat, self.root/'unknown', self.idx)
        for i in range(2):
            (self.flat/f'{i}.png').write_bytes(self.img.read_bytes())
        with self.assertRaises(ValueError):
            stage(self.flat, self.root/'duplicate', self.idx)

    def test_path_escape_is_rejected(self):
        (self.flat/'0.png').write_bytes(self.img.read_bytes())
        entry = json.loads(self.idx.read_text())
        entry[0][1] = '../escape'
        self.idx.write_text(json.dumps(entry))
        with self.assertRaises(ValueError):
            stage(self.flat, self.root/'out', self.idx)

    def test_template_checksum_and_no_overwrite(self):
        for n in ('tiles.pt','references.json','model.pt'):
            (self.root/n).write_bytes(b'test')
        archive = self.root/'output.bin'
        pack(self.root, self.root/'trainset', archive)
        with self.assertRaises(FileExistsError):
            pack(self.root, self.root/'trainset', archive)
        target = self.root/'test'
        unpack(archive, target)
        self.assertEqual((target/'nameplate7/train/good/000000.png').read_bytes(), self.img.read_bytes())
        raw = archive.read_bytes()
        offset = raw.index(self.img.read_bytes())
        archive.write_bytes(raw[:offset]+b'x'+raw[offset+1:])
        with self.assertRaisesRegex(ValueError, 'checksum'):
            unpack(archive, self.root/'bad')

    def test_png_decoder(self):
        from omni_ad import decode_team_png, load_rgb
        for mode in ('RGB', 'L', 'RGBA', 'P', 'I;16'):
            p = self.root/'sample.png'
            Image.new(mode, (11, 9), 17).save(p)
            np.testing.assert_array_equal(decode_team_png(p.read_bytes()), load_rgb(p))

    def test_vendor(self):
        verify_source()

    def test_mode_forwarded(self):
        (self.root/'output.bin').touch()
        (self.root/'param.json').write_text(json.dumps(dict(
            algorithmType=103, platType=2, modelPath='/output.bin', imagePath='/flat')))
        argv = ['platform', 'predict', '--input', str(self.root), '--output', str(self.root/'log'),
                '--backend', 'team-c', '--operators', 'pipeline']
        with patch.object(sys, 'argv', argv), patch.object(platform_entry.torch.cuda, 'is_available', return_value=True), patch.object(platform_entry.subprocess, 'run') as call:
            platform_entry.main()
        self.assertEqual(call.call_args.args[0][-2:], ['--team-mode','pipeline'])

    def test_region_weighting(self):
        mask = np.array([[True,False,True,True]], dtype=bool)
        for heat, expected in ((mask,1.), (~mask,0.), (np.array([[1,0,0,0]]),.575)):
            metric = RegionCurve()
            metric.update(heat.astype('f'), mask)
            self.assertAlmostEqual(metric.area(), expected)
