import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'src/wht_tiles')]
import predict
import runtime_c
import operators_c


class OutputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.images = Path(tmp.name)
        Image.new('RGB', (8, 8)).save(self.images/'sample.png')
        self.model = Mock()
        self.model.state_dict.return_value = {}
        self.model.predict.return_value = (.1, np.zeros((8, 8), dtype='f'))

    def test_completion_requires_both_files(self):
        original = Path.write_text
        for target in ('pred.json', 'inference.json', None):
            out = self.images/str(target)
            argv = ['predict', '--model', 'unused', '--images', str(self.images), '--out', str(out)]

            def write(path, *args, **kwargs):
                if path.name == target:
                    raise OSError('write failed')
                return original(path, *args, **kwargs)

            with self.subTest(target=target), patch.object(sys, 'argv', argv), \
                    patch.object(predict, 'load_model', return_value=self.model), \
                    patch.object(Path, 'write_text', write):
                if target:
                    with self.assertRaisesRegex(OSError, 'write failed'):
                        predict.main()
                else:
                    predict.main()
                log = (out/'reasoning.log').read_text()
                self.assertEqual('close success' in log, target is None)
                self.assertEqual('reasoning error' in log, target is not None)

    def test_candidate_closed_on_save_failure(self):
        out = self.images/'out'
        argv = ['runtime', '--bank', '.', '--data', '.', '--images', str(self.images),
                '--out', str(out), '--operators', 'exact']
        with patch.object(sys, 'argv', argv), patch.object(runtime_c, 'setup'), \
                patch.object(runtime_c, 'Runtime'), \
                patch.object(operators_c, 'Candidate', return_value=self.model), \
                patch.object(np, 'save', side_effect=OSError('save failed')):
            with self.assertRaisesRegex(OSError, 'save failed'):
                runtime_c.main()
        self.model.close.assert_called_once_with()
        self.assertFalse((out/'pred.json').exists())
