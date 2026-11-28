"""Regression checks for platform path and device handling."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import platform_entry


class PlatformContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "input"
        (self.root / "model").mkdir(parents=True)
        (self.root / "model/output.bin").write_bytes(b"test-path-placeholder")
        (self.root / "imgs").mkdir()
        self.param = {"algorithmType": 103, "modelPath": "/model/output.bin", "imagePath": "/imgs", "platType": 1}

    def invoke(self, available=True, extra=()):
        (self.root / "param.json").write_text(json.dumps(self.param), encoding="utf-8")
        arguments = ["platform_entry.py", "predict", "--input", str(self.root), "--output", str(Path(self.temp.name) / "output"), *extra]
        with patch.object(sys, "argv", arguments), patch.object(platform_entry.torch.cuda, "is_available", return_value=available), patch.object(platform_entry.subprocess, "run") as run:
            platform_entry.main()
            return run.call_args.args[0]

    def test_cpu_request_is_honored_even_when_gpu_available(self):
        command = self.invoke(available=True)
        self.assertEqual(command[command.index("--device") + 1], "cpu")

    def test_gpu_request_is_honored(self):
        self.param["platType"] = 2
        command = self.invoke(available=True)
        self.assertEqual(command[command.index("--device") + 1], "cuda")

    def test_gpu_request_fails_clearly_without_cuda(self):
        self.param["platType"] = 2
        with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
            self.invoke(available=False)

    def test_documented_typo_alias_is_supported(self):
        self.param["platTyppe"] = self.param.pop("platType")
        command = self.invoke()
        self.assertEqual(command[command.index("--device") + 1], "cpu")

    def test_conflicting_device_fields_are_rejected(self):
        self.param["platTyppe"] = 2
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.invoke()

    def test_explicit_cpu_override_for_smoke_checks(self):
        self.param["platType"] = 2
        command = self.invoke(available=False, extra=("--device", "cpu"))
        self.assertEqual(command[command.index("--device") + 1], "cpu")

    def test_wrong_algorithm_is_rejected(self):
        self.param["algorithmType"] = 2
        with self.assertRaisesRegex(ValueError, "algorithmType"):
            self.invoke()
        log = (Path(self.temp.name) / "output/reasoning.log").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(log), 2)
        self.assertEqual(log[0], "reasoning start")
        self.assertIn("reasoning error, code=0x80100000", log[1])

    def test_model_paths_resolve_inside_mount(self):
        expected = (self.root / "model/output.bin").resolve()
        for path in ("/model/output.bin", "model/output.bin", str(expected)):
            self.assertEqual(platform_entry.mounted_path(path, self.root), expected)

    def test_path_escape_is_rejected(self):
        (Path(self.temp.name) / "outside.bin").write_bytes(b"outside")
        with self.assertRaisesRegex(ValueError, "escapes"):
            platform_entry.mounted_path("../outside.bin", self.root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
