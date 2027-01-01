"""Checkpoint ESR dispatch tests without a Torch/PySide dependency."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from paranam import checkpoint_esr
from paranam.fast_cpu_options import LEGACY_DEVICE_MAP


class TestNativeESRDispatch(unittest.TestCase):
    def run_job(self, root, spec, evaluator):
        output = root / "esr.json"
        (root / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        workspace = SimpleNamespace(
            read_json=lambda path: json.loads(path.read_text(encoding="utf-8")),
            atomic_write_json=lambda path, value: path.write_text(
                json.dumps(value, allow_nan=False), encoding="utf-8"),
        )
        with patch.dict(sys.modules, {"paranam.workspace": workspace}), patch.object(
            checkpoint_esr, "evaluate_native", evaluator
        ):
            status = checkpoint_esr.run(root, output)
        return status, json.loads(output.read_text(encoding="utf-8"))

    def test_all_supported_devices_and_legacy_aliases_dispatch_natively(self):
        for device in ("auto", *LEGACY_DEVICE_MAP, None):
            with self.subTest(device=device), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                spec = {"preferences": {} if device is None else {"device": device}}
                from unittest.mock import Mock
                evaluate = Mock(return_value=({"epoch": 1}, [{"full": .2, "lite": float("nan")}]))
                status, result = self.run_job(root, spec, evaluate)
                self.assertEqual(status, 0)
                evaluate.assert_called_once_with(root.resolve(), spec)
                self.assertEqual(result, {"ok": True, "metrics": {"epoch": 1},
                                          "rows": [{"full": .2}]})

    def test_invalid_device_and_static_job_fail_without_evaluation(self):
        from unittest.mock import Mock
        for spec in ({"preferences": {"device": "unknown"}},
                     {"preferences": {"device": "cpu"}, "static_captures": [1]}):
            with tempfile.TemporaryDirectory() as temp:
                evaluate = Mock()
                status, result = self.run_job(Path(temp), spec, evaluate)
                self.assertEqual(status, 1)
                self.assertFalse(result["ok"])
                self.assertTrue(result["error"])
                evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
