"""Unit tests for the migration import audit; no application dependencies required."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "audit_python_dependencies.py"
spec = importlib.util.spec_from_file_location("audit_python_dependencies", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class TestMigrationAudit(unittest.TestCase):
    def test_scopes_and_import_styles(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "paranam").mkdir()
            (root / "tests").mkdir()
            (root / "packaging").mkdir()
            (root / "paranam" / "worker.py").write_text(
                "import torch as t, numpy as np\n"
                "def run():\n    from pytorch_lightning import Trainer\n"
                "from .torch import local\n"
                "importlib.import_module('safetensors.torch')\n"
                "__import__('torch.utils')\n"
                "import torchvision\n", encoding="utf-8")
            (root / "tests" / "test_worker.py").write_text("import torch\n", encoding="utf-8")
            (root / "packaging" / "build.py").write_text("import torch\n", encoding="utf-8")
            findings = audit.inventory(root, ("torch", "pytorch_lightning", "safetensors"))
            self.assertEqual([(x["scope"], x["module"], x["kind"]) for x in findings], [
                ("build", "torch", "import"),
                ("runtime", "torch", "import"),
                ("runtime", "pytorch_lightning", "from"),
                ("runtime", "safetensors.torch", "dynamic-literal"),
                ("runtime", "torch.utils", "dynamic-literal"),
                ("tests", "torch", "import"),
            ])
            self.assertEqual([x["line"] for x in findings if x["scope"] == "runtime"], [1, 3, 5, 6])

    def test_invalid_source_fails_instead_of_silently_skipping(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "paranam").mkdir()
            (root / "paranam" / "bad.py").write_text("import (", encoding="utf-8")
            with self.assertRaises(SyntaxError):
                audit.inventory(root, ("torch",))


if __name__ == "__main__":
    unittest.main()
