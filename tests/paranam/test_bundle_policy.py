"""Regression checks for the installer-only policy (no native dependencies)."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


policy = load_module("bundle_policy", "packaging/bundle_policy.py")
signals = load_module("signals", "paranam/signals.py")


class BundlePolicyTest(unittest.TestCase):
    def test_only_retired_or_unused_payloads_are_excluded(self):
        for path in (
            "paranam/paranam_fast_cpu.dll", "paranam/libparanam_fast_cpu_avx512.so",
            "paranam/libparanam_fast_cpu_sve2.dylib",
            "paranam/paranam_vulkan_a2.dll", "paranam/libparanam_vulkan_a2.dylib",
            "paranam/libparanam_vulkan_a2.so", "libparanam_vulkan_a2.so.1",
            "paranam/assets/inputTrunc.wav", "PySide6/Qt6Qml.dll",
            "PySide6/Qt6Quick.dll", "PySide6/Qt6Pdf.dll",
            "PySide6/Qt/plugins/platforminputcontexts/qtvirtualkeyboardplugin.dll",
            "PySide6/Qt/lib/libQt6Qml.so.6", "libQt6Qml.so.6",
            "PySide6/Qt/lib/QtQuick.framework/Versions/A/QtQuick",
        ):
            self.assertTrue(policy.omit_payload(path), path)
        for path in (
            "paranam/paranam_cpugrad.dll", "paranam/native/paranam_playback.dll",
            "paranam/libparanam_cpugrad.so", "libvulkan.so.1",
            "paranam/assets/input-trunc-with-validation.wav",
            "PySide6/Qt6Core.dll", "PySide6/Qt6Widgets.dll", "PySide6/Qt6Svg.dll",
            "PySide6/opengl32sw.dll", "PySide6/Qt/plugins/platforms/qwindows.dll",
            "PySide6/Qt/plugins/imageformats/qjpeg.dll", "torch/lib/torch_cpu.dll",
            "torch/testing/_internal/logging_tensor.py",
            "torch/testing/_internal/common_utils.py",
        ):
            self.assertFalse(policy.omit_payload(path), path)

    def test_bundle_size_and_legacy_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "bundle"
            payload = root / "_internal" / "paranam" / "paranam_cpugrad.dll"
            payload.parent.mkdir(parents=True)
            payload.write_bytes(b"engine")
            report = Path(temp) / "report.json"
            self.assertEqual(policy.report_bundle(root, report)["total_bytes"], 6)
            self.assertEqual(json.loads(report.read_text())["groups"], {"paranam": 6})
            (payload.parent / "paranam_fast_cpu.dll").write_bytes(b"old")
            with self.assertRaises(RuntimeError):
                policy.report_bundle(root, report)

    def test_final_installer_sizes_are_separate_from_frozen_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            root = folder / "bundle"
            root.mkdir()
            (root / "core").write_bytes(b"0123456789")
            report = folder / "report.json"
            policy.report_bundle(root, report)
            setup = folder / "setup.exe"
            setup.write_bytes(b"123")
            (folder / "old.exe").write_bytes(b"stale")
            final = policy.report_installers(report, [setup])
            self.assertEqual(final["total_bytes"], 10)
            self.assertEqual(final["installer_bytes"], {"setup.exe": 3})
            self.assertEqual(json.loads(report.read_text()), final)

    def test_retired_vulkan_symlink_is_rejected_without_counting_target(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "bundle"
            root.mkdir()
            payload = root / "libparanam_cpugrad.so"
            payload.write_bytes(b"engine")
            link = root / "libparanam_vulkan_a2.so"
            try:
                link.symlink_to(payload.name)
            except OSError:
                self.skipTest("symlinks unavailable")
            report = Path(temp) / "report.json"
            with self.assertRaises(RuntimeError):
                policy.report_bundle(root, report)
            data = json.loads(report.read_text())
            self.assertEqual(data["total_bytes"], 6)
            self.assertEqual(data["unexpected_payloads"], [link.name])

    def test_runtime_manifest_does_not_require_source_only_wav(self):
        import hashlib
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "required.wav").write_bytes(b"test")
            records = [
                {"file": "required.wav", "sha256": hashlib.sha256(b"test").hexdigest()},
                {"file": "original.wav", "source_only": True, "sha256": "unused"},
            ]
            (folder / "manifest.json").write_text(json.dumps(records))
            with patch.object(signals, "asset_path", side_effect=lambda name: folder / name):
                self.assertEqual(signals.verify_assets(), records[:1])
                with self.assertRaises(RuntimeError):
                    signals.verify_assets(include_source=True)
                (folder / "required.wav").unlink()
                with self.assertRaises(RuntimeError):
                    signals.verify_assets()
