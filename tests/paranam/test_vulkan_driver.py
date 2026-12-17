"""The choice of Vulkan driver on macOS (no GPU or Mac needed)."""
import json
import os

import pytest

from paranam import vulkan_driver


@pytest.fixture
def mac(tmp_path, monkeypatch):
    """An Apple Silicon Mac with macOS 26 and both drivers in the SDK."""
    folder = tmp_path / "share/vulkan/icd.d"
    folder.mkdir(parents=True)
    for name in ("libkosmickrisp_icd.json", "MoltenVK_icd.json"):
        (folder / name).write_text("{}")
    monkeypatch.setattr(vulkan_driver, "manifest_folders", lambda: [folder])
    monkeypatch.setattr(vulkan_driver.sys, "platform", "darwin")
    monkeypatch.setattr(vulkan_driver.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(vulkan_driver.platform, "release", lambda: "25.0.0")
    # setenv then delenv: monkeypatch restores the variable even though select() writes it.
    for key in ("PARANAM_VULKAN_DRIVER", "VK_DRIVER_FILES"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    return monkeypatch


def _chosen():
    return os.path.basename(os.environ.get("VK_DRIVER_FILES", ""))


def test_prefers_kosmickrisp_over_the_sdk_default(mac):
    mac.setenv("VK_DRIVER_FILES", "MoltenVK_icd.json")
    assert vulkan_driver.select(lambda: True) == "KosmicKrisp"
    assert _chosen() == "libkosmickrisp_icd.json"


def test_falls_back_to_moltenvk(mac):
    assert vulkan_driver.select(lambda: False) == "MoltenVK"
    assert _chosen() == "MoltenVK_icd.json"


@pytest.mark.parametrize("machine, release", [("arm64", "24.6.0"), ("x86_64", "25.0.0")])
def test_older_macos_and_intel_use_moltenvk(mac, machine, release):
    mac.setattr(vulkan_driver.platform, "machine", lambda: machine)
    mac.setattr(vulkan_driver.platform, "release", lambda: release)
    assert vulkan_driver.select(lambda: True) == "MoltenVK"


def test_forced_driver_has_no_fallback(mac):
    mac.setenv("PARANAM_VULKAN_DRIVER", "kosmickrisp")
    assert vulkan_driver.select(lambda: False) == "KosmicKrisp"
    mac.setattr(vulkan_driver, "manifest_folders", lambda: [])
    with pytest.raises(RuntimeError, match="not found"):
        vulkan_driver.select(lambda: True)


@pytest.mark.parametrize("case", ["system", "no manifests", "not macOS"])
def test_leaves_the_loader_alone(mac, case):
    mac.setenv("VK_DRIVER_FILES", "mine.json")
    if case == "system":
        mac.setenv("PARANAM_VULKAN_DRIVER", "system")
    elif case == "no manifests":
        mac.setattr(vulkan_driver, "manifest_folders", lambda: [])
    else:
        mac.setattr(vulkan_driver.sys, "platform", "linux")
    assert vulkan_driver.select(lambda: True) is None
    assert os.environ["VK_DRIVER_FILES"] == "mine.json"


def test_packaged_drivers_point_inside_the_application(mac, tmp_path):
    base = tmp_path / "app"
    (base / "vulkan/icd.d").mkdir(parents=True)
    (base / "vulkan/libMoltenVK.dylib").write_text("")
    (base / "vulkan/icd.d/MoltenVK_icd.json").write_text(
        '{"ICD": {"library_path": "../../../lib/libMoltenVK.dylib", "api_version": "1.3.0"}}')
    mac.setattr(vulkan_driver.sys, "_MEIPASS", str(base), raising=False)
    mac.setattr(vulkan_driver, "_bundled", None)
    path = vulkan_driver.manifests()["moltenvk"]  # wins over the SDK's
    assert json.loads(path.read_text())["ICD"]["library_path"] == str(base / "vulkan/libMoltenVK.dylib")
