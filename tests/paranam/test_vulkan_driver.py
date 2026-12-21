"""The choice of Vulkan driver on macOS (no GPU or Mac needed)."""
import json
import os
import platform
import sys
from types import SimpleNamespace

import pytest

from paranam import vulkan_driver, vulkan_model

HOST_PLATFORM = sys.platform
HOST_MACHINE = platform.machine()


@pytest.fixture
def mac(tmp_path, monkeypatch):
    """An Apple Silicon Mac with macOS 26 and both drivers in the SDK."""
    folder = tmp_path / "share/vulkan/icd.d"
    folder.mkdir(parents=True)
    for name in ("libkosmickrisp_icd.json", "MoltenVK_icd.json"):
        (folder / name).write_text("{}")
    monkeypatch.setattr(vulkan_driver, "manifest_folders", lambda: [folder])
    # Never change the shared sys/platform modules: lazily imported native
    # dependencies must see the real host architecture.
    simulated_sys = SimpleNamespace(platform="darwin", executable=sys.executable, argv=sys.argv)
    monkeypatch.setattr(vulkan_driver, "sys", simulated_sys)
    monkeypatch.setattr(vulkan_model, "sys", simulated_sys)
    monkeypatch.setattr(vulkan_driver, "platform",
                        SimpleNamespace(machine=lambda: "arm64", release=lambda: "25.0.0"))
    # setenv then delenv: monkeypatch restores the variable even though select() writes it.
    for key in ("PARANAM_VULKAN_DRIVER", "VK_DRIVER_FILES"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    return monkeypatch


def test_mac_fixture_does_not_change_host_architecture(mac):
    assert vulkan_driver.sys is not sys
    assert vulkan_driver.platform is not platform
    assert sys.platform == HOST_PLATFORM
    assert platform.machine() == HOST_MACHINE
    import soundfile
    assert soundfile.__libsndfile_version__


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



def test_macos_automatic_prefers_vulkan_over_metal(mac):
    from paranam import fast_cpu_model, vulkan_model
    from paranam.queue_controller import QueueController

    mac.setattr(vulkan_model, "available", lambda: True)
    mac.setattr(fast_cpu_model, "available", lambda: True)
    assert vulkan_model.training_device_supported()
    assert vulkan_model.training_device_available()
    entry = {"device": "auto"}
    assert QueueController._auto_can_try_vulkan(entry)

    # The GPU slot is chosen for Vulkan even when PyTorch Metal is unavailable.
    class Controller:
        _auto_can_try_vulkan = staticmethod(QueueController._auto_can_try_vulkan)
        _auto_has_gpu = staticmethod(lambda: False)

    controller = Controller()
    assert QueueController._local_slot(controller, entry) == "gpu"
    failed = dict(entry, automatic_vulkan_unavailable=True)
    assert not QueueController._auto_can_try_vulkan(failed)
    assert QueueController._local_slot(controller, failed) == "cpu"
    controller._auto_has_gpu = lambda: True
    assert QueueController._local_slot(controller, failed) == "gpu"
    mac.setattr(vulkan_model, "available", lambda: False)
    assert not QueueController._auto_can_try_vulkan(entry)


def test_macos_automatic_vulkan_on_intel(mac):
    from paranam import fast_cpu_model, vulkan_model
    from paranam.queue_controller import QueueController
    mac.setattr(vulkan_driver.platform, "machine", lambda: "x86_64")
    mac.setattr(vulkan_model, "available", lambda: True)
    mac.setattr(fast_cpu_model, "available", lambda: True)
    assert QueueController._auto_can_try_vulkan({"device": "auto"})
    assert vulkan_driver.select(lambda: True) == "MoltenVK"


def test_vulkan_mixed_precision_is_enabled_by_default():
    from paranam.fast_cpu_options import FAST_CPU_DEFAULTS
    assert FAST_CPU_DEFAULTS["fast_cpu_vulkan_16bit"] is True


@pytest.mark.parametrize("kosmic_code, device, auto_driver, auto_error, relaxed, expected", [
    (77, "Apple Paravirtual device", "MoltenVK", False, True, 0),
    (77, "Apple M4", "MoltenVK", False, True, 1),
    (1, "Apple Paravirtual device", "MoltenVK", False, True, 1),
    (77, "Apple Paravirtual device", "KosmicKrisp", False, True, 1),
    (77, "Apple Paravirtual device", "MoltenVK", True, True, 1),
    (77, "Apple Paravirtual device", "MoltenVK", False, False, 1),
    (0, "Apple M4", "KosmicKrisp", False, True, 0),
    (0, "Apple M4", "MoltenVK", False, True, 1),
])
def test_driver_check_does_not_hide_real_failures(mac, kosmic_code, device, auto_driver,
                                                  auto_error, relaxed, expected):
    import numpy as np
    from types import SimpleNamespace
    calls = []

    def run(command, env):
        name = env["PARANAM_VULKAN_DRIVER"]
        calls.append(name)
        assert env["PARANAM_VULKAN_FP16"] == env["PARANAM_VULKAN_PACKED"] == "0"
        if name == "kosmickrisp" and kosmic_code:
            return SimpleNamespace(returncode=kosmic_code)
        driver = {"kosmickrisp": "KosmicKrisp", "moltenvk": "MoltenVK", "auto": auto_driver}[name]
        arrays = {key: np.ones(3, dtype=np.float32)
                  for key in ("lite", "full", "lite_gradient", "full_gradient", "mrstft")}
        if name == "auto" and auto_error:
            arrays["lite"] *= 2
        np.savez(command[-1], **arrays, device=device, driver=driver, cpu_checked=True)
        return SimpleNamespace(returncode=0)

    mac.setattr(vulkan_driver, "subprocess", SimpleNamespace(run=run))
    assert vulkan_driver.main([vulkan_driver.ALLOW_PARAVIRTUAL] if relaxed else []) == expected
    assert calls == (["kosmickrisp", "moltenvk", "auto"] if relaxed else ["kosmickrisp", "moltenvk"])


@pytest.mark.parametrize("message, expected", [
    ("Vulkan A2 engine unavailable: no Vulkan device", 77),
    ("Vulkan A2 engine unavailable: no compute queue", None),
])
def test_worker_classifies_only_exact_missing_device(mac, message, expected):
    mac.setenv("PARANAM_VULKAN_DRIVER", "kosmickrisp")
    def fail(_):
        raise RuntimeError(message)
    mac.setattr(vulkan_driver, "_run", fail)
    if expected is None:
        with pytest.raises(RuntimeError, match="no compute queue"):
            vulkan_driver.main(["--run", "unused"])
    else:
        assert vulkan_driver.main(["--run", "unused"]) == expected


def test_explicit_macos_driver_availability(mac):
    from paranam import vulkan_model
    mac.setattr(vulkan_model, "training_device_available", lambda: True)
    assert vulkan_model.mac_driver_available("kosmickrisp")
    assert vulkan_model.mac_driver_available("moltenvk")
    mac.setattr(vulkan_driver.platform, "release", lambda: "24.6.0")
    assert not vulkan_model.mac_driver_available("kosmickrisp")
    assert vulkan_model.mac_driver_available("moltenvk")


@pytest.mark.parametrize("device", ["kosmickrisp", "moltenvk"])
def test_explicit_mac_driver_is_native_and_forced_without_fallback(mac, device):
    from paranam import fast_cpu_training as native
    from paranam.fast_cpu_options import uses_native_training
    from paranam.queue_controller import QueueController
    mac.setattr(native, "sys", vulkan_driver.sys)
    mac.delenv("PARANAM_FAST_CPU_ENGINE", raising=False)
    mac.setenv("PARANAM_VULKAN_DRIVER", "auto")
    assert uses_native_training({"device": device})
    assert native.effective_engine({}, device) == "vulkan"
    assert QueueController._local_slot(None, {"device": device}) == "gpu"
    with native._requested_mac_driver(device):
        assert vulkan_driver.requested() == device
        assert vulkan_driver.select(lambda: False) == vulkan_driver.NAMES[device]
    assert vulkan_driver.requested() == "auto"
