"""Pin/fetch/GPU-mode logic for the cpugrad native build (mocked, no network)."""
import importlib.util
from pathlib import Path
import re
import subprocess
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "packaging" / "build_cpugrad.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script():
    module = load("build_cpugrad", SCRIPT)
    module._BUILT = False
    return module


def test_pin_is_the_pnam_revision(script):
    assert re.fullmatch(r"[0-9a-f]{40}", script.PIN)
    assert script.URL == "https://github.com/DLC86/cpugrad-PNAM.git"
    assert script.BRANCH == "pnam"
    assert script.SOURCE == ROOT / "build" / "cpugrad-pnam"
    # The CMake placeholder/engine contract and the cloud bundle agree on names.
    assert script.CLOUD_LIBRARY == "libparanam_cpugrad.so"


def test_pin_matches_tracked_cpugrad_submodule(script):
    # The tracked gitlink is the independent source of truth. No checkout
    # of the submodule (or network access) is required to read it.
    if not (ROOT / ".git").exists():
        pytest.skip("source archive has no tracked gitlink")
    entry = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "--stage", "--", "external/cpugrad"],
        text=True,
    ).strip()
    metadata, path = entry.split("\t", 1)
    mode, sha, stage = metadata.split()
    assert (mode, stage, path) == ("160000", "0", "external/cpugrad")
    assert script.PIN == sha, "Update the build pin and cpugrad gitlink together"


@pytest.mark.parametrize("gpu,env,required,expected", [
    (None, {}, False, "AUTO"),
    (None, {"PARANAM_CPUGRAD_GPU": "off"}, False, "OFF"),
    ("on", {"PARANAM_CPUGRAD_GPU": "OFF"}, False, "ON"),
    (None, {}, True, "ON"),
    ("AUTO", {}, True, "ON"),
])
def test_resolve_gpu_mode(script, gpu, env, required, expected):
    assert script.resolve_gpu_mode(gpu, required, env) == expected


def test_resolve_gpu_mode_rejects_bad_values(script):
    with pytest.raises(ValueError, match="AUTO, ON, OFF"):
        script.resolve_gpu_mode("metal", False, {})
    with pytest.raises(ValueError, match="contradicts"):
        script.resolve_gpu_mode("OFF", True, {})
    with pytest.raises(ValueError, match="contradicts"):
        script.resolve_gpu_mode(None, True, {"PARANAM_CPUGRAD_GPU": "OFF"})


@pytest.mark.parametrize("mode,sdk,required,expected", [
    ("OFF", True, False, False),
    ("OFF", False, False, False),
    ("AUTO", True, False, True),
    ("AUTO", False, False, False),   # CPU-only engine still builds
    ("ON", True, False, True),
    ("ON", False, False, None),      # optional build skips
])
def test_gpu_enabled(script, mode, sdk, required, expected):
    assert script.gpu_enabled(mode, sdk, required) is expected


def test_gpu_enabled_required_without_sdk_raises(script):
    with pytest.raises(RuntimeError, match="Vulkan SDK is required"):
        script.gpu_enabled("ON", False, True)


def test_fetch_pinned_fresh_checkout(script, tmp_path):
    calls = []
    source = tmp_path / "cpugrad-pnam"
    result = script.fetch_pinned(source, run=lambda *cmd: calls.append(cmd),
                                 head=lambda path: script.PIN)
    assert result == source
    flat = [" ".join(map(str, cmd)).replace("\\", "/") for cmd in calls]
    assert flat[0] == f"git init {source.as_posix()}"
    assert flat[1] == f"git -C {source.as_posix()} remote add origin {script.URL}"
    # Pinned fetch (never the branch tip), detached checkout, recursive submodules.
    assert any(f"fetch --depth 1 origin {script.PIN}" in cmd for cmd in flat)
    assert f"git -C {source.as_posix()} checkout --detach {script.PIN}" in flat
    assert any("submodule update --init --recursive" in cmd for cmd in flat)
    assert not any(script.BRANCH in cmd.split() for cmd in flat)


def test_fetch_pinned_reuses_checkout_at_pin(script, tmp_path):
    source = tmp_path / "cpugrad-pnam"
    (source / "cpugrad").mkdir(parents=True)
    (source / "cpugrad" / "OuterProduct.h").write_text("// pinned\n")
    calls = []
    script.fetch_pinned(source, run=lambda *cmd: calls.append(cmd),
                        head=lambda path: script.PIN)
    flat = [" ".join(map(str, cmd)) for cmd in calls]
    assert not any({"fetch", "checkout"} & set(cmd.split()) for cmd in flat)
    assert any("submodule update --init --recursive" in cmd for cmd in flat)


def test_fetch_pinned_rejects_wrong_revision(script, tmp_path):
    source = tmp_path / "cpugrad-pnam"
    (source / "cpugrad").mkdir(parents=True)
    (source / "cpugrad" / "OuterProduct.h").write_text("// stale\n")
    with pytest.raises(RuntimeError, match="must be " + script.PIN):
        script.fetch_pinned(source, run=lambda *cmd: None, head=lambda path: "0" * 40)


def test_harvest_licenses(script, tmp_path):
    source = tmp_path / "cpugrad-pnam"
    files = {
        "LICENSE": "cpugrad MIT\n",
        "LICENSES/MIT.txt": "MIT text\n",
        "deps/NeuralAudio/LICENSE": "NeuralAudio\n",
        "deps/NeuralAudio/deps/eigen/COPYING.MPL2": "MPL\n",
        "deps/NeuralAudio/deps/eigen/README.md": "not a license\n",
        ".git/LICENSE": "git internals\n",
        "cpugrad/OuterProduct.h": "// code\n",
    }
    for name, text in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    output = tmp_path / "build" / "cpugrad"
    copied = script.harvest_licenses(source, output)
    names = sorted(path.name for path in copied)
    assert names == [
        "LICENSE-LICENSE.txt",
        "LICENSE-LICENSES-MIT.txt",
        "LICENSE-deps-NeuralAudio-LICENSE.txt",
        "LICENSE-deps-NeuralAudio-deps-eigen-COPYING.MPL2.txt",
    ]
    assert (output / "LICENSE-LICENSE.txt").read_text() == "cpugrad MIT\n"
    with pytest.raises(RuntimeError, match="No license files"):
        script.harvest_licenses(tmp_path / "empty", tmp_path / "out")


def test_cmake_options(script, tmp_path):
    source = tmp_path / "cpugrad-pnam"
    options = script.cmake_options(source, True, environ={}, platform="linux")
    assert options == [f"-DCPUGRAD_DIR={source}", "-DCPUGRAD_GPU=ON",
                       f"-DPARANAM_CPUGRAD_PIN={script.PIN}"]
    assert "-DCPUGRAD_GPU=OFF" in script.cmake_options(source, False, environ={})
    # macOS points FindVulkan at the SDK loader and fails loudly without it.
    sdk = tmp_path / "sdk"
    (sdk / "lib").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="Missing macOS Vulkan loader"):
        script.cmake_options(source, True, environ={"VULKAN_SDK": str(sdk)},
                             platform="darwin")
    (sdk / "lib" / "libvulkan.1.dylib").write_bytes(b"loader")
    options = script.cmake_options(source, True, environ={"VULKAN_SDK": str(sdk)},
                                   platform="darwin")
    assert f"-DVulkan_LIBRARY={sdk / 'lib' / 'libvulkan.1.dylib'}" in options


def test_build_skips_optional_gpu_without_sdk(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "sdk_available", lambda: False)
    monkeypatch.setattr(script, "fetch_pinned",
                        lambda: pytest.fail("skipped build must not fetch"))
    assert script.build(gpu="ON") is False
    assert "skipping the cpugrad engine" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="Vulkan SDK is required"):
        script.build(required=True)


def test_build_cpu_only_and_in_process_guard(script, monkeypatch, tmp_path):
    calls, staged = [], []
    monkeypatch.setattr(script, "sdk_available", lambda: False)
    monkeypatch.setattr(script, "windows_toolchain",
                        lambda: (["-DCMAKE_BUILD_TYPE=Release"], None, "fast-cpu"))
    monkeypatch.setattr(script, "linux_compiler", lambda: None)
    monkeypatch.setattr(script, "fetch_pinned", lambda: tmp_path / "cpugrad-pnam")
    monkeypatch.setattr(script, "engine_source", lambda: ROOT / "native/cpugrad")
    monkeypatch.setattr(script, "harvest_engine_licenses", lambda source, output: [])
    monkeypatch.setattr(script, "_run", lambda *cmd, env=None: calls.append(cmd))
    monkeypatch.setattr(script, "harvest_licenses",
                        lambda source, output: [output / "LICENSE-LICENSE.txt"])
    monkeypatch.setattr(script, "stage_cloud_library",
                        lambda licenses: staged.append(licenses))
    assert script.build() is True  # AUTO without SDK: CPU-only, not skipped
    flat = [" ".join(map(str, cmd)).replace("\\", "/") for cmd in calls]
    assert any("native/cpugrad" in cmd and "-DCPUGRAD_GPU=OFF" in cmd for cmd in flat)
    assert any(cmd.startswith("cmake --build") for cmd in flat)
    assert any(cmd.startswith("cmake --install") and cmd.endswith("paranam")
               for cmd in flat)
    assert staged == []  # a CPU-only DSO never enters the cloud bundle
    calls.clear()
    assert script.build() is True and calls == []  # chain + build.py hook: once
    assert script.build(force=True) is True and calls


def test_stage_cloud_library(script, tmp_path):
    root = tmp_path / "repo"
    (root / "paranam").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="missing"):
        script.stage_cloud_library([], root=root)
    (root / "paranam" / script.CLOUD_LIBRARY).write_bytes(b"\x7fELF cpugrad")
    license_file = tmp_path / "LICENSE-LICENSE.txt"
    license_file.write_text("MIT\n")
    staged = script.stage_cloud_library([license_file], root=root)
    assert staged == root / "build" / "cloud-vulkan" / "libparanam_cpugrad.so"
    assert staged.read_bytes() == b"\x7fELF cpugrad"
    assert (staged.parent / "LICENSE-LICENSE.txt").read_text() == "MIT\n"


def test_cloud_bundle_requires_cpugrad_library(script, tmp_path, monkeypatch):
    cloud = load("cloud_vulkan", ROOT / "paranam" / "cloud_vulkan.py")
    # Only the cpugrad engine ships to cloud workers now.
    assert cloud.LIBRARIES == (script.CLOUD_LIBRARY,)
    root = tmp_path / "repo"
    staging = root / "build" / "cloud-vulkan"
    staging.mkdir(parents=True)
    (staging / "libparanam_vulkan_a2.so").write_bytes(b"old engine")
    (staging / "libparanam_fast_cpu.so").write_bytes(b"old engine")
    # A pre-cpugrad cloud artifact no longer satisfies the bundle check.
    assert cloud.library_files(root) == ()
    (staging / script.CLOUD_LIBRARY).write_bytes(b"cpugrad")
    assert [path.name for path in cloud.library_files(root)] == list(cloud.LIBRARIES)
    bundle = tmp_path / "paranam-source.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        for name in cloud.LIBRARIES:
            archive.writestr(f"paranam/{name}", b"lib")
    assert cloud.bundle_has_libraries(bundle)
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("paranam/libparanam_vulkan_a2.so", b"lib")
    assert not cloud.bundle_has_libraries(bundle)


def test_linux_compiler_probes_format_support(script):
    # CI clang++ is Clang 14 without <format>; it must be skipped for a
    # compiler that can actually compile the header cpugrad includes.
    paths = {"clang++": "/usr/bin/clang++", "g++-13": "/usr/bin/g++-13"}
    chosen = script.linux_compiler(
        which=lambda name: paths.get(name),
        probe=lambda path: path.endswith("g++-13"))
    assert chosen == "/usr/bin/g++-13"
    assert script.linux_compiler(
        which=lambda name: paths.get(name), probe=lambda path: False) is None


def test_submodule_source_requires_pin(script, tmp_path):
    sub = tmp_path / "external" / "cpugrad"
    assert script.submodule_source(sub) is None  # CI: not checked out
    (sub / "cpugrad").mkdir(parents=True)
    (sub / "cpugrad" / "OuterProduct.h").write_text("// pin\n")
    assert script.submodule_source(sub, head=lambda _: script.PIN) == sub
    with pytest.raises(RuntimeError, match="submodule must be"):
        script.submodule_source(sub, head=lambda _: "0" * 40)


def test_engine_pin_matches_tracked_submodule(script):
    record = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "--stage", "--", "native/cpugrad"],
        text=True).strip()
    mode, sha, stage, path = record.split()
    assert (mode, stage, path) == ("160000", "0", "native/cpugrad")
    assert sha == script.ENGINE_PIN


def test_engine_source_requires_pin(script, tmp_path):
    source = tmp_path / "engine"
    source.mkdir()
    (source / "engine.cpp").write_text("// pinned engine")
    assert script.engine_source(source, head=lambda _: script.ENGINE_PIN) == source
    with pytest.raises(RuntimeError, match="PNAM-Engine submodule must be"):
        script.engine_source(source, head=lambda _: "0" * 40)
