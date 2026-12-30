# Build on the target OS; all Python/Qt/native dependencies live inside this bundle.
import os
import sys
import platform
import runpy
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, collect_dynamic_libs, copy_metadata

root = Path(SPECPATH).parent
VERSION = runpy.run_path(str(root / "paranam" / "__init__.py"))["__version__"]
data = [(str(root / "LICENSE"), "licenses"),
        (str(root / "LICENSE-MIT"), "licenses"),
        (str(root / "CREDITS.md"), "licenses"),
        (str(root / "nam/_dependencies/auraloss/LICENSE"), "licenses/auraloss"),
        (str(root / "THIRD_PARTY_NOTICES.md"), "licenses")]
cloud_source = root / "build" / "paranam-source.zip"
cloud_source.parent.mkdir(parents=True, exist_ok=True)
runpy.run_path(str(root / "paranam" / "remote_training.py"))["source_bundle"](root, cloud_source)
if (root / "build" / "cloud-vulkan").is_dir():
    from paranam.cloud_vulkan import bundle_has_libraries
    if not bundle_has_libraries(cloud_source):
        raise RuntimeError("The frozen source bundle is missing the Linux cloud Vulkan libraries")
data.append((str(cloud_source), "paranam"))
if sys.platform == "win32":
    # build.py generates the multi-resolution icon before PyInstaller runs.
    # Make it available to Qt as well as the native launcher resource.
    data.append((str(root / "packaging" / "icon.ico"), "paranam/assets"))
for package in ("nam", "paranam", "pytorch_lightning", "lightning_fabric", "librosa", "scipy"):
    data += collect_data_files(package, excludes=["bolt/**"] if package == "paranam" else None)
# Lightning checks these paths on disk before importing checkpoint version info.
for package in ("pytorch_lightning", "lightning_fabric"):
    data += collect_data_files(package, includes=["__about__.py", "__version__.py"], include_py_files=True)
binaries = []
binaries += collect_dynamic_libs("paranam")
if sys.platform in ("win32", "linux"):
    # Bolt is a standalone executable, not a loaded library. Keep it as data
    # so PyInstaller does not collect/rewrite its host Vulkan dependencies.
    bolt = root / "paranam" / "bolt"
    for name in ("bolt.exe" if sys.platform == "win32" else "bolt", "loudness_input.wav"):
        path = bolt / name
        if not path.is_file():
            raise RuntimeError(f"Missing staged Bolt runtime: {path}")
        data.append((str(path), "paranam/bolt"))
    notices = root / "build" / "bolt" / "licenses-stage"
    if not (notices / "LICENSE.txt").is_file() or not (notices / "THIRD_PARTY.md").is_file():
        raise RuntimeError("Missing Bolt licenses; run build_bolt.py first")
    for path in sorted(notices.rglob("*")):
        if path.is_file():
            data.append((str(path), str(Path("licenses/bolt") / path.relative_to(notices).parent)))
for path in (root / "build/fast-cpu").glob("LICENSE-*.txt"):
    data.append((str(path), "licenses/fast-cpu"))
# cpugrad (ParaNAM pnam fork) licenses harvested by packaging/build_cpugrad.py;
# the build folder is build/cpugrad or build/cpugrad-clang (Windows clang-cl).
for folder in ("build/cpugrad", "build/cpugrad-clang"):
    for path in (root / folder).glob("LICENSE-*.txt"):
        data.append((str(path), "licenses/cpugrad"))
runtime = root / "external" / "playback-runtime"
for path, target in (
    (runtime / "LICENSE", "licenses/playback-plugin"),
    (runtime / "THIRD-PARTY-NOTICES.md", "licenses/playback-plugin"),
    (runtime / "external/nam_core_parametric/LICENSE", "licenses/playback-nam-core"),
    (runtime / "external/AudioDSPTools/LICENSE", "licenses/playback-audio-dsp"),
    (runtime / "external/nam_core_parametric/Dependencies/eigen/COPYING.MPL2", "licenses/playback-eigen"),
):
    data.append((str(path), target))
for package in ("torch", "scipy", "numpy"):
    binaries += collect_dynamic_libs(package)
try:
    data += collect_data_files("_sounddevice_data")
    binaries += collect_dynamic_libs("_sounddevice_data")
except Exception:
    pass
if sys.platform.startswith("linux"):
    import subprocess
    # Linux sounddevice wheels use the system PortAudio shared library. Ship it.
    listing = subprocess.check_output(["ldconfig", "-p"], text=True)
    paths = [line.split("=>")[-1].strip() for line in listing.splitlines() if "libportaudio.so.2" in line]
    if not paths:
        raise RuntimeError("Build host is missing libportaudio2")
    binaries.append((paths[0], "."))
    # No NVIDIA/CUDA libraries are bundled: GPU training is the native
    # cpugrad Vulkan backend, not PyTorch CUDA/ROCm.
if sys.platform == "darwin" and (root / "paranam" / "libparanam_cpugrad.dylib").is_file():
    # Keep the loader and portable ICD manifests together with the application.
    # Intel never uses KosmicKrisp; including its ARM-only library would break
    # the Intel/Monterey Mach-O checks.
    import json
    if not os.environ.get("VULKAN_SDK"):
        raise RuntimeError("VULKAN_SDK is required to package the macOS Vulkan engine and drivers")
    sdk = Path(os.environ["VULKAN_SDK"])
    binaries.append((str(sdk / "lib" / "libvulkan.1.dylib"), "."))
    # Retain original vendor license/notice files from the installed SDK
    # rather than substituting a generic license for all bundled drivers.
    for notice in sdk.rglob("*"):
        if (notice.is_file() and notice.name.lower().startswith(("license","copying","copyright","notice"))
                and any(part in str(notice.relative_to(sdk)).lower()
                        for part in ("vulkan","molten","kosmic","mesa","spirv","llvm"))):
            data.append((str(notice), str(Path("licenses/vulkan-sdk") / notice.relative_to(sdk).parent)))
    expected = {"moltenvk", "kosmickrisp"} if platform.machine() == "arm64" else {"moltenvk"}
    drivers = set()
    for manifest in (sdk / "share/vulkan/icd.d").glob("*.json"):
        names = [name for name in expected if name in manifest.name.lower()]
        if not names or names[0] in drivers:
            continue
        library = json.loads(manifest.read_text())["ICD"]["library_path"]
        binaries.append((os.path.normpath(manifest.parent / library), "vulkan"))
        data.append((str(manifest), "vulkan/icd.d"))
        drivers.add(names[0])
    if drivers != expected:
        raise RuntimeError(f"Missing macOS Vulkan drivers: {sorted(expected - drivers)}")
hidden = collect_submodules("nam.models") + collect_submodules("paranam")
# Include official cloud clients, resources, license/entry-point metadata
# and platform keyring backends in the desktop installer.
for package in ("colab_cli", "jupyter_kernel_client", "keyring", "kaggle", "kagglesdk", "jupytext"):
    hidden += collect_submodules(package)
    data += collect_data_files(package)
for distribution in ("google-colab-cli", "jupyter-kernel-client", "keyring", "kaggle", "kagglesdk", "jupytext"):
    data += copy_metadata(distribution, recursive=True)
hidden += ["nam.train.parametric", "sounddevice", "wavio", "filelock", "six", "threadpoolctl",
           "scipy.special._ufuncs_cxx", "pydantic.deprecated.decorator"]
# Bundled components must not drag their own test suites (or a foreign
# nam_trainer package, which is not part of this application) into the
# installer: collect_submodules/collect_data_files above would otherwise
# import them during analysis and ship them for unittest discovery to find.
hidden = [name for name in hidden
          if not name.startswith("nam_trainer")
          and ".tests" not in name
          and not name.rsplit(".", 1)[-1].startswith("test_")]
data = [(source, target) for source, target in data
        if "nam_trainer" not in Path(source).parts
        and "tests" not in Path(source).parts]
analysis = Analysis([str(root / "packaging" / "launcher.py")], pathex=[str(root)],
                    binaries=binaries, datas=data, hiddenimports=hidden,
                    excludes=["tkinter", "PyQt5", "PyQt6", "PySide2", "IPython", "notebook",
                              "pytest", "tensorboard", "transformers", "triton",
                              "nam_trainer"],
                    runtime_hooks=[str(root / "packaging" / "runtime.py")], noarchive=False)
pyz = PYZ(analysis.pure)
# The Windows Start-menu entry is a tiny Win32 executable so the shell never
# needs to wait for PyInstaller/Python/Torch startup. Worker invocations still
# use sys.executable, which points to the bundled Core process.
exe_name = "ParaNAM Trainer Core" if sys.platform == "win32" else "ParaNAM Trainer"
exe = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name=exe_name,
          debug=False, bootloader_ignore_signals=False, strip=False, upx=False, console=False,
          codesign_identity=os.environ.get("PARANAM_CODESIGN_IDENTITY") or None,
          entitlements_file=str(root / "packaging" / "macos-entitlements.plist") if os.environ.get("PARANAM_CODESIGN_IDENTITY") else None,
          icon=str(root / "packaging" / "icon.ico") if sys.platform == "win32" and (root / "packaging" / "icon.ico").exists() else None)
bundle = COLLECT(exe, analysis.binaries, analysis.datas, strip=False, upx=False, name="ParaNAM Trainer")
if sys.platform == "darwin":
    app = BUNDLE(bundle, name="ParaNAM Trainer.app", bundle_identifier="com.dlc86.paranamtrainer",
                 icon=str(root / "packaging" / "icon.icns"),
                 info_plist={"CFBundleShortVersionString":VERSION, "CFBundleVersion":VERSION,
                             "NSMicrophoneUsageDescription":"Record your rig and timing loopback to create an amp model.",
                             "NSHighResolutionCapable":True,
                              "LSMinimumSystemVersion":("12.0" if platform.machine() == "x86_64" else "14.0")})

