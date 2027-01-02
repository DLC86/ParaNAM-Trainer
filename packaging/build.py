"""Build a native installer on its target OS. End users never run this script."""

import argparse
import json
import os
from pathlib import Path
import platform
import plistlib
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parent.parent
VERSION = runpy.run_path(str(ROOT / "paranam" / "__init__.py"))["__version__"]


def run(*args):
    subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True)


def smoke_test(executable, report, environment):
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise RuntimeError(f"Packaged executable is missing or cannot be executed: {executable}")
    report.unlink(missing_ok=True)
    result = subprocess.run(
        [str(executable), "--self-test", str(report)], env=environment, timeout=180
    )
    if report.exists():
        print(report.read_text(encoding="utf-8"), flush=True)
    if result.returncode != 0 or not report.exists() or not json.loads(report.read_text())["ok"]:
        raise RuntimeError(f"Frozen application smoke test failed: {executable}")
    # The normal self-test uses offscreen Qt. Check the real desktop plugin
    # and version in every frozen installer, including the mounted macOS DMG.
    native_platform = {"darwin": "cocoa", "win32": "windows", "linux": "xcb"}[sys.platform]
    native_report = report.with_name("native-gui-smoke.json")
    native_report.unlink(missing_ok=True)
    native_environment = dict(environment, QT_QPA_PLATFORM=native_platform)
    command = [str(executable), "--native-gui-smoke", str(native_report)]
    if sys.platform == "linux" and (os.environ.get("GITHUB_ACTIONS") or not native_environment.get("DISPLAY")):
        xvfb = shutil.which("xvfb-run")
        if not xvfb:
            raise RuntimeError("Headless Linux installer builds require xvfb and xauth for native XCB validation")
        command = [xvfb, "-a", *command]
    native_result = subprocess.run(command, env=native_environment, timeout=90)
    if native_report.exists():
        print(native_report.read_text(encoding="utf-8"), flush=True)
    if native_result.returncode or not native_report.is_file() or not json.loads(native_report.read_text())["ok"]:
        raise RuntimeError(f"Frozen {native_platform} GUI smoke test failed")
    # Exercise the real isolated Kaggle entry point in the frozen process,
    # including no-console Windows builds, without credentials or network.
    cloud_report = report.with_name("kaggle-worker-smoke.json")
    cloud_report.unlink(missing_ok=True)
    cloud_result = subprocess.run([str(executable), "--kaggle-cli", str(cloud_report), "--version"],
                                  env=environment, timeout=90)
    if cloud_result.returncode or not cloud_report.is_file() or not json.loads(cloud_report.read_text())["ok"]:
        raise RuntimeError("Frozen Kaggle worker smoke test failed")


def main():
    parser = argparse.ArgumentParser()
    # Installer flavor label only (Inno Setup define / Debian staging name),
    # not a training device: the devices are GPU, CPU, Kaggle and Colab.
    # "Metal" is the legacy macOS label the workflows still pass.
    parser.add_argument("--flavor", default="CPU", choices=("CPU", "Metal"))
    parser.add_argument("--skip-freeze", action="store_true")
    args = parser.parse_args()
    from PIL import Image

    image = Image.open(ROOT / "paranam" / "assets" / "TTSLogo.png").convert("RGBA")
    image.save(
        ROOT / "packaging" / "icon.ico",
        sizes=[(16, 16), (32, 32), (48, 48), (256, 256)],
    )
    if sys.platform == "darwin":
        image.save(ROOT / "packaging" / "icon.icns")
    image.resize((256, 256), Image.Resampling.LANCZOS).save(
        ROOT / "packaging" / "icon.png"
    )
    installers = ROOT / "installers"
    installers.mkdir(exist_ok=True)
    if sys.platform == "darwin" and platform.machine() == "x86_64":
        os.environ["MACOSX_DEPLOYMENT_TARGET"] = "12.0"
    if not args.skip_freeze:
        from native_engine import build as build_playback

        build_playback()
        from build_cpugrad import build as build_cpugrad_engine

        # cpugrad engine (ParaNAM's pnam fork, based on IllusionFpv/cpugrad)
        # is the GPU+CPU training engine:
        # gpugrad Vulkan backend when the SDK is there, CPU-only otherwise.
        # SDK-enabled release builds require it (PARANAM_REQUIRE_VULKAN=1).
        # The old Vulkan A2 engine is no longer built into installers;
        # build_vulkan_a2.py remains only as the CI entry point that chains
        # this build. No CUDA/ROCm PyTorch runtime is bundled or downloaded.
        build_cpugrad_engine(required=os.environ.get("PARANAM_REQUIRE_VULKAN") == "1")
        run(
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "packaging/ParaNAM.spec",
        )
    bundle = ROOT / "dist" / "ParaNAM Trainer"
    arch = platform.machine().lower()
    if sys.platform == "win32":
        # The native GUI launcher starts immediately and holds the singleton
        # mutex while the frozen Core application runs. Internal CLI workers,
        # tests and installation modes are passed through unchanged.
        launcher = bundle / "ParaNAM Trainer.exe"
        # Embed the branded icon in the native launcher, not just in the Core,
        # so Start-menu and desktop shortcuts keep the same visual identity.
        resource = ROOT / "build" / "paranam-launcher.rc"
        resource.parent.mkdir(exist_ok=True)
        resource.write_text(
            # Windows resource scripts treat backslashes as escape prefixes.
            # Forward slashes keep the absolute drive path unambiguous for rc.exe.
            '1 ICON "' + (ROOT / "packaging" / "icon.ico").resolve().as_posix() + '"\n',
            encoding="utf-8",
        )
        resource_binary = resource.with_suffix(".res")
        run("rc", "/nologo", f"/fo{resource_binary}", resource)
        run(
            "cl", "/nologo", "/O2", "/EHsc", "/std:c++17",
            "/DUNICODE", "/D_UNICODE", "/MT",
            str(ROOT / "native" / "windows_launcher.cpp"),
            "/link", "/SUBSYSTEM:WINDOWS",
            f"/OUT:{launcher}", resource_binary, "user32.lib",
        )
        if not launcher.is_file() or not (bundle / "ParaNAM Trainer Core.exe").is_file():
            raise RuntimeError("Windows native launcher or frozen Core is missing")
        executable = launcher
    elif sys.platform == "darwin":
        executable = (
            ROOT
            / "dist"
            / "ParaNAM Trainer.app"
            / "Contents"
            / "MacOS"
            / "ParaNAM Trainer"
        )
    else:
        executable = bundle / "ParaNAM Trainer"
    if sys.platform == "darwin":
        if os.environ.get("PARANAM_CODESIGN_IDENTITY"):
            run("codesign", "--verify", "--deep", "--strict", "--verbose=2", executable.parents[2])
        with (executable.parents[1] / "Info.plist").open("rb") as stream:
            metadata = plistlib.load(stream)
        if any(
            metadata.get(key) != VERSION
            for key in ("CFBundleVersion", "CFBundleShortVersionString")
        ):
            raise RuntimeError(
                "macOS bundle version does not match the application version"
            )
    if sys.platform == "darwin" and arch == "x86_64":
        run(sys.executable, "packaging/verify_monterey.py", executable.parents[2])
    if os.environ.get("PARANAM_REQUIRE_VULKAN") == "1":
        name = {"win32": "paranam_cpugrad.dll", "darwin": "libparanam_cpugrad.dylib"}.get(
            sys.platform, "libparanam_cpugrad.so")
        if not any(bundle.rglob(name)):
            raise RuntimeError(f"The cpugrad engine ({name}) is missing from the frozen bundle")
    # Report the actual frozen payload, not the sizes of build-host wheels.
    from bundle_policy import report_bundle, report_installers

    size_report = ROOT / "build" / "bundle-size.json"
    report_bundle(executable.parents[2] if sys.platform == "darwin" else bundle, size_report)
    built_installers = []
    # Test the frozen bundle, not the developer's Python environment.
    smoke = ROOT / "build" / "bundle-smoke.json"
    from validate_bundle import (
        clean_environment,
        validate_training,
        validate_static,
    )

    environment = clean_environment()
    smoke_test(executable, smoke, environment)
    validate_training(executable, ROOT / "build")
    validate_static(executable, ROOT / "build")
    if sys.platform == "win32":
        compiler = shutil.which("ISCC")
        if not compiler:
            candidates = [
                Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)"))
                / f"Inno Setup {version}"
                / "ISCC.exe"
                for version in (7, 6)
            ]
            compiler = next((str(path) for path in candidates if path.exists()), None)
        if not compiler:
            raise RuntimeError(
                "Build host needs Inno Setup 6+. The application bundle is already in dist/."
            )
        run(
            compiler,
            f"/DBuildRoot={bundle}",
            f"/DOutputRoot={installers}",
            f"/DFlavor={args.flavor}",
            f"/DAppVersion={VERSION}",
            "packaging/windows.iss",
        )
        setup = installers / f"ParaNAM-Trainer-{VERSION}-Windows-x64-Setup.exe"
        if not setup.is_file():
            raise RuntimeError(
                "Windows installer version does not match the application version"
            )
        built_installers.append(setup)
    elif sys.platform == "darwin":
        stage = ROOT / "build" / ("dmg-" + arch)
        stage.mkdir(exist_ok=True)
        app = stage / "ParaNAM Trainer.app"
        if app.exists():
            raise RuntimeError("DMG staging folder exists; use a clean build directory")
        shutil.copytree(ROOT / "dist" / "ParaNAM Trainer.app", app, symlinks=True)
        (stage / "Applications").symlink_to("/Applications")
        dmg = installers / f"ParaNAM-Trainer-{VERSION}-macOS-{arch}.dmg"
        # macOS runners occasionally report a transient "Resource busy" while
        # hdiutil is finalizing its disk-image device. Retry from a clean output
        # path instead of failing an otherwise successful application build.
        for attempt in range(3):
            dmg.unlink(missing_ok=True)
            try:
                run(
                    "hdiutil",
                    "create",
                    "-volname",
                    "ParaNAM Trainer",
                    "-srcfolder",
                    stage,
                    "-ov",
                    "-format",
                    "UDZO",
                    dmg,
                )
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
                delay = 5 * (attempt + 1)
                print(
                    f"hdiutil DMG creation failed; retrying in {delay}s "
                    f"(attempt {attempt + 2}/3)",
                    flush=True,
                )
                time.sleep(delay)
        if os.environ.get("PARANAM_CODESIGN_IDENTITY"):
            run("codesign", "--sign", os.environ["PARANAM_CODESIGN_IDENTITY"], "--timestamp", dmg)
            profile = os.environ.get("PARANAM_NOTARY_PROFILE")
            if not profile:
                raise RuntimeError("Signed release requires configured notarization")
            run("xcrun", "notarytool", "submit", dmg, "--keychain-profile", profile,
                "--keychain", os.environ["PARANAM_NOTARY_KEYCHAIN"], "--wait")
            run("xcrun", "stapler", "staple", dmg)
            run("xcrun", "stapler", "validate", dmg)
        # Exercise the app inside the actual read-only image sent to users.
        with TemporaryDirectory(prefix="verify-dmg-", dir=ROOT / "build") as temporary:
            temp = Path(temporary)
            mount = temp / "volume"
            mount.mkdir()
            run("hdiutil", "attach", "-readonly", "-nobrowse", "-mountpoint", mount, dmg)
            try:
                packaged_app = mount / app.name
                with (packaged_app / "Contents" / "Info.plist").open("rb") as stream:
                    packaged_metadata = plistlib.load(stream)
                if packaged_metadata["CFBundleExecutable"] != executable.name:
                    raise RuntimeError("The DMG bundle points Finder at the wrong executable")
                smoke_test(
                    packaged_app / "Contents" / "MacOS" / executable.name,
                    temp / "smoke.json",
                    environment,
                )
            finally:
                run("hdiutil", "detach", mount)
        built_installers.append(dmg)
    else:
        package = ROOT / "build" / ("deb-" + args.flavor.lower())
        target = package / "opt" / "paranam-trainer"
        if target.exists():
            raise RuntimeError(
                "Debian staging folder exists; use a clean build directory"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(bundle, target, symlinks=True, copy_function=os.link)
        desktop = package / "usr" / "share" / "applications"
        desktop.mkdir(parents=True, exist_ok=True)
        (desktop / "paranam-trainer.desktop").write_text(
            "[Desktop Entry]\nType=Application\nName=ParaNAM Trainer\n"
            'Exec="/opt/paranam-trainer/ParaNAM Trainer"\nIcon=paranam-trainer\n'
            "Categories=AudioVideo;Audio;\nTerminal=false\n",
            encoding="utf-8",
        )
        icons = package / "usr" / "share" / "icons" / "hicolor" / "256x256" / "apps"
        icons.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "packaging" / "icon.png", icons / "paranam-trainer.png")
        control = package / "DEBIAN"
        control.mkdir()
        (control / "control").write_text(
            f"Package: paranam-trainer\nVersion: {VERSION}\nArchitecture: amd64\n"
            "Maintainer: DLC86\nSection: sound\nPriority: optional\n"
            "Depends: libc6 (>= 2.35), libasound2, libpulse0, libgl1, libegl1, libopengl0, "
            "libxkbcommon-x11-0, libxcb-cursor0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1, "
            "libxcb-render-util0, libxcb-xinerama0, libxcb-xkb1, libxcb-shape0, libfontconfig1, libdbus-1-3\n"
            "Description: Guided parametric amp capture and HyperA2 training\n"
            " Bundles Python, Qt, the native cpugrad engine and the capture/playback dependencies.\n",
            encoding="utf-8",
        )
        deb = installers / f"ParaNAM-Trainer-{VERSION}-Linux-amd64.deb"
        run(
            "dpkg-deb",
            "-Zxz",
            "-z3",
            "--root-owner-group",
            "--build",
            package,
            deb,
        )
        built_installers.append(deb)
        if args.flavor == "CPU":
            # Portable folder for Linux distributions that do not use Debian packages.
            portable = installers / f"ParaNAM-Trainer-{VERSION}-Linux-x86_64.tar.gz"
            run(
                "tar",
                "-C",
                ROOT / "dist",
                "-czf",
                portable,
                "ParaNAM Trainer",
            )
            built_installers.append(portable)

    report_installers(size_report, built_installers)


if __name__ == "__main__":
    main()
