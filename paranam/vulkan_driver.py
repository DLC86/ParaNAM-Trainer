"""Which Vulkan driver cpugrad uses on macOS, and a check that runs both.

macOS has two Vulkan-on-Metal drivers, both in the LunarG SDK: KosmicKrisp (conformant; Apple Silicon with
macOS 26 or later) and MoltenVK (portability subset; any Mac). PARANAM_VULKAN_DRIVER chooses:

    auto (default)  KosmicKrisp where it can run, MoltenVK as fallback and everywhere else
    kosmickrisp     only that driver, no fallback
    moltenvk        only that driver, no fallback
    system          leave the Vulkan loader as configured (VK_DRIVER_FILES)

`auto` replaces VK_DRIVER_FILES in this process, because the SDK's setup-env.sh sets it to MoltenVK.
Elsewhere than macOS nothing changes.

`python -m paranam.vulkan_driver` runs the engine once on each driver found and compares their results.
"""
import atexit
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

NAMES = {"kosmickrisp": "KosmicKrisp", "moltenvk": "MoltenVK"}
NO_VULKAN_DEVICE = 77
ALLOW_PARAVIRTUAL = "--allow-paravirtual-kosmickrisp-unavailable"


def manifest_folders():
    sdk = os.environ.get("VULKAN_SDK")
    folders = [Path(sdk) / "share/vulkan/icd.d"] if sdk else []
    folders += [Path(p) for p in ("/usr/local/share/vulkan/icd.d", "/usr/local/etc/vulkan/icd.d",
                                  "/opt/homebrew/share/vulkan/icd.d", "/opt/homebrew/etc/vulkan/icd.d",
                                  "/etc/vulkan/icd.d")]
    folders.append(Path.home() / ".local/share/vulkan/icd.d")
    return folders


_bundled = None


def bundled_manifests():
    """The drivers inside the packaged application (packaging/ParaNAM.spec), with manifests written for where
    the application is now: the SDK's own manifests point to the SDK's folders."""
    global _bundled
    base = getattr(sys, "_MEIPASS", None)
    if base is None:
        return {}
    if _bundled is None:
        _bundled = {}
        for source in sorted((Path(base) / "vulkan/icd.d").glob("*.json")):
            data = json.loads(source.read_text(encoding="utf-8"))
            library = Path(base) / "vulkan" / Path(data["ICD"]["library_path"]).name
            names = [name for name in NAMES if name in source.name.lower()]
            if not names or not library.is_file():
                continue
            folder = Path(tempfile.mkdtemp(prefix="paranam-vulkan-"))
            atexit.register(shutil.rmtree, folder, ignore_errors=True)
            data["ICD"]["library_path"] = str(library)
            (folder / source.name).write_text(json.dumps(data), encoding="utf-8")
            _bundled[names[0]] = folder / source.name
    return _bundled


def manifests():
    """Driver name -> its ICD manifest (libkosmickrisp_icd.json, MoltenVK_icd.json): the packaged one, else
    the first folder's."""
    found = dict(bundled_manifests())
    for folder in manifest_folders():
        for path in sorted(folder.glob("*.json")):
            for name in NAMES:
                if name in path.name.lower():
                    found.setdefault(name, path)
    return found


def supports_kosmickrisp():
    """Apple Silicon with macOS 26 or later. The Darwin kernel release is used (25 is macOS 26) because
    platform.mac_ver() reports 16.0 or 10.16 to Pythons built against older SDKs."""
    return platform.machine() == "arm64" and int(platform.release().split(".")[0]) >= 25


def requested():
    value = os.environ.get("PARANAM_VULKAN_DRIVER", "auto").lower()
    if value not in ("auto", "system", *NAMES):
        raise RuntimeError("PARANAM_VULKAN_DRIVER must be auto, kosmickrisp, moltenvk or system")
    return value


def select(starts):
    """Point the Vulkan loader at one driver and return its display name (None: loader left alone).

    starts() tells whether an engine can be created with the current environment. Only one driver is left
    visible, so that the same GPU is not listed twice (PARANAM_VULKAN_DEVICES counts devices).
    """
    if sys.platform != "darwin":
        return None
    choice = requested()
    if choice == "system":
        return None
    found = manifests()
    if choice != "auto":
        if choice not in found:
            raise RuntimeError(f"{NAMES[choice]} requested but its driver manifest was not found "
                               "(install it with the Vulkan SDK and set VULKAN_SDK)")
        os.environ["VK_DRIVER_FILES"] = str(found[choice])
        return NAMES[choice]
    order = ["kosmickrisp", "moltenvk"] if supports_kosmickrisp() else ["moltenvk"]
    order = [name for name in order if name in found]
    previous = os.environ.get("VK_DRIVER_FILES")
    for i, name in enumerate(order):
        os.environ["VK_DRIVER_FILES"] = str(found[name])
        if i == len(order) - 1 or starts():  # the last one reports its own error to the caller
            return NAMES[name]
        print(f"WARNING: {NAMES[name]} did not start; trying {NAMES[order[i + 1]]}.", flush=True)
    if previous is None:
        os.environ.pop("VK_DRIVER_FILES", None)
    return None


def _weights(count, channels, rng):
    """Random A2 weights of a sensible scale (as in tests/paranam/test_vulkan_a2.py)."""
    c = channels
    parts = [np.full(c, 1.)]
    for k in [6]*14 + [15, 15] + [6]*7:
        parts += [np.full(c*c*k, 1/np.sqrt(c*k)), np.full(c, .1), np.full(c, .5), np.full(c*c, 1/np.sqrt(c)),
                  np.full(c, .1)]
    parts += [np.full(c*16, 1/np.sqrt(c*16)), np.full(1, .1)]
    scale = np.concatenate(parts)
    assert len(scale) == count
    return (rng.standard_normal(count)*scale).astype(np.float32)


def _run(output, frames=8192, batch=8, repeats=5):
    """One forward, backward and MRSTFT gradient on the driver of this process; results saved to `output`."""
    from . import fast_cpu_model, gpugrad_model
    rng = np.random.default_rng(5)
    pair = gpugrad_model.GpugradPair(frames, batch, (.01, .01), spectral=True)
    weights = [_weights(pair.engines[s].count, c, rng) for s, c in enumerate(gpugrad_model.CHANNELS)]
    samples = [(.3*rng.standard_normal(frames + gpugrad_model.RECEPTIVE_FIELD)).astype(np.float32)
               for _ in range(batch)]
    error = rng.standard_normal((batch, frames)).astype(np.float32)
    target = rng.normal(0, .1, (batch, frames)).astype(np.float32)

    def once():
        y = pair.forward(weights, samples)
        g = pair.backward([error, error])
        return y, g, pair.spectral[1].gradient(y[1], target)

    once()  # pipeline compilation is not timed
    start = time.perf_counter()
    for _ in range(repeats):
        y, g, spectral = once()
    elapsed = (time.perf_counter() - start)/repeats
    print(f"  device: {pair.device}; driver: {pair.driver}")
    print(f"  forward + backward + MRSTFT, {batch} windows of {frames}: {elapsed*1000:.1f} ms")
    cpu_checked = fast_cpu_model.library_path().is_file()
    if cpu_checked:
        for side, channels in enumerate(gpugrad_model.CHANNELS):
            cpu = fast_cpu_model.Kernel(channels, frames, .01)
            out = cpu.forward(weights[side], samples[0])
            grad = cpu.backward(error[0].copy())
            forward_error = _difference(y[side][0], out)
            gradient_error = _difference(g[side][0], grad)
            print(f"  against Fast CPU, {channels} channels: output {forward_error:.1e}, "
                  f"gradient {gradient_error:.1e}")
            if not (forward_error <= 1e-4 and gradient_error <= 1e-4):
                raise RuntimeError("cpugrad GPU differs from the FP32 CPU reference")
    from .fast_cpu_loss import spectral_gradient
    expected = spectral_gradient(y[1], target)
    np.testing.assert_allclose(spectral, expected, rtol=1e-3,
                               atol=1e-3 * np.abs(expected).max(), equal_nan=False)
    print(f"  MRSTFT relative error against CPU: {_difference(spectral, expected):.1e}")
    arrays = dict(lite=y[0], full=y[1], lite_gradient=g[0], full_gradient=g[1], mrstft=spectral)
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise RuntimeError("Non-finite Vulkan result")
    np.savez(output, **arrays, device=pair.device, driver=pair.driver, cpu_checked=cpu_checked)


def _difference(a, b):
    """Relative norm of a - b."""
    return float(np.linalg.norm(a - b)/max(np.linalg.norm(b), 1e-30))


def main(args=None):
    args = sys.argv[1:] if args is None else args
    if len(args) == 2 and args[0] == "--run":
        try:
            _run(args[1])
        except RuntimeError as error:
            # Distinguish the exact enumeration error from a broken ICD,
            # missing library, shader error, crash or numerical regression.
            no_device = str(error) == "Vulkan A2 engine unavailable: no Vulkan device" or (
                str(error).startswith("cpugrad GPU engine creation")
                and str(error).endswith(": No Vulkan devices found"))
            if requested() == "kosmickrisp" and no_device:
                print(f"  UNAVAILABLE: {error}", flush=True)
                return NO_VULKAN_DEVICE
            raise
        return 0
    if args not in ([], [ALLOW_PARAVIRTUAL]):
        raise ValueError(f"Unknown Vulkan check arguments: {args}")
    allow_paravirtual = args == [ALLOW_PARAVIRTUAL]
    if sys.platform != "darwin":
        print("This check compares the two macOS Vulkan drivers; there is nothing to compare here.")
        return 0
    found = manifests()
    worker = ([sys.executable, "--vulkan-check"] if getattr(sys, "frozen", False)
              else [sys.executable, "-m", "paranam.vulkan_driver"])
    results, failures, devices, drivers, cpu_checks = {}, {}, {}, {}, {}
    choices = dict(NAMES)
    if allow_paravirtual:
        choices["auto"] = "Automatic driver selection"
    with tempfile.TemporaryDirectory() as folder:
        for name, label in choices.items():
            print(f"{label}:", flush=True)
            if name != "auto" and name not in found:
                print("  FAILED: driver manifest not found")
                failures[name] = "missing"
                continue
            output = Path(folder) / f"{name}.npz"
            code = subprocess.run([*worker, "--run", str(output)],
                                  env={**os.environ, "PARANAM_VULKAN_DRIVER": name,
                                       "PARANAM_VULKAN_FP16": "0", "PARANAM_VULKAN_PACKED": "0"}).returncode
            if code:
                print(f"  {'UNAVAILABLE' if code == NO_VULKAN_DEVICE and name == 'kosmickrisp' else 'FAILED'} (exit code {code})")
                failures[name] = code
                continue
            with np.load(output, allow_pickle=False) as data:
                devices[name] = str(data["device"].item())
                drivers[name] = str(data["driver"].item())
                cpu_checks[name] = bool(data["cpu_checked"].item())
                results[name] = {key: data[key] for key in ("lite", "full", "lite_gradient", "full_gradient", "mrstft")}
    if allow_paravirtual:
        if not cpu_checks.get("moltenvk") or not cpu_checks.get("auto"):
            failures["cpu_reference"] = "missing successful CPU comparison"
        if (failures.get("kosmickrisp") == NO_VULKAN_DEVICE
                and "apple paravirtual" in devices.get("moltenvk", "").lower()
                and "moltenvk" in drivers.get("moltenvk", "").lower()
                and "moltenvk" in drivers.get("auto", "").lower()):
            del failures["kosmickrisp"]
            print("  SKIPPED: KosmicKrisp exposed no Vulkan device on the confirmed Apple Paravirtual GPU; physical Mac testing is still required.")
        if "auto" in results and "moltenvk" in results:
            selected = ("kosmickrisp" if "kosmickrisp" in drivers["auto"].lower()
                        else "moltenvk" if "moltenvk" in drivers["auto"].lower() else None)
            expected = "kosmickrisp" if supports_kosmickrisp() and "kosmickrisp" in results else "moltenvk"
            if selected != expected or selected not in results:
                failures["auto"] = f"expected {expected}, selected {drivers['auto']}"
            else:
                for key, reference in results[selected].items():
                    error = _difference(results["auto"][key], reference)
                    if not error <= (1e-3 if key == "mrstft" else 1e-4):
                        failures["auto"] = f"result mismatch: {key} ({error:.3g})"
                if "auto" not in failures:
                    print(f"  PASS: Automatic selected {selected}; results match the forced driver.")
    if "moltenvk" in results and "kosmickrisp" in results:
        a, b = results["moltenvk"], results["kosmickrisp"]
        print("KosmicKrisp against MoltenVK: " + ", ".join(f"{k} {_difference(b[k], a[k]):.1e}" for k in a))
    if failures:
        print(f"Vulkan check failed: {failures}")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
