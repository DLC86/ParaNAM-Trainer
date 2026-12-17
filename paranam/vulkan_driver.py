"""Which Vulkan driver the Vulkan A2 engine uses on macOS, and a check that runs both.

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
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

NAMES = {"kosmickrisp": "KosmicKrisp", "moltenvk": "MoltenVK"}


def manifest_folders():
    sdk = os.environ.get("VULKAN_SDK")
    folders = [Path(sdk) / "share/vulkan/icd.d"] if sdk else []
    folders += [Path(p) for p in ("/usr/local/share/vulkan/icd.d", "/usr/local/etc/vulkan/icd.d",
                                  "/opt/homebrew/share/vulkan/icd.d", "/opt/homebrew/etc/vulkan/icd.d",
                                  "/etc/vulkan/icd.d")]
    folders.append(Path.home() / ".local/share/vulkan/icd.d")
    return folders


def manifests():
    """Driver name -> its ICD manifest (libkosmickrisp_icd.json, MoltenVK_icd.json), the first folder winning."""
    found = {}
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
    from . import fast_cpu_model, vulkan_model
    rng = np.random.default_rng(5)
    pair = vulkan_model.VulkanPair(frames, batch, (.01, .01))
    pair.attach_spectral()
    weights = [_weights(pair.engines[s].count, c, rng) for s, c in enumerate(vulkan_model.CHANNELS)]
    samples = [(.3*rng.standard_normal(frames + vulkan_model.RECEPTIVE_FIELD)).astype(np.float32)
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
    print(f"  device: {pair.device}")
    print(f"  forward + backward + MRSTFT, {batch} windows of {frames}: {elapsed*1000:.1f} ms")
    if fast_cpu_model.library_path().is_file():
        for side, channels in enumerate(vulkan_model.CHANNELS):
            cpu = fast_cpu_model.Kernel(channels, frames, .01)
            out = cpu.forward(weights[side], samples[0])
            grad = cpu.backward(error[0].copy())
            print(f"  against Fast CPU, {channels} channels: output {_difference(y[side][0], out):.1e}, "
                  f"gradient {_difference(g[side][0], grad):.1e}")
    np.savez(output, lite=y[0], full=y[1], lite_gradient=g[0], full_gradient=g[1], mrstft=spectral)


def _difference(a, b):
    """Relative norm of a - b."""
    return float(np.linalg.norm(a - b)/max(np.linalg.norm(b), 1e-30))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--run":
        _run(sys.argv[2])
        return 0
    if sys.platform != "darwin":
        print("This check compares the two macOS Vulkan drivers; there is nothing to compare here.")
        return 0
    found = manifests()
    results, failed = {}, False
    with tempfile.TemporaryDirectory() as folder:
        for name, label in NAMES.items():
            print(f"{label}:", flush=True)
            if name not in found:
                print("  not installed (driver manifest not found)")
                failed = True
                continue
            output = Path(folder) / f"{name}.npz"
            # One process per driver: the loader reads the environment when the engine is created.
            code = subprocess.run([sys.executable, "-m", "paranam.vulkan_driver", "--run", str(output)],
                                  env={**os.environ, "PARANAM_VULKAN_DRIVER": name}).returncode
            if code:
                print(f"  FAILED (exit code {code})")
                failed = True
                continue
            with np.load(output) as data:
                results[name] = dict(data)
    if len(results) == 2:
        a, b = results["moltenvk"], results["kosmickrisp"]
        print("KosmicKrisp against MoltenVK: " + ", ".join(f"{k} {_difference(b[k], a[k]):.1e}" for k in a))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
