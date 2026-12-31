"""Installer-only payload policy and reproducible size diagnostics."""
import json
from pathlib import Path
import re

# The desktop is Qt Widgets; its platform, image, SVG and OpenGL support
# remains available. The optional declarative/PDF/web stacks are not used.
OPTIONAL_QT_MODULES = [
    "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets",
    "PySide6.QtQuickControls2", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
    "PySide6.QtVirtualKeyboard", "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
]
_QT_STACK = re.compile(
    r"^(?:lib)?qt(?:6)?(?:qml|quick|pdf|virtualkeyboard|webengine)", re.I
)
_LEGACY = re.compile(
    r"^(?:lib)?paranam_(?:fast_cpu(?:_[a-z0-9]+)?|vulkan_a2)\.(?:dll|dylib|so(?:\.\d+)*)$", re.I
)


def omit_payload(path):
    """Match only known redundant payloads, including macOS framework paths."""
    parts = str(path).replace("\\", "/").lower().split("/")
    name = parts[-1]
    if _LEGACY.fullmatch(name):
        return True
    if parts[-3:] == ["paranam", "assets", "inputtrunc.wav"]:
        return True
    # PyInstaller may create top-level symlinks for Qt shared libraries.
    if _QT_STACK.match(name):
        return True
    # Torch 2.10 imports torch.testing._internal.logging_tensor from
    # torch.utils.checkpoint at runtime; its name does not make it optional.
    if "pyside6" in parts or any(part.endswith(".framework") for part in parts):
        if any(_QT_STACK.match(part) for part in parts):
            return True
        if "qml" in parts or "qmltooling" in parts or "scenegraph" in parts:
            return True
        if any(token in name for token in ("virtualkeyboard", "qpdf", "qquick")):
            return True
    return False


def report_bundle(root, destination):
    """Measure files before installer compression; do not double-count symlinks."""
    root, destination = Path(root), Path(destination)
    groups, files, unexpected = {}, [], []
    for path in root.rglob("*"):
        # Check obsolete symlink names too, but never count their target twice.
        if not (path.is_file() or path.is_symlink()):
            continue
        rel = path.relative_to(root)
        if omit_payload(rel):
            unexpected.append(rel.as_posix())
        if path.is_symlink():
            continue
        parts = rel.parts
        if "_internal" in parts:
            parts = parts[parts.index("_internal") + 1:]
        elif "Frameworks" in parts:
            parts = parts[parts.index("Frameworks") + 1:]
        elif "Resources" in parts:
            parts = parts[parts.index("Resources") + 1:]
        group = parts[0] if parts else "(root)"
        size = path.stat().st_size
        groups[group] = groups.get(group, 0) + size
        files.append({"file": rel.as_posix(), "bytes": size})
    report = {
        "total_bytes": sum(groups.values()),
        "file_count": len(files),
        "groups": dict(sorted(groups.items(), key=lambda item: -item[1])),
        "largest_files": sorted(files, key=lambda item: -item["bytes"])[:50],
        "unexpected_payloads": unexpected,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen bundle: {report['total_bytes']:,} bytes in {len(files):,} files", flush=True)
    if unexpected:
        raise RuntimeError(f"Redundant payloads found in bundle: {unexpected}")
    return report

def report_installers(destination, installers):
    """Append exact sizes of this build's artifacts to the pre-compression report."""
    destination = Path(destination)
    report = json.loads(destination.read_text(encoding="utf-8"))
    artifacts = {}
    for installer in map(Path, installers):
        size = installer.stat().st_size
        artifacts[installer.name] = size
        print(f"Installer {installer.name}: {size:,} bytes", flush=True)
    report["installer_bytes"] = artifacts
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
