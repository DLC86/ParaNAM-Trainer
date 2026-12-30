"""CycloneDX inventory of frozen files and Python distributions in the PyInstaller TOC."""
import ast
import hashlib
import importlib.metadata
import json
import re
import platform
import subprocess
import sys
import uuid
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def main():
    root = Path("dist") / ("ParaNAM Trainer.app" if sys.platform == "darwin" else "ParaNAM Trainer")
    if not root.is_dir():
        raise RuntimeError("Frozen bundle is missing")
    modules = set()
    for toc in Path("build").rglob("Analysis-00.toc"):
        def visit(value):
            if isinstance(value, (tuple, list)):
                if len(value) == 3 and isinstance(value[2], str) and value[2].startswith("PYMODULE") and isinstance(value[0], str):
                    modules.add(value[0].split(".")[0])
                for child in value:
                    visit(child)
        visit(ast.literal_eval(toc.read_text(encoding="utf-8")))
    mapping = importlib.metadata.packages_distributions()
    names = {name for mod in modules for name in mapping.get(mod, [])}
    components = []
    for name in sorted(names, key=str.casefold):
        components.append({"type": "library", "name": name,
                           "version": importlib.metadata.version(name),
                           "properties": [{"name": "paranam:evidence", "value": "PyInstaller analysis TOC"}]})
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            components.append({"type": "file", "name": relative,
                               "properties": [{"name": "paranam:symlink", "value": str(path.readlink())}]})
        elif path.is_file():
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            item = {"type": "file", "name": relative,
                    "hashes": [{"alg": "SHA-256", "content": digest}]}
            if re.match(r"(?i)(?:lib)?(?:ssl|crypto)(?:[-.0-9_]|$)", path.name):
                # Query the shipped binary's embedded version, not Python's
                # build-time ssl module which may link a different library.
                with path.open("rb") as source:
                    match = re.search(rb"OpenSSL [0-9]+\\.[0-9]+\\.[0-9]+[a-z]?", source.read())
                if match:
                    item["properties"] = [{"name": "paranam:embedded:openssl", "value": match.group().decode("ascii")}]
            components.append(item)
    # Identify Bolt as an application component, not merely an anonymous native file.
    if sys.platform in ("win32", "linux"):
        programs = [p for p in root.rglob("bolt.exe" if sys.platform == "win32" else "bolt")
                    if p.is_file() and p.parent.name == "bolt"]
        if len(programs) != 1:
            raise RuntimeError("Frozen bundle must contain exactly one Bolt executable")
        version = subprocess.check_output([str(programs[0].resolve()), "--version"], text=True).strip()
        match = re.search(r"Bolt\s+(\S+)", version)
        if not match:
            raise RuntimeError(f"Unrecognized Bolt version: {version}")
        pin = git("-C", "external/bolt", "rev-parse", "HEAD")
        components.append({"type": "application", "name": "Bolt", "version": match.group(1),
                           "licenses": [{"license": {"id": "GPL-3.0-only"}}],
                           "externalReferences": [{"type": "vcs", "url": "https://github.com/IllusionFpv/bolt-trainer"}],
                           "properties": [{"name": "paranam:git:source", "value": pin},
                                          {"name": "paranam:evidence", "value": programs[0].relative_to(root).as_posix()}]})
    for installer in sorted(Path("installers").iterdir()):
        if installer.is_file() and installer.name.endswith((".exe", ".dmg", ".deb", ".tar.gz")):
            with installer.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            components.append({"type": "file", "name": installer.name,
                               "hashes": [{"alg": "SHA-256", "content": digest}],
                               "properties": [{"name": "paranam:artifact", "value": "final installer"}]})
    properties = [
        {"name": "paranam:inventory:scope", "value": "Frozen bundle files and TOC-mapped Python distributions; native file versions may be unavailable"},
        {"name": "paranam:build:python", "value": platform.python_version()},
        {"name": "paranam:build:source", "value": git("rev-parse", "HEAD")},
    ]
    # external/cpugrad is the pinned submodule when checked out; in CI
    # (no submodule checkout) build_cpugrad.py fetches the same pin into
    # build/cpugrad-pnam. An empty submodule directory must not be read
    # as a checkout: git -C would report the parent repository instead.
    for prefix in ("", "native/cpugrad", "external/cpugrad", "build/cpugrad-pnam"):
        if prefix and not (Path(prefix) / ".git").exists():
            continue
        args = ["-C", prefix] if prefix else []
        if prefix:
            properties.append({"name": "paranam:git:source:" + prefix, "value": git(*args, "rev-parse", "HEAD")})
        for line in git(*args, "submodule", "status", "--recursive").splitlines():
            fields = line.strip().split()
            if len(fields) >= 2:
                properties.append({"name": "paranam:git:submodule:" + (prefix + "/" if prefix else "") + fields[1],
                                   "value": fields[0].lstrip("-+U")})
    data = {"bomFormat": "CycloneDX", "specVersion": "1.5",
            "serialNumber": "urn:uuid:" + str(uuid.uuid4()), "version": 1,
            "metadata": {"component": {"type": "application", "name": "ParaNAM Trainer"},
                         "properties": properties}, "components": components}
    Path(sys.argv[1]).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
