#!/usr/bin/env python3
"""Inventory Python imports that must be migrated. This is a static audit, not a runtime trace."""
import argparse
import ast
import json
from pathlib import Path
import sys

SCOPES = {
    "runtime": ("nam", "paranam", "colab"),
    "build": ("packaging", "scripts"),
    "tests": ("tests",),
}
DEFAULT_MODULES = ("torch", "pytorch_lightning", "lightning", "safetensors",
                   "numpy", "scipy", "librosa", "numba", "llvmlite", "wavio",
                   "sounddevice", "soundfile", "matplotlib", "PySide6", "pydantic",
                   "filelock", "cryptography", "psutil", "tqdm", "colab_cli", "kaggle")


def scan_file(path, root, scope, modules):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    results = []
    def record(node, name, kind):
        if any(name == target or name.startswith(target + ".") for target in modules):
            results.append({"path": path.relative_to(root).as_posix(), "line": node.lineno,
                            "scope": scope, "module": name, "kind": kind})
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                record(node, alias.name, "import")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            record(node, node.module, "from")
        elif isinstance(node, ast.Call) and node.args:
            fn = node.func
            literal = node.args[0]
            direct = isinstance(fn, ast.Name) and fn.id == "__import__"
            explicit = (isinstance(fn, ast.Attribute) and fn.attr == "import_module"
                        and isinstance(fn.value, ast.Name) and fn.value.id == "importlib")
            if (direct or explicit) and isinstance(literal, ast.Constant) and isinstance(literal.value, str):
                record(node, literal.value, "dynamic-literal")
    return results


def inventory(root, modules):
    root = Path(root).resolve()
    found = []
    for scope, dirs in SCOPES.items():
        for directory in dirs:
            for path in sorted((root / directory).rglob("*.py")):
                if "__pycache__" not in path.parts and not path.is_symlink():
                    found.extend(scan_file(path, root, scope, modules))
    return sorted(found, key=lambda x: (x["path"], x["line"], x["module"], x["kind"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--modules", nargs="+", default=DEFAULT_MODULES)
    args = parser.parse_args(argv)
    findings = inventory(args.root, args.modules)
    report = {"schema_version": 1, "scope": "static imports and explicit literal dynamic imports",
              "modules": list(args.modules), "findings": findings}
    data = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data, encoding="utf-8")
        print(f"Recorded {len(findings)} import sites in {args.output}")
    else:
        sys.stdout.write(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
