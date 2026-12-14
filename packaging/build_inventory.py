"""CycloneDX inventory of the build environment, not an extracted bundle SBOM."""
import importlib.metadata
import json
import platform
import subprocess
import sys
import uuid
from pathlib import Path


def main():
    packages = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            packages[(name.lower(), distribution.version)] = {
                "type": "library", "name": name, "version": distribution.version,
            }
    submodules = subprocess.check_output(
        ["git", "submodule", "status", "--recursive"], text=True
    ).splitlines()
    properties = [
        {"name": "paranam:inventory:scope", "value": "Python build environment; not exact shipped bundle"},
        {"name": "paranam:build:python", "value": platform.python_version()},
        {"name": "paranam:build:source", "value": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
    ]
    for line in submodules:
        fields = line.strip().split()
        if len(fields) >= 2:
            properties.append({"name": "paranam:git:submodule:" + fields[1],
                               "value": fields[0].lstrip("-+U")})
    data = {"bomFormat": "CycloneDX", "specVersion": "1.5",
            "serialNumber": "urn:uuid:" + str(uuid.uuid4()), "version": 1,
            "metadata": {"component": {"type": "application", "name": "ParaNAM Trainer"},
                         "properties": properties},
            "components": [packages[key] for key in sorted(packages)]}
    Path(sys.argv[1]).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
