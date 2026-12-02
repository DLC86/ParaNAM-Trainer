"""Replace the existing 0.8.6 draft assets only after staging every verified build."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlencode


ASSETS = (
    "ParaNAM-Trainer-0.8.6-Windows-x64-Setup.exe",
    "ParaNAM-Trainer-0.8.6-Linux-amd64.deb",
    "ParaNAM-Trainer-0.8.6-Linux-x86_64.tar.gz",
    "ParaNAM-Trainer-0.8.6-macOS-arm64.dmg",
    "ParaNAM-Trainer-0.8.6-macOS-x86_64.dmg",
)
BRANCH = "feature/filma2-slimmable-086"
RELEASE_ID = 458530091


def api(endpoint, *options):
    response = subprocess.check_output(["gh", "api", endpoint, *options])
    return json.loads(response) if response else None


def verify(asset, name, digest):
    if (asset["name"], asset["digest"], asset["state"]) != (name, digest, "uploaded"):
        raise RuntimeError(f"GitHub did not verify uploaded asset {name}")


def main(directory):
    repo = os.environ["GH_REPO"]
    sha = os.environ["GITHUB_SHA"]
    token = f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    endpoint = f"repos/{repo}/releases/{RELEASE_ID}"
    asset_endpoint = f"repos/{repo}/releases/assets"
    release = api(endpoint)
    if not release["draft"] or release["name"] != "ParaNAM Trainer 0.8.6":
        raise RuntimeError("The expected draft release is unavailable.")
    if api(f"repos/{repo}/commits/{BRANCH}")["sha"] != sha:
        raise RuntimeError("The build no longer matches the branch head.")
    comparison = api(f"repos/{repo}/compare/{release['target_commitish']}...{sha}")
    if comparison["status"] not in {"ahead", "identical"}:
        raise RuntimeError("The draft target is not an ancestor of this build.")
    current = {asset["name"]: asset["id"] for asset in release["assets"]}
    if any(name not in current for name in ASSETS):
        raise RuntimeError("Expected all five original draft assets before replacing them.")
    digests = {}
    for name in ASSETS:
        with (directory / name).open("rb") as file:
            if not os.fstat(file.fileno()).st_size:
                raise RuntimeError(f"Build produced an empty installer: {name}")
            digests[name] = "sha256:" + hashlib.file_digest(file, "sha256").hexdigest()

    uploaded, backups = {}, {}
    try:
        for name in ASSETS:
            staging = f"pending-{token}-{name}"
            query = urlencode({"name": staging})
            asset = api(
                f"https://uploads.github.com/repos/{repo}/releases/{RELEASE_ID}/assets?{query}",
                "--method", "POST", "--header", "Content-Type: application/octet-stream",
                "--input", str(directory / name),
            )
            uploaded[name] = asset["id"]
            verify(asset, staging, digests[name])
            print(f"Staged {name}", flush=True)
        if api(f"repos/{repo}/commits/{BRANCH}")["sha"] != sha:
            raise RuntimeError("The branch advanced while staging installers.")
        for name in ASSETS:
            old = current[name]
            api(f"{asset_endpoint}/{old}", "--method", "PATCH", "-f",
                f"name=backup-{token}-{name}")
            backups[name] = old
            asset = api(f"{asset_endpoint}/{uploaded[name]}", "--method", "PATCH",
                        "-f", f"name={name}")
            verify(asset, name, digests[name])
        updated = api(endpoint, "--method", "PATCH", "-f", f"target_commitish={sha}")
        if not updated["draft"] or updated["target_commitish"] != sha:
            raise RuntimeError("GitHub did not verify the draft target.")
    except BaseException:
        for identifier in uploaded.values():
            try:
                api(f"{asset_endpoint}/{identifier}", "--method", "DELETE")
            except subprocess.CalledProcessError:
                pass
        for name, identifier in backups.items():
            api(f"{asset_endpoint}/{identifier}", "--method", "PATCH", "-f", f"name={name}")
        raise
    for identifier in backups.values():
        api(f"{asset_endpoint}/{identifier}", "--method", "DELETE")
    print(f"Verified five assets in draft {RELEASE_ID} for {sha}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
