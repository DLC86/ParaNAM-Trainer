"""Replace only the two Linux assets of published ParaNAM 0.9.2.

Stage and verify both packages before renaming either existing asset.
Keep the original asset IDs until both replacements are verified. No tag,
release notes, target commitish, or non-Linux asset is modified.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import quote

REPO = os.environ["GH_REPO"]
RELEASE = f"repos/{REPO}/releases/468235169"
ASSETS = f"repos/{REPO}/releases/assets"
NAMES = ("ParaNAM-Trainer-0.9.2-Linux-amd64.deb",
         "ParaNAM-Trainer-0.9.2-Linux-x86_64.tar.gz")
TAG_SHA = "fdbf3c3d2184d0fd84bbd7076d876bb73dce7e3e"
SUFFIX = f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"


def api(endpoint, *args):
    out = subprocess.check_output(["gh", "api", endpoint, *args], text=True)
    return json.loads(out) if out.strip() else None


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def guard():
    require(os.environ["GITHUB_REF"] == "refs/heads/main", "Not main")
    require(subprocess.check_output(["git", "rev-parse", "v0.9.2"], text=True).strip()
            == TAG_SHA, "Original tag changed")
    require(api(f"repos/{REPO}/git/ref/heads/main")["object"]["sha"]
            == os.environ["GITHUB_SHA"], "Main changed during build")


def assets(release):
    return {a["name"]: a for a in release["assets"]}


def unchanged_metadata(release, before):
    return all(release.get(k) == before.get(k) for k in
               ("id", "tag_name", "name", "target_commitish", "draft", "body", "prerelease"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def rename(asset_id, name):
    api(f"{ASSETS}/{asset_id}", "--method", "PATCH", "-f", f"name={name}")


def delete(asset_id):
    api(f"{ASSETS}/{asset_id}", "--method", "DELETE")


def main():
    guard()
    before = api(RELEASE)
    original = assets(before)
    require(before["id"] == 468235169 and before["tag_name"] == "v0.9.2"
            and not before["draft"] and not before.get("immutable")
            and before["name"] == "ParaNAM Trainer 0.9.2", "Unexpected release")
    require(len(original) == 5 and set(NAMES) <= original.keys()
            and set(original) - set(NAMES) == {
                "ParaNAM-Trainer-0.9.2-Windows-x64-Setup.exe",
                "ParaNAM-Trainer-0.9.2-macOS-arm64.dmg",
                "ParaNAM-Trainer-0.9.2-macOS-x86_64.dmg"},
            "Unexpected asset set; inspect before replacing")
    other = {name: (a["id"], a["digest"]) for name, a in original.items()
             if name not in NAMES}
    packages = {name: Path("installers") / name for name in NAMES}
    expected = {}
    staged = {}
    stage_names = {name: f"{name}.staged-{SUFFIX}" for name in NAMES}
    backup_names = {name: f"{name}.previous-{SUFFIX}" for name in NAMES}
    for name, path in packages.items():
        require(path.is_file() and path.stat().st_size > 0, f"Missing {path}")
        expected[name] = digest(path)

    def verify_others(release):
        current = assets(release)
        require(unchanged_metadata(release, before), "Release metadata changed")
        require(all(name in current and
                    (current[name]["id"], current[name]["digest"]) == value
                    for name, value in other.items()), "Non-Linux asset changed")

    def verify_new(release):
        verify_others(release)
        current = assets(release)
        for name in NAMES:
            new = current.get(name, {})
            require(new.get("id") == staged[name]
                    and new.get("digest") == expected[name]
                    and new.get("state") == "uploaded", f"Replacement verification failed: {name}")

    try:
        # Upload both first. A failed transfer leaves the published names intact.
        for name, path in packages.items():
            url = f"https://uploads.github.com/{RELEASE}/assets?name={quote(stage_names[name])}"
            response = subprocess.check_output([
                "curl", "--fail-with-body", "--silent", "--show-error", "--retry", "3",
                "-H", f"Authorization: Bearer {os.environ['GH_TOKEN']}",
                "-H", "Content-Type: application/octet-stream",
                "--data-binary", "@" + str(path), url], text=True)
            data = json.loads(response)
            staged[name] = data["id"]
            require(data["name"] == stage_names[name] and data["digest"] == expected[name]
                    and data["state"] == "uploaded", f"Invalid staged asset: {name}")
        guard()
        current = api(RELEASE)
        verify_others(current)
        require(all(assets(current).get(name, {}).get("id") == original[name]["id"]
                    for name in NAMES), "Original Linux assets changed")
        for name in NAMES:
            rename(original[name]["id"], backup_names[name])
        for name in NAMES:
            rename(staged[name], name)
        verify_new(api(RELEASE))
    except Exception:
        # Query actual names by ID even if a response was lost. Restore originals
        # before deleting the newly uploaded files. Never delete an original
        # in this rollback path.
        current = {a["id"]: a for a in api(RELEASE)["assets"]}
        for name in NAMES:
            new_id = staged.get(name)
            if new_id in current and current[new_id]["name"] == name:
                rename(new_id, stage_names[name])
        current = {a["id"]: a for a in api(RELEASE)["assets"]}
        for name in NAMES:
            old_id = original[name]["id"]
            if current.get(old_id, {}).get("name") == backup_names[name]:
                rename(old_id, name)
        restored = assets(api(RELEASE))
        require(all(restored.get(name, {}).get("id") == original[name]["id"]
                    for name in NAMES), "Rollback incomplete; original assets retained")
        for name in NAMES:
            item = restored.get(stage_names[name])
            if item and (name not in staged or item["id"] == staged[name]):
                delete(item["id"])
        raise

    # Both canonical names now refer to verified packages. Only now delete
    # the old backups. If deletion fails, the new verified downloads remain.
    for name in NAMES:
        delete(original[name]["id"])
    after = api(RELEASE)
    verify_new(after)
    require(set(assets(after)) == set(original), "Unexpected final asset names")
    print("Both Linux packages replaced; all other release assets and metadata unchanged.")


if __name__ == "__main__":
    main()
