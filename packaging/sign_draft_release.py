"""Verify, sign locally, and upload only the manifest of a ParaNAM draft.

Run from a trusted, clean local checkout of the exact source commit to release.
No private key or passphrase is sent to GitHub, and this tool never publishes
the draft or replaces installer assets.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
REPO = "DLC86/ParaNAM-Trainer"
MANIFEST = "release-manifest.json"
TAG_PATTERN = re.compile(r"v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")
INSTALLER_SUFFIXES = (
    "Windows-x64-Setup.exe",
    "Linux-amd64.deb",
    "Linux-x86_64.tar.gz",
    "macOS-arm64.dmg",
    "macOS-x86_64.dmg",
)


def gh(*args, **kwargs):
    env = dict(os.environ, GH_HOST="github.com", GH_PROMPT_DISABLED="1")
    return subprocess.run(["gh", *args], env=env, check=True, **kwargs)


def api(endpoint, *args):
    return json.loads(gh("api", "--hostname", "github.com", endpoint, *args,
                         stdout=subprocess.PIPE).stdout)


def select_draft(releases, tag=None):
    if tag is not None and not TAG_PATTERN.fullmatch(tag):
        raise ValueError("Use a version tag such as v0.9.7")
    candidates = [
        r for r in releases if r.get("draft") is True
        and not r.get("prerelease")
        and TAG_PATTERN.fullmatch(r.get("tag_name", ""))
        and (tag is None or r["tag_name"] == tag)
    ]
    if not candidates:
        raise ValueError("No matching stable-version draft release was found")
    candidates.sort(key=lambda r: tuple(map(int, TAG_PATTERN.fullmatch(
        r["tag_name"]).groups())), reverse=True)
    if sum(r["tag_name"] == candidates[0]["tag_name"] for r in candidates) != 1:
        raise ValueError("Multiple draft releases have the selected version")
    return candidates[0]


def asset_record(asset):
    if (asset.get("state") != "uploaded"
            or type(asset.get("id")) is not int
            or type(asset.get("size")) is not int or asset["size"] <= 0
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", asset.get("digest") or "")):
        raise ValueError(f"Incomplete or unverified asset: {asset.get('name')}")
    return {k: asset[k] for k in ("id", "name", "size", "digest", "state")}


def installer_records(release, assets, expected_commit):
    if release.get("draft") is not True:
        raise ValueError("The release is no longer a draft")
    tag = release.get("tag_name", "")
    if not TAG_PATTERN.fullmatch(tag) or release.get("prerelease"):
        raise ValueError("Only stable-version draft releases are supported")
    if (not re.fullmatch(r"[0-9a-f]{40}", expected_commit)
            or release.get("target_commitish") != expected_commit):
        raise ValueError("Draft source differs from the trusted local commit; "
                         "update your checkout or wait for the exact-source build")
    names = [a.get("name", "") for a in assets]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate asset names in draft")
    if any(".staged-" in n or ".previous-" in n for n in names):
        raise ValueError("An installer replacement appears to be incomplete")
    expected = {f"ParaNAM-Trainer-{tag[1:]}-{suffix}"
                for suffix in INSTALLER_SUFFIXES}
    actual = {n for n in names if n.lower().endswith((".exe", ".dmg", ".deb", ".tar.gz"))}
    if expected != actual:
        raise ValueError(f"Unexpected installer set. Missing: {sorted(expected - actual)}; "
                         f"extra: {sorted(actual - expected)}")
    records = {a["name"]: asset_record(a) for a in assets if a["name"] in expected}
    manifest = next((asset_record(a) for a in assets if a["name"] == MANIFEST), None)
    return records, manifest


def snapshot(release_id, commit, tag):
    release = api(f"repos/{REPO}/releases/{release_id}")
    pages = api(f"repos/{REPO}/releases/{release_id}/assets?per_page=100",
                "--paginate", "--slurp")
    if release.get("id") != release_id or release.get("tag_name") != tag:
        raise ValueError("Draft identity changed")
    return installer_records(release, [a for page in pages for a in page], commit)


def check_build(commit, workflow):
    """Check exact-source CI and the current source branch before signing."""
    runs = api(f"repos/{REPO}/actions/runs?head_sha={commit}&per_page=100")["workflow_runs"]
    def successful(path):
        matching = [r for r in runs if r.get("path", "").split("@", 1)[0] == path
                    and r.get("head_sha") == commit]
        if not matching:
            raise ValueError(f"No workflow run found for {path} at {commit}")
        latest = max(matching, key=lambda r: (r["run_number"], r.get("run_attempt", 1)))
        if latest.get("status") != "completed" or latest.get("conclusion") != "success":
            raise ValueError(f"Latest exact-source run of {path} is not successful")
        return latest
    build = successful(workflow)
    tests = successful(".github/workflows/paranam-tests.yml")
    branch = build.get("head_branch")
    if not branch or tests.get("head_branch") != branch:
        raise ValueError("Build and tests must originate from the same source branch")
    live = api(f"repos/{REPO}/git/ref/heads/{quote(branch, safe='/')}")
    if live.get("object", {}).get("sha") != commit:
        raise ValueError("The build branch has advanced; update your trusted checkout")
    return branch, build["id"]


def local_digest(path):
    with path.open("rb") as source:
        return "sha256:" + hashlib.file_digest(source, "sha256").hexdigest()


def download_asset(asset, path):
    with path.open("xb") as target:
        gh("api", "--hostname", "github.com",
           f"repos/{REPO}/releases/assets/{asset['id']}",
           "-H", "Accept: application/octet-stream", stdout=target)
    if path.stat().st_size != asset["size"] or local_digest(path) != asset["digest"]:
        raise ValueError(f"Downloaded size/hash differs from GitHub: {asset['name']}")


def verify_manifest(path, version, records, auth):
    if path.stat().st_size > 65536:
        raise ValueError("Manifest is too large")
    envelope = path.read_text(encoding="utf-8")
    outer = json.loads(envelope)
    payload = json.loads(base64.b64decode(outer["payload"], validate=True))
    expected = {name: {"size": a["size"], "digest": a["digest"]}
                for name, a in records.items()}
    if payload != {"schema": 1, "repository": REPO, "version": version, "assets": expected}:
        raise ValueError("Manifest does not describe exactly the verified installers")
    for name, entry in expected.items():
        auth["verify_asset"](envelope, version, name, entry["size"], entry["digest"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="Explicit draft version; default: highest stable draft")
    parser.add_argument("--key", type=Path,
                        default=Path.home() / ".paranam-signing" / "private_key.pem")
    parser.add_argument("--workflow", help="Override the expected release workflow filename/path")
    parser.add_argument("--verify-only", action="store_true",
                        help="Download and verify provenance without signing or uploading")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        raise ValueError("Python 3.11 or later is required")
    # Never fetch or execute signing code from the release being signed.
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                     text=True).strip()
    if subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain",
                                "--untracked-files=no"], text=True).strip():
        raise ValueError("Tracked local files have changes; use a clean, trusted checkout")
    auth = runpy.run_path(str(ROOT / "paranam" / "release_auth.py"))
    public_key = auth.get("PUBLIC_KEY", "")
    if auth.get("REPOSITORY") != REPO or len(base64.b64decode(public_key, validate=True)) != 32:
        raise ValueError("No valid pinned publisher key in this checkout")
    key_path = args.key.expanduser().resolve()
    if not args.verify_only and (not key_path.is_file() or ROOT in key_path.parents):
        raise ValueError("The encrypted private key must exist outside the repository")
    gh("auth", "status", "--hostname", "github.com")
    pages = api(f"repos/{REPO}/releases?per_page=100", "--paginate", "--slurp")
    draft = select_draft([r for page in pages for r in page], args.tag)
    tag = draft["tag_name"]
    release_id = draft["id"]
    workflow = args.workflow or f"release-v{tag[1:].replace('.', '')}-draft.yml"
    if not workflow.startswith(".github/workflows/"):
        workflow = ".github/workflows/" + workflow
    if not re.fullmatch(r"\.github/workflows/[A-Za-z0-9_.-]+\.ya?ml", workflow):
        raise ValueError("Invalid expected workflow path")
    records, old_manifest = snapshot(release_id, commit, tag)
    build_identity = check_build(commit, workflow)
    branch, run_id = build_identity
    print(f"Draft {tag}, release {release_id}, source {commit}, build run {run_id}", flush=True)
    with tempfile.TemporaryDirectory(prefix="paranam-release-sign-") as directory:
        folder = Path(directory)
        installers = []
        for name, asset in sorted(records.items()):
            path = folder / name
            print(f"Downloading and verifying {name}", flush=True)
            download_asset(asset, path)
            gh("attestation", "verify", str(path), "--repo", REPO,
               "--signer-workflow", f"{REPO}/{workflow}",
               "--source-digest", commit, "--source-ref", f"refs/heads/{branch}",
               "--deny-self-hosted-runners")
            installers.append(path)
        if snapshot(release_id, commit, tag) != (records, old_manifest):
            raise ValueError("Draft assets changed during verification; retry")
        if check_build(commit, workflow) != build_identity:
            raise ValueError("Build changed during verification; retry")
        if args.verify_only:
            print("All five installers verified. No signing or upload performed.")
            return
        if old_manifest and old_manifest["size"] <= 65536:
            previous = folder / "existing-manifest.json"
            download_asset(old_manifest, previous)
            try:
                verify_manifest(previous, tag[1:], records, auth)
            except (ValueError, KeyError, TypeError):
                print("Existing manifest is not valid for these installers; replacing it.")
            else:
                print("Existing manifest is already valid. Nothing to upload.")
                return
        output = folder / MANIFEST
        # The local signer prompts via getpass; no password is passed on the
        # command line or stored. The signer does not need any GitHub token.
        env = os.environ.copy()
        for name in ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"):
            env.pop(name, None)
        subprocess.run([sys.executable, str(ROOT / "packaging" / "sign_release_manifest.py"),
                        "--key", str(key_path), "--version", tag[1:],
                        "--expected-public-key", public_key, "--output", str(output),
                        *map(str, installers)], env=env, check=True)
        verify_manifest(output, tag[1:], records, auth)
        if check_build(commit, workflow) != build_identity:
            raise ValueError("Build changed while signing; retry")
        if snapshot(release_id, commit, tag) != (records, old_manifest):
            raise ValueError("Draft changed while signing; retry")
        command = ["release", "upload", tag, str(output), "--repo", f"github.com/{REPO}"]
        if old_manifest:
            command.append("--clobber")  # only this manifest; never installer assets
        gh(*command)
        after, uploaded = snapshot(release_id, commit, tag)
        if (after != records or not uploaded or uploaded["size"] != output.stat().st_size
                or uploaded["digest"] != local_digest(output)):
            raise ValueError("Draft changed or uploaded manifest differs; do not publish; retry")
        received = folder / "uploaded-manifest.json"
        download_asset(uploaded, received)
        verify_manifest(received, tag[1:], records, auth)
        if (check_build(commit, workflow) != build_identity
                or snapshot(release_id, commit, tag) != (records, uploaded)):
            raise ValueError("Draft changed after upload; do not publish; retry")
        print(f"Signed manifest uploaded and verified: {tag}. Draft NOT published.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as error:
        print(f"Signing aborted: {error}", file=sys.stderr)
        sys.exit(1)
