"""Allow release publication after non-bundled documentation-only changes.

The original build and its tests must still pass for the exact built commit.
Only a descendant with an equivalent installer source tree may be published.
"""
import argparse
from pathlib import PurePosixPath
import subprocess
import sys


def non_bundled_documentation(path):
    # README.md is used in pyproject.toml and bundled in the cloud source ZIP.
    # CREDITS.md, LICENSE and THIRD_PARTY_NOTICES.md ship inside the installer.
    # Do not exempt them, code, tests, workflows, documentation build scripts,
    # examples/configuration or any unknown file type.
    p = PurePosixPath(path)
    return (
        len(p.parts) >= 2
        and p.parts[0] == "docs"
        and p.suffix in (".md", ".rst")
    ) or (
        len(p.parts) >= 3
        and p.parts[:2] == ("docs", "screenshots")
        and p.suffix in (".png", ".jpg", ".jpeg")
    ) or (
        len(p.parts) >= 5
        and p.parts[:4] == ("docs", "source", "tutorials", "media")
        and p.suffix in (".png", ".jpg", ".jpeg")
    )


def git(*args):
    return subprocess.check_output(["git", *args])


def require_compatible_head(built, head):
    built = git("rev-parse", "--verify", built + "^{commit}").decode().strip()
    head = git("rev-parse", "--verify", head + "^{commit}").decode().strip()
    if built == head:
        return head
    if subprocess.run(["git", "merge-base", "--is-ancestor", built, head]).returncode != 0:
        raise ValueError(f"Ref {head} is not a descendant of built commit {built}")
    # Disabling rename detection ensures both the old and new paths are
    # examined (e.g. moving a Python file into docs cannot bypass the check).
    paths = git("diff", "--name-only", "--no-renames", "-z", built, head, "--")
    changed = [p.decode("utf-8", errors="surrogateescape") for p in paths.split(b"\0") if p]
    blocked = [p for p in changed if not non_bundled_documentation(p)]
    if blocked:
        raise ValueError("Installer-affecting changes since build: " + ", ".join(repr(p) for p in blocked))
    print(f"Allowing documentation-only advance {built} -> {head}: {changed!r}", file=sys.stderr)
    return head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("built")
    parser.add_argument("head")
    args = parser.parse_args()
    try:
        print(require_compatible_head(args.built, args.head))
    except (ValueError, subprocess.CalledProcessError) as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
