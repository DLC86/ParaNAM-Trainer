"""Regression coverage for the draft installer's source compatibility guard."""
import importlib.util
from pathlib import Path
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "packaging/release_source_guard.py"
SPEC = importlib.util.spec_from_file_location("release_source_guard", SCRIPT)
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


@pytest.mark.parametrize("path", [
    "docs/release-0.9.2.md",
    "docs/source/tutorials/packed-training.rst",
    "docs/screenshots/train.png",
    "docs/source/tutorials/media/gui/gui.png",
])
def test_non_bundled_documentation(path):
    assert guard.non_bundled_documentation(path)


@pytest.mark.parametrize("path", [
    "README.md", "CREDITS.md", "LICENSE", "THIRD_PARTY_NOTICES.md",
    "paranam/README.md", "docs/requirements.txt", "docs/source/conf.py",
    "docs/examples/capture-dataset-v1.json", "packaging/build.py",
    "tests/paranam/test_queue.py", ".github/workflows/release-v092-draft.yml",
])
def test_build_inputs_remain_protected(path):
    assert not guard.non_bundled_documentation(path)


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git("init")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    Path("paranam").mkdir()
    Path("paranam/worker.py").write_text("original")
    Path("docs").mkdir()
    Path("docs/release-0.9.2.md").write_text("original")
    git("add", ".")
    git("commit", "-m", "built source")
    return git("rev-parse", "HEAD")


def commit():
    git("add", "-A")
    git("commit", "-m", "change")
    return git("rev-parse", "HEAD")


def test_exact_and_documentation_only_descendant(repo):
    assert guard.require_compatible_head(repo, repo) == repo
    Path("docs/release-0.9.2.md").write_text("updated")
    head = commit()
    assert guard.require_compatible_head(repo, head) == head
    with pytest.raises(ValueError, match="not a descendant"):
        guard.require_compatible_head(head, repo)


@pytest.mark.parametrize("path", ["README.md", "CREDITS.md", "paranam/worker.py"])
def test_mixed_change_blocks_release(repo, path):
    Path("docs/release-0.9.2.md").write_text("updated")
    Path(path).write_text("changed")
    with pytest.raises(ValueError, match="Installer-affecting"):
        guard.require_compatible_head(repo, commit())


def test_rename_into_docs_cannot_hide_source_change(repo):
    Path("paranam/worker.py").rename("docs/worker.md")
    with pytest.raises(ValueError, match="paranam/worker.py"):
        guard.require_compatible_head(repo, commit())
