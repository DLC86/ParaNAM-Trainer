"""Toolchain selection for the Fast CPU native build (no compilation)."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "packaging" / "build_fast_cpu.py"


@pytest.fixture
def script(monkeypatch):
    spec = importlib.util.spec_from_file_location("build_fast_cpu", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "msvc_environment", lambda: {"PATH": "vs"})
    monkeypatch.delenv(module.CLANG_CL_ENV, raising=False)
    return module


def test_reads_clang_cl_major_version(script):
    assert script.clang_cl_version("clang version 23.1.7 (https://github.com/llvm/llvm-project)\n") == 23
    assert script.clang_cl_version("Microsoft (R) C/C++ Optimizing Compiler") is None


def test_recent_clang_cl_builds_with_ninja(script, monkeypatch):
    monkeypatch.setattr(script, "find_clang_cl", lambda: (r"C:\LLVM\bin\clang-cl.exe", script.MIN_CLANG_CL))
    options, env, folder = script.windows_toolchain()
    assert options[:2] == ["-G", "Ninja"]
    assert "-DCMAKE_CXX_COMPILER=C:/LLVM/bin/clang-cl.exe" in options
    assert env == {"PATH": "vs"} and folder == "fast-cpu-clang"


@pytest.mark.parametrize("found", [None, (r"C:\old\clang-cl.exe", 17)])
def test_missing_or_old_clang_cl_falls_back_to_msvc(script, monkeypatch, capsys, found):
    monkeypatch.setattr(script, "find_clang_cl", lambda: found)
    options, _, folder = script.windows_toolchain()
    assert "Ninja" not in options and folder == "fast-cpu"
    assert "WARNING" in capsys.readouterr().out


def test_explicit_choices(script, monkeypatch):
    monkeypatch.setattr(script, "find_clang_cl", lambda: (r"C:\old\clang-cl.exe", 17))
    monkeypatch.setenv(script.CLANG_CL_ENV, "clang-cl")
    with pytest.raises(RuntimeError, match="found 17"):
        script.windows_toolchain()
    monkeypatch.setattr(script, "find_clang_cl", lambda: pytest.fail("msvc must not probe clang-cl"))
    monkeypatch.setenv(script.CLANG_CL_ENV, "msvc")
    assert script.windows_toolchain()[2] == "fast-cpu"
    monkeypatch.setenv(script.CLANG_CL_ENV, "gcc")
    with pytest.raises(ValueError):
        script.windows_toolchain()


@pytest.mark.parametrize("failures", [1, 2, 3])
def test_dependency_fetch_retry(script, monkeypatch, tmp_path, failures):
    import subprocess
    calls, delays = [], []

    def run(*cmd):
        calls.append(cmd)
        if len(calls) <= failures:
            raise subprocess.CalledProcessError(128, cmd)

    monkeypatch.setattr(script.time, "sleep", delays.append)
    def fetch():
        script.fetch_with_retry(run, tmp_path, "submodule", "update", "--init",
                                "--recursive", "--depth", "1", "--jobs", "2",
                                shallow_fallback=True)
    if failures == 3:
        with pytest.raises(subprocess.CalledProcessError):
            fetch()
    else:
        fetch()
    assert len(calls) == min(failures + 1, 3)
    assert delays == ([5] if failures == 1 else [5, 10])
    assert calls[0] == calls[1]
    assert "http.lowSpeedTime=60" in calls[0]
    assert "--depth" in calls[0]
    if len(calls) == 3:
        assert calls[2][-6:] == ("submodule", "update", "--init", "--recursive", "--jobs", "2")
