from types import SimpleNamespace
import pytest
from nam.capture import mono_audio as mono


@pytest.mark.parametrize("platform,host,blocks", [
    ("darwin", "Core Audio", True), ("win32", "ASIO", False),
    ("win32", "Windows WASAPI", True), ("win32", "Windows WDM-KS", False),
    ("linux", "ALSA", False),
    ("linux", "PulseAudio", True), ("linux", "JACK Audio Connection Kit", False),
])
def test_mono_policy(monkeypatch, platform, host, blocks):
    monkeypatch.setattr(mono.sys, "platform", platform)
    monkeypatch.setattr(mono, "mono_enabled", lambda: True)
    assert bool(mono.mono_message(host, blocking_only=True)) is blocks
    assert mono.mono_message(host)


def test_unknown_does_not_block(monkeypatch):
    monkeypatch.setattr(mono.sys, "platform", "darwin")
    monkeypatch.setattr(mono, "mono_enabled", lambda: None)
    mono.MonoGuard("Core Audio").require()


def test_guard_latches_mono_after_it_is_disabled(monkeypatch):
    monkeypatch.setattr(mono.sys, "platform", "darwin")
    values = iter([False, True, False])
    monkeypatch.setattr(mono, "mono_enabled", lambda: next(values))
    guard = mono.MonoGuard("Core Audio")
    guard.require()
    assert guard.check(force=True)
    with pytest.raises(ValueError, match="mono audio"):
        guard.require()


def test_mac_property_query(monkeypatch):
    def get(obj, address, qualifier_size, qualifier, size, value):
        assert obj == 1
        assert address._obj.selector == int.from_bytes(b"stmo", "big")
        assert address._obj.scope == int.from_bytes(b"glob", "big")
        value._obj.value = 1
        return 0
    monkeypatch.setattr(mono, "_coreaudio_getter", lambda: get)
    assert mono._mac_mono() is True


@pytest.mark.parametrize("stdout,rc,expected", [("true\n", 0, True), ("false", 0, False),
                                                ("null", 0, None), ("true", 1, None)])
def test_linux_query(monkeypatch, stdout, rc, expected):
    def run(args, **kwargs):
        assert args == ["pactl", "send-message", "/core", "pipewire-pulse:force-mono-output"]
        return SimpleNamespace(stdout=stdout, returncode=rc)
    monkeypatch.setattr(mono.subprocess, "run", run)
    assert mono._linux_mono() is expected


@pytest.mark.parametrize("value,kind,expected", [(1, 4, True), (0, 4, False), (2, 4, None), (1, 1, None)])
def test_windows_registry_read_only(monkeypatch, value, kind, expected):
    class Key:
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            pass

    def open_key(root, path):
        assert root == "HKCU"
        assert path == r"Software\Microsoft\Multimedia\Audio"
        return Key()

    def query(key, name):
        assert name == "AccessibilityMonoMixState"
        return value, kind

    monkeypatch.setitem(mono.sys.modules, "winreg", SimpleNamespace(
        HKEY_CURRENT_USER="HKCU", REG_DWORD=4, OpenKey=open_key, QueryValueEx=query,
    ))
    assert mono._windows_mono() is expected
