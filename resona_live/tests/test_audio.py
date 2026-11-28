import pytest

from resona_live.audio import select_audio_device


def fake(ok):
    calls = []

    def probe(device, kind, rate):
        calls.append((device, kind, rate))
        return (device, kind) in ok

    return probe, calls


def test_forced_name(monkeypatch):
    monkeypatch.setenv("RESONA_AUDIO_DEVICE", "pulse")
    probe, calls = fake(set())
    assert select_audio_device(probe) == "pulse"
    assert calls == []


def test_forced_index(monkeypatch):
    monkeypatch.setenv("RESONA_AUDIO_DEVICE", "3")
    assert select_audio_device(fake(set())[0]) == 3


def test_default_first(monkeypatch):
    monkeypatch.delenv("RESONA_AUDIO_DEVICE", raising=False)
    probe, _ = fake({(None, "input"), (None, "output"), ("pulse", "input"), ("pulse", "output")})
    assert select_audio_device(probe) is None


def test_fallback_order_and_rates(monkeypatch):
    monkeypatch.delenv("RESONA_AUDIO_DEVICE", raising=False)
    probe, calls = fake({("pipewire", "input"), ("pipewire", "output"), ("pulse", "input")})
    assert select_audio_device(probe) == "pipewire"
    assert [c[0] for c in calls if c[1] == "input"] == [None, "pulse", "pipewire"]
    assert (None, "input", 16_000) in calls
    assert ("pipewire", "output", 24_000) in calls


def test_all_fail(monkeypatch):
    monkeypatch.delenv("RESONA_AUDIO_DEVICE", raising=False)
    with pytest.raises(RuntimeError):
        select_audio_device(fake(set())[0])
