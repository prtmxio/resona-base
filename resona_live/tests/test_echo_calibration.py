import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_l2  # noqa: E402

from resona_live.companions import load_audio  # noqa: E402

HOP = 0.025


def make_rec(g=0.3, delay=0.0, noise=0.001, n=240, first_audio=2.0):
    i = np.arange(n)
    env = 0.2 + 0.1 * np.sin(2 * np.pi * i / 17) + 0.05 * np.sin(2 * np.pi * i / 5.3)
    adc = first_audio + i * HOP
    out_t = first_audio + (i + 0.5) * HOP
    x = g * np.interp(adc + HOP / 2 - delay, out_t, env, left=0.0, right=0.0) + noise
    return {"noise_x": np.full(40, noise), "play_x": x, "play_adc": adc, "play_ref": env.copy(),
            "play_speaking": np.ones(n, dtype=bool), "first_audio": first_audio, "out_env": env}


def test_recommend_k_scales_clamps_and_rejects():
    assert run_l2.recommend_k(0.4) == pytest.approx(0.6)
    assert run_l2.recommend_k(1000) == 100.0
    for bad in (0.0, float("nan"), float("inf"), -1.0):
        with pytest.raises(run_l2.CalibrationError):
            run_l2.recommend_k(bad)


def test_analyze_rho_k_and_headroom_math():
    r = run_l2.analyze(make_rec(g=0.3, noise=0.0005), user_rms=0.2)
    assert r["rho_p50"] == pytest.approx(0.3, abs=0.01) and r["rho_p999"] == pytest.approx(0.3, abs=0.01)
    assert r["echo_k"] == pytest.approx(1.5 * r["rho_p999"])
    assert r["headroom_dB"] == pytest.approx(20 * math.log10(0.2 / (r["echo_k"] * r["ref_p50"])))
    assert r["delay_ms"] == pytest.approx(0, abs=10) and r["warnings"][0].startswith("output->mic delay")


def test_delay_estimate_on_a_synthetic_delayed_copy():
    for delay_ms in (30, 60, 80):
        r = run_l2.analyze(make_rec(delay=delay_ms / 1000), user_rms=0.2)
        assert abs(r["delay_ms"] - delay_ms) <= 10 and r["delay_corr"] > 0.9
        assert not r["warnings"]


def test_delay_outside_assumption_and_window_are_flagged():
    assert any("outside the assumed" in w for w in run_l2.analyze(make_rec(delay=0.12), 0.2)["warnings"])
    assert any("ref_window_ms" in w for w in run_l2.analyze(make_rec(delay=0.2), 0.2)["warnings"])


def test_no_leak_is_detected():
    with pytest.raises(run_l2.CalibrationError, match="no leak measured"):
        run_l2.analyze(make_rec(g=0.0, noise=0.002), user_rms=0.2)
    with pytest.raises(run_l2.CalibrationError, match="no leak measured"):
        run_l2.analyze(make_rec(g=0.005, noise=0.002), user_rms=0.2)


def test_too_few_playback_frames():
    rec = make_rec()
    rec["play_speaking"][:] = False
    with pytest.raises(run_l2.CalibrationError, match="playback frames"):
        run_l2.analyze(rec, 0.2)


def test_headroom_messages():
    assert run_l2.headroom_lines(-5.0) == ["barge-in impossible at this volume: lower volume by >= 8 dB or use --half-duplex"]
    assert run_l2.headroom_lines(3.0)[0].startswith("warning: only 3.0 dB")
    assert "should work" in run_l2.headroom_lines(12.0)[0]


BODY = """# my companions
[[companion]]
name = "Jo"  # first
profile = "jo"
language = "en-us"
personality = "kind"
"""


def edit(tmp_path, body, k=1.2345):
    p = tmp_path / "c.toml"
    p.write_text(body)
    return p, run_l2.set_echo_k(p, k)


def test_toml_table_missing_is_appended_and_rest_preserved(tmp_path):
    p, line = edit(tmp_path, BODY)
    assert line == "echo_k = 1.234" or line == "echo_k = 1.235"
    assert p.read_text().startswith(BODY) and p.read_text().endswith("\n[audio]\n" + line + "\n")
    assert load_audio(p).echo_k == pytest.approx(1.2345, abs=0.001)
    assert list(tmp_path.iterdir()) == [p]


def test_toml_key_replaced_keeping_other_keys_and_comments(tmp_path):
    body = "[audio]  # echo\nhalf_duplex = true  # keep\necho_k = 0.5   # old\nsmooth = true\n\n" + BODY
    p, line = edit(tmp_path, body)
    assert p.read_text() == body.replace("echo_k = 0.5   # old", line + "   # old")
    audio = load_audio(p)
    assert audio.half_duplex and audio.smooth


def test_toml_key_inserted_when_table_has_none(tmp_path):
    body = BODY + "\n[audio]\n# tuning\nsmooth = true\n\n[[companion]]\nname = \"Dave\"\nprofile = \"dave\"\nlanguage = \"en-us\"\n"
    p, line = edit(tmp_path, body)
    assert p.read_text() == body.replace("[audio]\n", "[audio]\n" + line + "\n")
    assert load_audio(p).smooth


def test_toml_commented_table_header_is_ignored(tmp_path):
    body = BODY + "# [audio]\n# echo_k = 9\n"
    p, line = edit(tmp_path, body)
    assert p.read_text().startswith(body) and "# echo_k = 9" in p.read_text() and load_audio(p).echo_k is not None


@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf")])
def test_toml_write_rejects_zero_and_nan(tmp_path, bad):
    p = tmp_path / "c.toml"
    p.write_text(BODY)
    with pytest.raises(run_l2.CalibrationError):
        run_l2.set_echo_k(p, bad)
    assert p.read_text() == BODY


def args_for(tmp_path, write=False):
    return SimpleNamespace(fake=True, write=write, reply=None, companions=tmp_path / "c.toml", out=tmp_path / "o.json")


def test_fake_run_end_to_end_writes_json_and_toml(tmp_path):
    (tmp_path / "c.toml").write_text(BODY)
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_l2.py"), "--calibrate-echo", "--fake", "--write",
         "--companions", str(tmp_path / "c.toml"), "--out", str(tmp_path / "o.json")],
        capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert load_audio(tmp_path / "c.toml").echo_k > 0 and "Jo" in (tmp_path / "c.toml").read_text()
    data = json.loads((tmp_path / "o.json").read_text())
    assert data["fake"] and data["written"] and data["echo_k"] > 0 and data["headroom_dB"] > 6
    assert "pritam" not in json.dumps(data).lower() and "Jo" not in json.dumps(data)


def test_write_requires_calibrate_echo():
    proc = subprocess.run([sys.executable, str(SCRIPTS / "run_l2.py"), "--fake", "--trials", "1", "--write"],
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 2 and "--write needs --calibrate-echo" in proc.stderr


def test_negative_headroom_exits_nonzero_but_still_reports(tmp_path, monkeypatch, capsys):
    (tmp_path / "c.toml").write_text(BODY)
    rec = make_rec(g=1.0, noise=0.0005)
    monkeypatch.setattr(run_l2, "record_fake", lambda reply: rec)
    with pytest.raises(SystemExit) as e:
        run_l2.calibrate_echo(args_for(tmp_path, write=True))
    assert e.value.code == 1
    assert "barge-in impossible at this volume" in capsys.readouterr().out
    data = json.loads((tmp_path / "o.json").read_text())
    assert data["headroom_dB"] < 0 and not data["written"] and (tmp_path / "c.toml").read_text() == BODY


def test_no_leak_writes_nothing(tmp_path, monkeypatch):
    (tmp_path / "c.toml").write_text(BODY)
    monkeypatch.setattr(run_l2, "record_fake", lambda reply: make_rec(g=0.0, noise=0.002))
    with pytest.raises(SystemExit, match="no leak measured"):
        run_l2.calibrate_echo(args_for(tmp_path, write=True))
    assert (tmp_path / "c.toml").read_text() == BODY and not (tmp_path / "o.json").exists()
