import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_l3  # noqa: E402


def test_run_l3_fake_end_to_end(tmp_path):
    out = tmp_path / "out.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_l3.py"), "--fake", "--auto", "--deny-network", "--out", str(out)],
        capture_output=True, text=True, timeout=90,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(out.read_text())
    assert data["ok"] and all(data["checks"].values()) and data["socket_attempts"] == 0
    assert [r["step"] for r in data["rows"]] == ["reply", "switch_mid_reply", "reply", "barge_in", "switch_at_idle", "reply"]
    assert data["latency_ms"]["reply"]["n"] == 3 and data["latency_ms"]["first_after_switch"]["n"] == 2
    assert data["turns_ended_by"]["smart_turn"] == 6 and data["turns_ended_by"]["cap"] == 0
    assert data["quit_s"] < 3
    text = out.read_text()
    assert "Jo" not in text and "Dave" not in text


def test_real_mode_requires_auto():
    proc = subprocess.run([sys.executable, str(SCRIPTS / "run_l3.py")], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 2 and "--auto" in proc.stderr


def companions():
    return [SimpleNamespace(name="Ann", personality="Be kind."), SimpleNamespace(name="Bob", personality="Be terse.")]


def call(companion, name, history, sentences=("S1.", "S2.")):
    pair = [run_l3.user(f"In this conversation you are {name}. {'Be kind.' if companion == 0 else 'Be terse.'}"), run_l3.assistant("Okay.")]
    return {"companion": companion, "messages": [*pair, *history], "sentences": list(sentences)}


def test_check_messages_accepts_good_and_flags_bad():
    u, a = run_l3.user, run_l3.assistant
    good = [call(0, "Ann", [u("x")]), call(1, "Bob", [u("y")]), call(0, "Ann", [u("x"), a("S1. S2."), u("z")]),
            call(0, "Ann", [u("x"), a("S1."), u("z"), a("S1. S2."), u("w")])]
    assert run_l3.check_messages(good[:3], companions(), ["x", "y", "z"]) == []
    interrupted = [call(0, "Ann", [u("x")]), call(0, "Ann", [u("x z")])]
    assert run_l3.check_messages(interrupted, companions(), ["x", "z"]) == []
    leaked = [call(0, "Ann", [u("x")]), call(1, "Bob", [u("x"), a("S1. S2."), u("y")])]
    errs = run_l3.check_messages(leaked, companions(), ["x", "y"])
    assert errs and "call 1" in errs[0]
    wrong_persona = call(1, "Ann", [u("y")])
    assert any("persona" in e for e in run_l3.check_messages([wrong_persona], companions(), ["y"]))


def test_deny_network_counts_inet_only(monkeypatch):
    import socket

    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)
    monkeypatch.setattr(socket.socket, "connect_ex", socket.socket.connect_ex)
    attempts = run_l3.deny_network()
    with socket.socket(socket.AF_INET) as s:
        with pytest.raises(ConnectionRefusedError):
            s.connect(("203.0.113.1", 9))
        assert s.connect_ex(("203.0.113.1", 9)) != 0
    with socket.socket(socket.AF_UNIX) as s, pytest.raises(OSError):
        s.connect("/nonexistent/sock")
    assert len(attempts) == 2


def test_app_sigint_exits_130_within_3s():
    code = (
        "import asyncio, os, sys\n"
        "import numpy as np\n"
        "import resona_live.app as m\n"
        "from types import SimpleNamespace\n"
        "from resona_live.companions import Companion\n"
        "from resona_live.processors.speaker import SimSpeaker\n"
        "def f(*a):\n"
        "    return\n"
        "    yield\n"
        "def run(args):\n"
        "    cs = [Companion('A', SimpleNamespace(), 'en-us', '')]\n"
        "    app = m.App(cs, fns={'turn': f, 'asr': lambda *a: '', 'llm': f, 'tts': f}, speaker=SimSpeaker, live_mic=False)\n"
        "    asyncio.run(m._session(app, open(os.devnull), False))\n"
        "m._run = run\n"
        "m.main([])\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    watchdog = threading.Timer(30, proc.kill)
    watchdog.start()
    try:
        while "ready:" not in proc.stdout.readline():
            assert proc.poll() is None, proc.stderr.read()
        t0 = time.perf_counter()
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=3)
        assert proc.returncode == 130 and time.perf_counter() - t0 < 3
    finally:
        watchdog.cancel()
        proc.kill()
