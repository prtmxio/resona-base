import asyncio
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_processors import wait_for

import resona_live.app as appmod
from resona_live.app import App, noise_check, refuse_if_busy, warmup
from resona_live.aec import AecError
from resona_live.companions import HINGLISH_RULES, RULES, AudioConfig, Companion
from resona_live.frames import TTS_SR, Control, Interrupt, TurnEnd
from resona_live.processors.mic import FRAME
from resona_live.processors.speaker import SimSpeaker

LOUD = 0.3 * np.ones(FRAME, dtype=np.float32)
QUIET = np.zeros(FRAME, dtype=np.float32)
REPLY = [f"Sentence {i} here, then {i} more, and {i} end." for i in range(1, 5)]
ONE = ["Okay then, that is the answer."]


def companions():
    return [
        Companion("Ann", SimpleNamespace(id="A"), "en-us", "Be kind."),
        Companion("Bob", SimpleNamespace(id="B"), "hi-romanized", "Be terse."),
    ]


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


def persona(c):
    rules = f"{RULES} {HINGLISH_RULES}" if c.language == "hi-romanized" else RULES
    return [user(f"In this conversation you are {c.name}. {c.personality} {rules}"), assistant("Okay.")]


class Rig:
    def __init__(self, replies, piece_s=0.04, think_s=0.0, cs=None):
        self.cs = cs or companions()
        self.replies, self.piece_s, self.think_s = replies, piece_s, think_s
        self.calls, self.synth, self.asr_n, self.llm_started = [], [], 0, 0
        self.app = App(
            self.cs,
            fns={"turn": lambda a, sr: True, "asr": self.asr, "llm": self.llm, "tts": self.tts},
            speaker=SimSpeaker,
            live_mic=False,
        )

    def asr(self, samples, sr, language):
        k, self.asr_n = self.asr_n, self.asr_n + 1
        return f"u{k}"

    def llm(self, messages):
        self.llm_started += 1
        self.calls.append([dict(m) for m in messages])
        time.sleep(self.think_s)
        yield from self.replies[min(len(self.calls), len(self.replies)) - 1]

    def tts(self, text, profile, language):
        self.synth.append((profile, language))
        yield np.zeros(int(TTS_SR * self.piece_s), dtype=np.float32)

    async def feed(self, blocks):
        for b in blocks:
            self.app.mic.frames.put_nowait((b, 0.0))
        while not self.app.mic.frames.empty():
            await asyncio.sleep(0)
        await asyncio.sleep(0.002)

    async def speak(self):
        await self.feed([QUIET] * 10 + [LOUD] * 34)
        await asyncio.wait_for(wait_for(lambda: not self.app.gate.is_set()), 5)
        await self.feed([QUIET] * 4)

    async def idle(self):
        await asyncio.wait_for(wait_for(lambda: self.app._idle()), 5)

    def go(self, scenario):
        async def main():
            task = asyncio.create_task(self.app.run())
            try:
                await asyncio.wait_for(scenario(), 10)
            finally:
                self.app.stop.set()
                await asyncio.wait_for(task, 5)

        asyncio.run(main())


def test_switch_while_idle_applies_immediately(capsys):
    a, b = companions()
    app = App([a, b], fns={"turn": None, "asr": lambda *x: "", "llm": lambda m: iter(()), "tts": lambda *x: iter(())})
    app.llm.reply_turn, app.llm.reply, app.llm.unheard = 5, ["x"], True
    app.asr.carry = "stale"
    app.command("2")
    assert app.pending is b and capsys.readouterr().out == ""
    assert app.try_switch() and app.active is b and app.pending is None
    assert (app.tts.profile, app.tts.language) == (b.profile, b.language)
    assert app.llm.messages is b.messages
    assert (app.llm.reply_turn, app.llm.reply, app.llm.unheard) == (None, [], False)
    assert app.asr.carry == ""
    assert capsys.readouterr().out == "-> now talking to Bob (hi-romanized)\n"
    assert not app.try_switch()


def test_switch_typed_mid_reply_is_queued_until_idle(capsys):
    r = Rig([REPLY, ONE], piece_s=0.3)
    a, b = r.cs
    applied = []
    switch = r.app.try_switch

    def spy():
        ok = switch()
        if ok:
            applied.append((r.app.gate.is_set(), r.app.mic.listening, len(r.synth)))
        return ok

    r.app.try_switch = spy

    async def scenario():
        await r.speak()
        await asyncio.wait_for(wait_for(lambda: r.synth), 5)
        r.app.command("bob")
        assert r.app.pending is b and r.app.active is a
        assert "switching to Bob after this reply" in capsys.readouterr().out
        await r.idle()
        await asyncio.wait_for(wait_for(lambda: r.app.active is b), 5)
        first = list(r.synth)
        await r.speak()
        await r.idle()
        return first

    first = []

    async def wrapped():
        first.extend(await scenario())

    r.go(wrapped)
    assert len(first) == len(REPLY) and all(s == (a.profile, "en-us") for s in first)
    assert applied == [(True, False, len(REPLY))]
    second = r.synth[len(REPLY):]
    assert second and all(s == (b.profile, "hi-romanized") for s in second)


def test_switch_survives_barge_in_and_trims_old_companion():
    r = Rig([REPLY, ONE], piece_s=0.3)
    a, b = r.cs

    async def scenario():
        await r.speak()
        await asyncio.wait_for(wait_for(lambda: r.app.spk.first_audio is not None), 5)
        r.app.command("2")
        t = r.app.spk.first_audio + 0.45
        await asyncio.wait_for(wait_for(lambda: r.app.spk.clock() >= t), 5)
        await r.speak()
        assert r.app.pending is b and r.app.active is a
        await asyncio.wait_for(wait_for(lambda: r.app.active is b), 5)

    r.go(scenario)
    assert b.messages == []
    assert len(a.messages) == 4
    assert a.messages[0] == user("u0")
    heard = a.messages[1]["content"]
    assert heard in (" ".join(REPLY[:1]) + " (cut off)", " ".join(REPLY[:2]) + " (cut off)")
    assert a.messages[2:] == [user("u1"), assistant(ONE[0])]
    assert r.calls[1] == [*persona(a), *a.messages[:3]]


def test_resume_keeps_each_history_and_never_leaks():
    r = Rig([ONE, ["Bob says hello to you."], ["Ann again says hi here."]])
    a, b = r.cs

    async def scenario():
        await r.speak()
        await r.idle()
        r.app.command("2")
        await asyncio.wait_for(wait_for(lambda: r.app.active is b), 5)
        await r.speak()
        await r.idle()
        r.app.command("ann")
        await asyncio.wait_for(wait_for(lambda: r.app.active is a), 5)
        await r.speak()
        await r.idle()

    r.go(scenario)
    assert r.calls[0] == [*persona(a), user("u0")]
    assert r.calls[1] == [*persona(b), user("u1")]
    assert r.calls[2] == [*persona(a), user("u0"), assistant(ONE[0]), user("u2")]
    assert b.messages == [user("u1"), assistant("Bob says hello to you.")]
    assert a.messages == [user("u0"), assistant(ONE[0]), user("u2"), assistant("Ann again says hi here.")]


def test_persona_first_and_long_history_capped_in_view_only():
    r = Rig([ONE])
    a = r.cs[0]
    history = []
    for i in range(10):
        history += [user(f"q{i} " + "x" * 996), assistant(f"a{i} " + "y" * 996)]
    a.messages.extend(history)

    async def scenario():
        await r.speak()
        await r.idle()

    r.go(scenario)
    call = r.calls[0]
    assert call[:2] == persona(a)
    assert call[0]["role"] == "user" and call[1] == assistant("Okay.")
    assert call[-1] == user("u0")
    assert len(call) < 2 + len(history) + 1
    assert sum(len(m["content"]) for m in call[2:-1]) <= 6000
    assert a.messages[: len(history)] == history and len(a.messages) == len(history) + 2
    assert all(m not in a.messages for m in persona(a)[:1])


def test_command_parsing(capsys):
    a, b = companions()
    app = App([a, b], fns={"turn": None, "asr": lambda *x: "", "llm": lambda m: iter(()), "tts": lambda *x: iter(())})
    app.command("2")
    assert app.pending is b
    app.command("1")
    assert app.pending is None
    app.command("BoB")
    assert app.pending is b
    app.command("  aNN ")
    assert app.pending is None and not app.stop.is_set()
    assert capsys.readouterr().out == ""
    app.command("hello")
    app.command("3")
    out = capsys.readouterr().out
    assert out.count("1. Ann (en-us)") == 2 and out.count("2. Bob (hi-romanized)") == 2
    assert app.pending is None
    app.gate.clear()
    app.command("2")
    app.command("1")
    app.command("bob")
    assert app.pending is b
    assert capsys.readouterr().out.count("switching to Bob after this reply") == 2
    for word in ("quit", "EXIT", "q"):
        app.stop.clear()
        app.command(word)
        assert app.stop.is_set()


def test_quit_returns_within_a_second_while_llm_sleeps():
    r = Rig([ONE], think_s=2.0)
    took = []

    async def scenario():
        await r.speak()
        await asyncio.wait_for(wait_for(lambda: r.llm_started), 5)
        t0 = time.perf_counter()
        r.app.command("quit")
        await r.app.stop.wait()
        took.append(t0)

    async def main():
        task = asyncio.create_task(r.app.run())
        await asyncio.wait_for(scenario(), 5)
        await asyncio.wait_for(task, 1)
        return time.perf_counter() - took[0]

    assert asyncio.run(main()) < 1


def test_pipeline_exception_propagates():
    r = Rig([ONE])

    def boom(messages):
        raise RuntimeError("llm died")
        yield

    r.app.llm.fn = boom

    async def main():
        task = asyncio.create_task(r.app.run())
        speaking = asyncio.create_task(r.speak())
        try:
            await asyncio.wait_for(task, 5)
        finally:
            speaking.cancel()

    with pytest.raises(BaseException) as e:
        asyncio.run(main())
    assert "llm died" in repr(e.value) or any("llm died" in repr(x) for x in getattr(e.value, "exceptions", []))


def test_app_does_not_import_resona_base():
    code = (
        "import sys\n"
        "import resona_live.app as m\n"
        "from resona_live.companions import Companion\n"
        "from resona_live.processors.speaker import SimSpeaker\n"
        "bad = lambda: [k for k in sys.modules if k == 'resona_base' or k.startswith('resona_base.')]\n"
        "assert not bad(), bad()\n"
        "f = lambda *a: iter(())\n"
        "m.App([Companion('A', None, 'en-us', '')], fns={'turn': f, 'asr': f, 'llm': f, 'tts': f}, speaker=SimSpeaker, live_mic=False)\n"
        "assert not bad(), bad()\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def fake_fns(log=None):
    def llm(messages):
        if log is not None:
            log.append(("llm", messages))
        yield from ONE

    def tts(text, profile, language):
        if log is not None:
            log.append(("tts", language))
        yield np.zeros(int(TTS_SR * 0.04), dtype=np.float32)

    return {"turn": lambda a, sr: True, "asr": lambda s, sr, lang: "u", "llm": llm, "tts": tts}


def test_warmup_covers_every_stage_and_each_language_once():
    log = []
    app = App(companions(), fns=fake_fns(log), speaker=SimSpeaker, live_mic=False)
    asyncio.run(warmup(app))
    assert [k for k, _ in log] == ["llm", "tts", "tts"]
    assert log[0][1][:2] == persona(app.active)
    assert sorted(v for k, v in log if k == "tts") == ["en-us", "hi-romanized"]


def test_warmup_failure_is_named():
    fns = fake_fns()
    fns["asr"] = lambda *a: 1 / 0
    app = App(companions(), fns=fns, speaker=SimSpeaker, live_mic=False)
    with pytest.raises(RuntimeError, match="warmup asr failed: ZeroDivisionError"):
        asyncio.run(warmup(app))


def test_warmup_timeout(monkeypatch):
    monkeypatch.setattr(appmod, "WARMUP_TIMEOUT_S", 0.05)
    fns = fake_fns()
    fns["turn"] = lambda a, sr: time.sleep(0.3)
    app = App(companions(), fns=fns, speaker=SimSpeaker, live_mic=False)
    with pytest.raises(RuntimeError, match="warmup turn timed out"):
        asyncio.run(warmup(app))


def test_busy_checks(monkeypatch):
    monkeypatch.setattr(appmod, "_other_processes", lambda: ["42 python run_l2.py"])
    with pytest.raises(SystemExit, match="(?s)other resona processes.*run_l2"):
        refuse_if_busy()
    monkeypatch.setattr(appmod, "_other_processes", lambda: [])
    monkeypatch.setattr(appmod, "_gpu_used_mib", lambda: 4321)
    with pytest.raises(SystemExit, match="4321 MiB"):
        refuse_if_busy()
    monkeypatch.setattr(appmod, "_gpu_used_mib", lambda: 300)
    refuse_if_busy()
    monkeypatch.setattr(appmod, "_gpu_used_mib", lambda: None)
    refuse_if_busy()


def test_other_processes_finds_a_stranger_but_not_self():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)  # run_l9"])
    try:
        time.sleep(0.3)
        found = appmod._other_processes()
    finally:
        p.kill()
    assert any(f.startswith(f"{p.pid} ") for f in found)
    assert not any(f.startswith(f"{os.getpid()} ") for f in found)


def test_import_pulls_neither_hub_nor_resona_base():
    code = (
        "import sys, resona_live.app\n"
        "bad = [k for k in sys.modules if k.split('.')[0] in ('resona_base', 'huggingface_hub')]\n"
        "assert not bad, bad\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_main_forces_offline_env_before_anything_else(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    seen, exits = [], []
    monkeypatch.setattr(appmod, "_run", lambda args: seen.append((os.environ["HF_HUB_OFFLINE"], os.environ["TRANSFORMERS_OFFLINE"], args.companions)) or 0)
    monkeypatch.setattr(os, "_exit", exits.append)
    monkeypatch.setattr(appmod.signal, "signal", lambda *a: None)
    appmod.main(["--companions", "x.toml"])
    assert seen == [("1", "1", "x.toml")] and exits == [0]


def test_guarded_exit_codes(capsys):
    def raiser(exc):
        def f():
            raise exc
        return f

    assert appmod._guarded(lambda: 0) == 0
    assert appmod._guarded(raiser(SystemExit("nope"))) == 1
    assert appmod._guarded(raiser(SystemExit(3))) == 3
    assert appmod._guarded(raiser(SystemExit())) == 0
    assert appmod._guarded(raiser(KeyboardInterrupt())) == 130
    assert appmod._guarded(raiser(RuntimeError("bad"))) == 1
    err = capsys.readouterr().err
    assert "nope" in err and "error: RuntimeError: bad" in err and "Traceback" in err


def test_run_unwraps_single_exception_group_and_reraises_watcher_error():
    r = Rig([ONE])

    def boom(messages):
        raise RuntimeError("llm died")
        yield

    r.app.llm.fn = boom

    async def main():
        task = asyncio.create_task(r.app.run())
        speaking = asyncio.create_task(r.speak())
        try:
            await asyncio.wait_for(task, 5)
        finally:
            speaking.cancel()

    with pytest.raises(RuntimeError, match="llm died"):
        asyncio.run(main())

    r = Rig([ONE])
    r.app.try_switch = lambda: 1 / 0
    with pytest.raises(ZeroDivisionError):
        asyncio.run(r.app.run())


def test_noise_check(capsys):
    quiet = np.full(16000, 0.001, dtype=np.float32)
    loud = quiet.copy()
    loud[4000:4400] = 0.01
    noise_check(None, lambda d: quiet)
    noise_check(None, lambda d: None)
    assert capsys.readouterr().err == ""
    noise_check(None, lambda d: loud)
    assert "warning: room noise" in capsys.readouterr().err


class FakeTty:
    def __init__(self, lines):
        self.lines = lines

    def __iter__(self):
        return iter(self.lines)

    def isatty(self):
        return True


@pytest.fixture
def startup(tmp_path, monkeypatch):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    for n in ("ann", "bob"):
        (profiles / f"{n}.pt").write_bytes(b"")
    toml = tmp_path / "c.toml"
    toml.write_text(
        '[[companion]]\nname = "Ann"\nprofile = "ann"\nlanguage = "en-us"\npersonality = "kind"\n'
        '[[companion]]\nname = "Bob"\nprofile = "bob"\nlanguage = "hi-romanized"\npersonality = "terse"\n'
    )
    monkeypatch.setenv("RESONA_PROFILES_DIR", str(profiles))
    monkeypatch.setattr(appmod, "refuse_if_busy", lambda: None)
    monkeypatch.setattr(appmod, "select_audio_device", lambda: None)
    monkeypatch.setattr(appmod, "load_profile", lambda path: SimpleNamespace(ref_language="en-us" if "ann" in str(path) else "hi-romanized"))
    return SimpleNamespace(companions=str(toml), echo_k=None, half_duplex=False, aec=False, aec_warmup=None, no_vad=False, no_verify=False, speech_rms=None)


def run_fake(args, stdin, **kw):
    return appmod._run(args, fns=fake_fns(), speaker=SimSpeaker, live_mic=False, stdin=stdin, **kw)


def test_startup_banner_switch_through_stdin_and_quit(startup, capsys):
    r, w = os.pipe()
    stdin = os.fdopen(r)
    out = os.fdopen(w, "w")

    def type_later():
        time.sleep(0.5)
        out.write("2\n")
        out.flush()
        time.sleep(0.3)
        out.write("quit\n")
        out.flush()

    t = threading.Thread(target=type_later)
    t.start()
    t0 = time.perf_counter()
    assert run_fake(startup, stdin) == 0
    t.join()
    out.close()
    assert time.perf_counter() - t0 < 3
    text = capsys.readouterr().out
    assert "ready: 1) Ann  2) Bob" in text
    assert text.index("echo k=not calibrated (tail guard only; run calibrate)") < text.index("ready:")
    assert "type a number or a name to switch, 'quit' to exit" in text
    assert text.index("ready:") < text.index("-> now talking to Bob (hi-romanized)")
    assert text.count("warm tts") == 2


def test_stdin_lines_reach_command_in_order_on_loop_thread():
    app = App(companions(), fns=fake_fns(), speaker=SimSpeaker, live_mic=False)
    seen = []
    app.command = lambda line: seen.append((line, threading.current_thread()))
    r, w = os.pipe()
    stdin = os.fdopen(r)

    async def main():
        loop = asyncio.get_running_loop()
        threading.Thread(target=appmod._read_stdin, args=(app, loop, stdin), daemon=True).start()
        os.write(w, b"1\nbob\nxyz\n")
        os.close(w)
        await asyncio.wait_for(wait_for(lambda: len(seen) == 3), 3)
        await asyncio.sleep(0.1)
        assert not app.stop.is_set()
        return threading.current_thread()

    loop_thread = asyncio.run(main())
    assert [s for s, _ in seen] == ["1\n", "bob\n", "xyz\n"]
    assert all(t is loop_thread for _, t in seen)


def test_stdin_eof_on_non_tty_keeps_running_and_on_tty_quits():
    for stdin, quits in ((open(os.devnull), False), (FakeTty(["x\n"]), True)):
        app = App(companions(), fns=fake_fns(), speaker=SimSpeaker, live_mic=False)

        async def main():
            loop = asyncio.get_running_loop()
            threading.Thread(target=appmod._read_stdin, args=(app, loop, stdin), daemon=True).start()
            await asyncio.sleep(0.3)
            return app.stop.is_set()

        assert asyncio.run(main()) is quits


def test_status_lines_print_and_non_tty_eof_keeps_running(capsys):
    r = Rig([ONE])

    async def main():
        session = asyncio.create_task(appmod._session(r.app, open(os.devnull), False))
        await asyncio.wait_for(wait_for(lambda: "push" in vars(r.app.llm)), 5)
        await r.speak()
        await r.idle()
        await asyncio.sleep(0.2)
        assert not session.done() and not r.app.stop.is_set()
        r.app.stop.set()
        await asyncio.wait_for(session, 3)

    asyncio.run(main())
    text = capsys.readouterr().out
    assert "Ann: Okay then, that is the answer." in text
    assert "ready: 1) Ann  2) Bob" in text and "you: u1" in text


def test_missing_companions_file_points_to_example(startup):
    startup.companions = "/nonexistent/companions.toml"
    with pytest.raises(SystemExit, match="companions.example.toml"):
        run_fake(startup, open(os.devnull))


def test_busy_gpu_is_a_clear_exit(startup, monkeypatch):
    monkeypatch.setattr(appmod, "refuse_if_busy", refuse_if_busy)
    monkeypatch.setattr(appmod, "_other_processes", lambda: [])
    monkeypatch.setattr(appmod, "_gpu_used_mib", lambda: 5000)
    with pytest.raises(SystemExit, match="5000 MiB"):
        run_fake(startup, open(os.devnull))


def test_bad_companions_file_is_a_clear_exit(startup, tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text("")
    startup.companions = str(bad)
    with pytest.raises(SystemExit, match="no \\[\\[companion\\]\\] entries"):
        run_fake(startup, open(os.devnull))


def test_speaker_is_built_before_the_mic_and_shares_its_level(monkeypatch):
    order = []

    class SpyMic(appmod.MicSource):
        def __init__(self, *a, **k):
            order.append("mic")
            super().__init__(*a, **k)

    def speaker(gate):
        order.append("speaker")
        return SimSpeaker(gate)

    monkeypatch.setattr(appmod, "MicSource", SpyMic)
    app = App(companions(), fns=fake_fns(), speaker=speaker, live_mic=False)
    assert order == ["speaker", "mic"] and app.mic.level is app.spk.level
    assert (app.mic.echo_k, app.mic.half_duplex, app.mic.smooth, app.mic.speaking_min_frames) == (None, False, False, 10)


def test_audio_config_reaches_mic_and_speaker_level():
    audio = AudioConfig(echo_k=1.5, echo_tail_ms=200, ref_window_ms=100, speaking_min_ms=500, smooth=True, half_duplex=True)
    app = App(companions(), fns=fake_fns(), speaker=SimSpeaker, live_mic=False, audio=audio)
    assert (app.mic.echo_k, app.mic.half_duplex, app.mic.smooth) == (1.5, True, True)
    assert app.mic.speaking_min_frames == 20 and app.mic.ref_window_s == 0.1 and app.spk.level.tail_s == 0.2


def test_echo_line():
    assert appmod.echo_line(AudioConfig(echo_k=1.5)) == "echo k=1.5"
    assert "not calibrated" in appmod.echo_line(AudioConfig())


class Stop(Exception):
    pass


def test_cli_overrides_the_audio_table(startup, monkeypatch):
    toml = Path(startup.companions)
    toml.write_text("[audio]\necho_k = 1.0\nsmooth = true\n" + toml.read_text())
    seen = {}

    def spy(*a, **k):
        seen.update(k)
        raise Stop

    monkeypatch.setattr(appmod, "App", spy)
    with pytest.raises(Stop):
        run_fake(startup, open(os.devnull))
    assert seen["audio"] == AudioConfig(echo_k=1.0, smooth=True)
    startup.echo_k, startup.half_duplex = 2.5, True
    with pytest.raises(Stop):
        run_fake(startup, open(os.devnull))
    assert seen["audio"] == AudioConfig(echo_k=2.5, smooth=True, half_duplex=True)


def test_bad_audio_table_is_a_clear_exit(startup):
    toml = Path(startup.companions)
    toml.write_text("[audio]\necho_k = 0\n" + toml.read_text())
    with pytest.raises(SystemExit, match="audio.echo_k = 0 outside"):
        run_fake(startup, open(os.devnull))


def test_cli_rejects_bad_echo_k_and_accepts_flags():
    with pytest.raises(SystemExit) as e:
        appmod.main(["--echo-k", "0"])
    assert e.value.code == 2


class FakeSession:
    def __init__(self, log, fail=False):
        self.log, self.fail = log, fail

    def start(self):
        self.log.append("aec_start")
        if self.fail:
            raise AecError("no pactl")
        return "webrtc, source=s, sink=k"

    def stop(self):
        self.log.append("aec_stop")


@pytest.fixture
def traced(startup, monkeypatch):
    log = []
    monkeypatch.setattr(appmod, "refuse_if_busy", lambda: log.append("refuse"))
    monkeypatch.setattr(appmod, "select_audio_device", lambda: log.append("select"))

    async def session(app, stdin, live_mic):
        log.append("session")

    monkeypatch.setattr(appmod, "_session", session)
    return log


def test_aec_starts_after_refuse_before_streams_and_stops_on_quit(startup, traced, capsys):
    startup.aec = True
    run_fake(startup, open(os.devnull), aec_session=FakeSession(traced))
    assert traced == ["refuse", "aec_start", "select", "session", "aec_stop"]
    assert "aec: on (webrtc, source=s, sink=k)" in capsys.readouterr().out


def test_aec_stops_when_the_session_raises(startup, traced, monkeypatch):
    async def boom(app, stdin, live_mic):
        raise RuntimeError("pipeline died")

    monkeypatch.setattr(appmod, "_session", boom)
    startup.aec = True
    with pytest.raises(RuntimeError, match="pipeline died"):
        run_fake(startup, open(os.devnull), aec_session=FakeSession(traced))
    assert traced == ["refuse", "aec_start", "select", "aec_stop"]


def test_aec_start_failure_is_a_clear_exit_before_any_stream(startup, traced):
    startup.aec = True
    with pytest.raises(SystemExit, match="aec failed: no pactl"):
        run_fake(startup, open(os.devnull), aec_session=FakeSession(traced, fail=True))
    assert "select" not in traced


def test_aec_enabled_by_table_or_flag_only(startup, traced):
    run_fake(startup, open(os.devnull), aec_session=FakeSession(traced))
    assert "aec_start" not in traced
    toml = Path(startup.companions)
    toml.write_text("[audio]\naec = true\n" + toml.read_text())
    run_fake(startup, open(os.devnull), aec_session=FakeSession(traced))
    assert traced.count("aec_start") == 1


def test_echo_line_with_aec():
    assert appmod.echo_line(AudioConfig(aec=True)) == "echo k=not calibrated (aec on)"
    assert appmod.echo_line(AudioConfig(aec=True, echo_k=1.2)) == "echo k=1.2"


def test_cli_aec_flags_override_the_table(startup, monkeypatch):
    toml = Path(startup.companions)
    toml.write_text("[audio]\naec_warmup_s = 5\n" + toml.read_text())
    seen = {}

    def spy(*a, **k):
        seen.update(k)
        raise Stop

    monkeypatch.setattr(appmod, "App", spy)
    startup.aec, startup.aec_warmup = True, 0.0
    with pytest.raises(Stop):
        run_fake(startup, open(os.devnull), aec_session=FakeSession([]))
    assert seen["audio"].aec and seen["audio"].aec_warmup_s == 0.0


def test_cli_rejects_bad_aec_warmup():
    with pytest.raises(SystemExit) as e:
        appmod.main(["--aec-warmup", "99"])
    assert e.value.code == 2


def warm_app(seconds=1.0):
    log = []
    fns = fake_fns(log)
    fns["tts"] = lambda text, profile, language: iter([np.full(2400, 0.2, dtype=np.float32)])
    audio = AudioConfig(aec=True, aec_warmup_s=seconds)
    return App(companions(), fns=fns, speaker=SimSpeaker, live_mic=False, audio=audio), log


def test_aec_warmup_plays_without_starting_a_turn_or_history():
    app, log = warm_app(1.0)

    async def main():
        await warmup(app)
        assert len(app.warm_audio) == 2400
        task = asyncio.create_task(app.run())
        t0 = time.perf_counter()
        await appmod.aec_warmup(app)
        took = time.perf_counter() - t0
        app.stop.set()
        await asyncio.wait_for(task, 3)
        return took

    took = asyncio.run(main())
    assert 0.9 <= took < 4
    assert app.mic.turn == 0 and app.mic.fires == [] and app.llm.messages == [] and app.asr.carry == ""
    assert app.gate.is_set() and len(app.spk.replies) == 0 and app.mic.half_duplex is False
    assert app.spk.level.end > 0 and [k for k, _ in log] == ["llm"]


def test_aec_warmup_failure_warns_and_continues(capsys):
    app, _ = warm_app(1.0)
    app.warm_audio = None
    asyncio.run(appmod.aec_warmup(app))
    assert "warning: aec warm-up skipped" in capsys.readouterr().out
    assert app.gate.is_set() and app.mic.half_duplex is False


def test_session_warms_up_before_the_ready_banner(capsys):
    app, _ = warm_app(0.5)
    buf = []

    def banner():
        buf.append(capsys.readouterr().out)
        return "ready:" in "".join(buf)

    async def main():
        session = asyncio.create_task(appmod._session(app, open(os.devnull), False))
        await asyncio.wait_for(wait_for(banner), 8)
        app.stop.set()
        await asyncio.wait_for(session, 3)

    asyncio.run(main())
    text = "".join(buf)
    assert text.index("aec: warming up") < text.index("echo k=not calibrated (aec on)") < text.index("ready:")


SUBPROCESS = """
import sys
from types import SimpleNamespace
import resona_live.app as m
from resona_live.processors.speaker import SimSpeaker
marker = sys.argv[1]
class S:
    def start(self): return "webrtc, source=s, sink=k"
    def stop(self): open(marker, "w").write("stopped")
def gen(*a):
    return
    yield
m.refuse_if_busy = lambda: None
m.select_audio_device = lambda: None
m.load_profile = lambda p: SimpleNamespace(ref_language="en-us")
real = m._run
m._run = lambda args: real(args, fns={"turn": lambda a, sr: True, "asr": lambda *a: "", "llm": gen, "tts": gen},
                           speaker=SimSpeaker, live_mic=False, aec_session=S())
m.main(sys.argv[2:])
"""


@pytest.mark.parametrize("sig, code", [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
def test_signal_unloads_aec_and_exits_with_the_signal_code(startup, tmp_path, sig, code):
    marker = tmp_path / "stopped"
    env = {**os.environ, "RESONA_PROFILES_DIR": os.environ["RESONA_PROFILES_DIR"]}
    proc = subprocess.Popen([sys.executable, "-c", SUBPROCESS, str(marker), "--companions", startup.companions,
                             "--aec", "--aec-warmup", "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    watchdog = threading.Timer(30, proc.kill)
    watchdog.start()
    try:
        while "ready:" not in proc.stdout.readline():
            assert proc.poll() is None, proc.stderr.read()
        t0 = time.perf_counter()
        proc.send_signal(sig)
        proc.wait(timeout=3)
        assert proc.returncode == code and time.perf_counter() - t0 < 3
        assert marker.read_text() == "stopped"
    finally:
        watchdog.cancel()
        proc.kill()


def test_debug_traces_interrupt_heard_and_tts_log_and_saves_turn_clips(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(appmod, "CLIP_DIR", tmp_path / "clips")
    got = []

    class Turn:
        async def push(self, frame):
            got.append(frame)

    app = SimpleNamespace(
        pipe=SimpleNamespace(broadcast=got.append), mic=SimpleNamespace(), spk=SimpleNamespace(), tts=SimpleNamespace(), turn=Turn()
    )
    appmod._debug(app)
    app.mic.broadcast(Interrupt(3))
    app.spk.report(Control(3, "heard", (2, 1)))
    app.spk.report(Control(3, "sentence_end", (3, 1)))
    app.tts.log("tts dropped a sentence")
    asyncio.run(app.turn.push(TurnEnd(4, np.full(8000, 0.1, dtype=np.float32))))
    out = capsys.readouterr().out
    assert "interrupt turn 3" in out and "heard 1 sentence(s) of reply 2" in out and "tts dropped a sentence" in out
    assert "clip turn 4: 0.5 s rms 0.100" in out and (tmp_path / "clips" / "turn004.wav").is_file()
    assert "sentence_end" not in out and len(got) == 4


def test_voice_check_is_off_without_a_print_or_with_no_verify(tmp_path, monkeypatch, capsys):
    from resona_live import app as appmod

    monkeypatch.setattr(appmod, "VOICE_FILE", tmp_path / "missing.npz")
    assert appmod._voice(AudioConfig()) is None
    present = tmp_path / "v.npz"
    present.write_bytes(b"")
    monkeypatch.setattr(appmod, "VOICE_FILE", present)
    monkeypatch.setattr(appmod.VoiceId, "load", staticmethod(lambda *a, **k: "voice"))
    assert appmod._voice(AudioConfig(verify=False)) is None
    assert appmod._voice(AudioConfig()) == "voice"
    assert "voice check: on (v.npz)" in capsys.readouterr().out
    assert App(companions(), fns=fake_fns([]), speaker=SimSpeaker, live_mic=False).mic.voice is None
