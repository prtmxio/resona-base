import asyncio
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_processors import wait_for

from resona_live.app import App
from resona_live.companions import Companion
from resona_live.frames import TTS_SR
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
    return [user(f"In this conversation you are {c.name}. {c.personality}"), assistant("Okay.")]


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
    assert heard in (" ".join(REPLY[:1]), " ".join(REPLY[:2]))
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
