import asyncio
import random
import threading
import time

import numpy as np
from test_processors import Sink, audio, collect, pool, run, scripted_asr, wait_for

from resona_live.frames import TTS_SR, Control, Interrupt, Transcript, TTSAudio, TurnEnd
from resona_live.pipeline import Pipeline
from resona_live.processors.asr import ASR
from resona_live.processors.llm import LLM
from resona_live.processors.mic import FRAME, MicSource
from resona_live.processors.speaker import SimSpeaker
from resona_live.processors.tts import TTS
from resona_live.processors.turn import Turn

LOUD = 0.3 * np.ones(FRAME, dtype=np.float32)
QUIET = np.zeros(FRAME, dtype=np.float32)

REPLY = [f"Sentence {i} here, then {i} more, and {i} end." for i in range(1, 5)]
PIECE_S = 0.04
SENTENCE_S = 3 * PIECE_S
THINK_S = 0.06
GAP_S = 0.02

# interrupt window in seconds after first audio, and the heard counts it may report; None = timed off TurnEnd
POINTS = {
    "asr": None,
    "think": None,
    "early": (0.01, 0.05, {0}),
    "mid": (0.15, 0.21, {1}),
    "boundary": (2 * SENTENCE_S - 0.003, 2 * SENTENCE_S + 0.003, {1, 2}),
    "last": (0.39, 0.43, {3}),
    "drain": (0.44, 0.46, {3}),
    "control": None,
}


def fake_synth(text, profile, language):
    yield np.zeros(int(TTS_SR * PIECE_S), dtype=np.float32)


def user(text):
    return {"role": "user", "content": text}


def assistant(n):
    text = " ".join(REPLY[:n])
    return {"role": "assistant", "content": text if n == len(REPLY) else f"{text} (cut off)"}


def trial(kind: str, rng: random.Random, fast: bool = False) -> dict:
    gate = asyncio.Event()
    gate.set()
    events, accepted, mic_audio, transcripts, turn_ends, calls = [], [], [], [], [], []
    asr_calls = [0]

    def asr_fn(samples, sr, language):
        k, asr_calls[0] = asr_calls[0], asr_calls[0] + 1
        if k == 0 and kind == "asr":
            time.sleep(0.1)
        return f"u{k}"

    synth_calls = [0]

    def synth(text, profile, language):
        synth_calls[0] += 1
        if fast and synth_calls[0] == 1:
            time.sleep(0.1)
        yield from fake_synth(text, profile, language)

    def generate(messages):
        calls.append(list(messages))
        time.sleep(0 if fast else THINK_S)
        for s in REPLY if len(calls) == 1 or kind == "asr" else REPLY[:1]:
            yield s
            time.sleep(0 if fast else GAP_S)

    async def go():
        mic = MicSource(gate)
        turn = Turn(pool(), lambda a, sr: True, gate=gate)
        asr = ASR(pool(), asr_fn)
        llm = LLM(pool(), generate, target_chars=10, min_words=2)
        tts = TTS(pool(), None, fn=synth)
        spk = SimSpeaker(gate)
        pipe = Pipeline(mic, turn, asr, llm, tts, spk)
        if fast:
            for p in pipe.procs[3:]:
                p.inbox = asyncio.Queue()

        def broadcast(frame):
            events.append((frame, len(accepted)))
            pipe.broadcast(frame)

        mic.broadcast = spk.report = broadcast

        def tap(proc, fn):
            orig = proc.push

            async def push(frame):
                fn(frame)
                await orig(frame)

            proc.push = push

        tap(mic, lambda f: mic_audio.append(f))
        tap(turn, lambda f: turn_ends.append(f) if isinstance(f, TurnEnd) else None)
        tap(asr, lambda f: transcripts.append(f) if isinstance(f, Transcript) else None)
        process = spk.process

        async def counted(frame):
            if isinstance(frame, TTSAudio):
                accepted.append(frame.turn)
            async for out in process(frame):
                yield out

        spk.process = counted
        tasks = [asyncio.create_task(mic.listen())] + [asyncio.create_task(p.run()) for p in pipe.procs[1:]]

        async def feed(blocks):
            for b in blocks:
                mic.frames.put_nowait((b, 0.0))
            while not mic.frames.empty():
                await asyncio.sleep(0)
            await asyncio.sleep(0.002)

        async def speak():
            await feed([LOUD] * 34)
            await asyncio.wait_for(wait_for(lambda: not gate.is_set()), 5)
            await feed([QUIET] * 4)

        try:
            await feed([QUIET] * 10)
            await speak()
            if kind == "control":
                await asyncio.wait_for(wait_for(gate.is_set), 5)
            elif kind in ("asr", "think"):
                await asyncio.sleep(0.04)
            else:
                lo, hi, _ = POINTS[kind]
                await asyncio.wait_for(wait_for(lambda: spk.first_audio is not None), 5)
                t_int = spk.first_audio + rng.uniform(lo, hi)
                await asyncio.wait_for(wait_for(lambda: spk.clock() >= t_int), 5)
            await speak()
            t0 = time.perf_counter()
            await asyncio.wait_for(wait_for(gate.is_set), 5)
            elapsed = time.perf_counter() - t0
        finally:
            for t in tasks:
                t.cancel()
        return mic, spk, elapsed

    mic, spk, elapsed = asyncio.run(go())
    return dict(events=events, accepted=accepted, mic_audio=mic_audio, transcripts=transcripts, calls=calls,
                mic=mic, spk=spk, gate=gate, elapsed=elapsed)


def check(kind: str, r: dict) -> None:
    mic, spk = r["mic"], r["spk"]
    new = mic.turn
    interrupts = [(f, n) for f, n in r["events"] if isinstance(f, Interrupt)]
    reports = [f.value for f, _ in r["events"] if isinstance(f, Control) and f.name == "heard"]
    heard = [v for v in reports if v[0] != new]
    assert [v for v in reports if v[0] == new] in ([], [(new, 4 if kind == "asr" else 1)])
    want = 0 if kind == "control" else 1
    assert len(interrupts) == want and sum(fire[2] for fire in mic.fires) == want
    if interrupts:
        assert interrupts[0][0].turn == new
        assert all(t == new for t in r["accepted"][interrupts[0][1]:])
    if kind in ("asr", "think"):
        assert heard == []
        assert r["calls"][-1] == [user("u0 u1")]
    elif kind == "control":
        assert heard == [(new - 1, 4)]
        assert r["calls"][-1] == [user("u0"), assistant(4), user("u1")]
    else:
        assert len(heard) == 1 and heard[0][0] == 1 and heard[0][1] in POINTS[kind][2]
        h = heard[0][1]
        assert r["calls"][-1] == ([user("u0 u1")] if h == 0 else [user("u0"), assistant(h), user("u1")])
    for c in r["calls"]:
        assert all(a["role"] != b["role"] for a, b in zip(c, c[1:]))
    text = "u0 u1" if kind == "asr" else "u1"
    assert r["transcripts"][-1] == Transcript(new, text)
    assert [a for a in r["mic_audio"] if a.turn == new][0].samples.shape == (8000,)
    assert r["elapsed"] < 3
    assert r["gate"].is_set() and not mic.listening
    assert spk._play_end is None and not spk._markers and spk._reply_turn is None


def trial_kinds(seed: int, n: int = 30) -> list[str]:
    rng = random.Random(seed)
    kinds = list(POINTS) * 3 + [rng.choice(list(POINTS)) for _ in range(n - 3 * len(POINTS))]
    rng.shuffle(kinds)
    return kinds


def test_barge_in_30_trials():
    rng = random.Random(7)
    failures = []
    for i, kind in enumerate(trial_kinds(7)):
        try:
            check(kind, trial(kind, rng))
        except AssertionError as e:
            failures.append((i, kind, str(e)[:300]))
    assert not failures, f"{30 - len(failures)}/30 passed: {failures}"


def test_fast_llm_history_keeps_only_what_was_heard():
    rng = random.Random(3)
    for kind in ("think", "early", "think", "early"):
        r = trial(kind, rng, fast=True)
        assert len(r["calls"][0]) == 1
        check(kind, r)


def test_asr_interrupt_while_blocked_in_pool_carries_and_emits_nothing():
    release, started = threading.Event(), threading.Event()

    def fn(a, sr, lang):
        started.set()
        release.wait(5)
        return "hello"

    asr = ASR(pool(), fn)

    async def go():
        task = asyncio.create_task(collect(asr, TurnEnd(0, audio(2, 1))))
        while not started.is_set():
            await asyncio.sleep(0.001)
        asr.on_system(Interrupt(1))
        release.set()
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(go()) == [] and asr.carry == "hello"


def test_asr_carry_with_empty_new_transcript_emits_carry():
    asr = scripted_asr("hello", "")
    asr.turn = 1

    async def go():
        await collect(asr, TurnEnd(0, audio(2, 1)))
        return await collect(asr, TurnEnd(1, audio(2, 1)))

    assert asyncio.run(go()) == [Transcript(1, "hello")] and asr.carry == ""


def test_asr_two_stale_turns_accumulate_into_one_carry():
    asr = scripted_asr("a", "b", "c")
    asr.turn = 2

    async def go():
        assert await collect(asr, TurnEnd(0, audio(2, 1))) == []
        assert await collect(asr, TurnEnd(1, audio(2, 1))) == []
        return await collect(asr, TurnEnd(2, audio(2, 1)))

    assert asyncio.run(go()) == [Transcript(2, "a b c")]


def test_llm_interrupt_mid_generation_then_heard_keeps_first_n_sentences():
    release, closed = threading.Event(), []

    def gen(messages):
        try:
            yield "first sentence is here."
            yield "second sentence is here."
            release.wait(5)
            yield "third sentence is here."
        finally:
            closed.append(True)

    llm, sink = LLM(pool(), gen, chunk=False), Sink()
    pipe = Pipeline(llm, sink)

    async def feed():
        await pipe.put(Transcript(0, "hi"))
        await wait_for(lambda: sum(isinstance(f, Control) for f in sink.got) == 2)
        pipe.broadcast(Interrupt(1))
        release.set()

    run(pipe, feed, lambda: wait_for(lambda: closed))
    assert llm.messages == [user("hi")]
    llm.on_system(Control(1, "heard", (0, 1)))
    assert llm.messages == [user("hi"), {"role": "assistant", "content": "first sentence is here. (cut off)"}]
