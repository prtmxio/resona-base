import asyncio
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from resona_live.frames import Control, LLMText, Transcript, TTSAudio, TurnEnd
from resona_live.pipeline import Pipeline, Processor
from resona_live.processors.asr import ASR
from resona_live.processors.llm import LLM
from resona_live.processors.source import BLOCK, ClipSource
from resona_live.processors.speaker import SimSpeaker
from resona_live.processors.tts import TTS
from resona_live.processors.turn import Turn

SENTENCE = "Well, I think we should go to the market today, and then we can cook dinner together."


class Sink(Processor):
    def __init__(self):
        super().__init__()
        self.got = []

    async def process(self, frame):
        self.got.append(frame)
        return
        yield


def run(pipe, feed, until, timeout=10):
    async def main():
        task = asyncio.create_task(pipe.run())
        try:
            await asyncio.wait_for(feed(), timeout)
            await asyncio.wait_for(until(), timeout)
        finally:
            task.cancel()

    asyncio.run(main())


async def wait_for(pred):
    while not pred():
        await asyncio.sleep(0.005)


def pool():
    return ThreadPoolExecutor(max_workers=1)


def fake_generate(messages):
    yield SENTENCE
    yield "Short one here."


def fake_synth(text, profile, language):
    if "bad" in text:
        raise ValueError("no usable draw")
    yield np.zeros(2400, dtype=np.float64)


def test_llm_chunks_then_reply_end():
    llm, sink = LLM(pool(), fake_generate, target_chars=20), Sink()
    pipe = Pipeline(llm, sink)

    async def feed():
        await pipe.put(Transcript(0, "hi"))

    run(pipe, feed, lambda: wait_for(lambda: sink.got and isinstance(sink.got[-1], Control)))
    texts = [f.text for f in sink.got if isinstance(f, LLMText)]
    assert len(texts) > 2
    assert " ".join(texts) == f"{SENTENCE} Short one here."
    assert isinstance(sink.got[-1], Control) and sink.got[-1].name == "reply_end"
    assert llm.messages[-1] == {"role": "assistant", "content": f"{SENTENCE} Short one here."}


def test_sentence_mode():
    llm, sink = LLM(pool(), fake_generate, chunk=False), Sink()
    pipe = Pipeline(llm, sink)

    async def feed():
        await pipe.put(Transcript(0, "hi"))

    run(pipe, feed, lambda: wait_for(lambda: len(sink.got) == 3))
    assert [f.text for f in sink.got[:2]] == [SENTENCE, "Short one here."]


def test_empty_asr_ends_in_reply_end():
    sink = Sink()
    pipe = Pipeline(ASR(pool(), lambda a, sr, lang: "  "), sink)

    async def feed():
        await pipe.put(TurnEnd(3, np.zeros(16000, dtype=np.float32)))

    run(pipe, feed, lambda: wait_for(lambda: sink.got))
    assert sink.got == [Control(3, "reply_end")]


def test_full_chain_order_and_tts_value_error():
    def gen(messages):
        yield "this is fine, and then some more words to say here."
        yield "this one is bad, so it will fail to render at all."
        yield "this is fine again, with plenty of words in it too."

    tts = TTS(pool(), None, fn=fake_synth)
    sink = Sink()
    pipe = Pipeline(ASR(pool(), lambda a, sr, lang: "hello"), LLM(pool(), gen, chunk=False), tts, sink)

    async def feed():
        await pipe.put(TurnEnd(0, np.zeros(16000, dtype=np.float32)))

    run(pipe, feed, lambda: wait_for(lambda: sink.got and isinstance(sink.got[-1], Control)))
    kinds = [type(f) for f in sink.got]
    assert kinds == [TTSAudio, TTSAudio, Control]
    assert sink.got[0].samples.dtype == np.float32
    assert tts.failures == 1


def test_one_thread_per_pool():
    idents = {"asr": set(), "llm": set(), "tts": set()}
    main_ident = []

    def asr_fn(a, sr, lang):
        idents["asr"].add(threading.get_ident())
        return "x"

    def gen(messages):
        yield "one two three four five six seven."
        yield "eight nine ten eleven twelve thirteen."

    def llm_fn(messages):
        for s in gen(messages):
            idents["llm"].add(threading.get_ident())
            yield s

    def tts_fn(text, profile, language):
        idents["tts"].add(threading.get_ident())
        yield np.zeros(10, dtype=np.float32)

    sink = Sink()
    pipe = Pipeline(ASR(pool(), asr_fn), LLM(pool(), llm_fn, chunk=False), TTS(pool(), None, fn=tts_fn), sink)

    async def feed():
        main_ident.append(threading.get_ident())
        for t in range(3):
            await pipe.put(TurnEnd(t, np.zeros(16000, dtype=np.float32)))

    run(pipe, feed, lambda: wait_for(lambda: sum(isinstance(f, Control) for f in sink.got) == 3))
    assert all(len(v) == 1 for v in idents.values())
    pool_idents = set().union(*idents.values())
    assert len(pool_idents) == 3
    assert main_ident[0] not in pool_idents


def test_event_loop_stays_responsive():
    gaps = []

    def slow(a, sr, lang):
        time.sleep(0.3)
        return "x"

    async def heartbeat():
        last = time.perf_counter()
        while True:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    sink = Sink()
    pipe = Pipeline(ASR(pool(), slow), sink)

    async def feed():
        hb = asyncio.create_task(heartbeat())
        await pipe.put(TurnEnd(0, np.zeros(16000, dtype=np.float32)))
        await wait_for(lambda: sink.got)
        hb.cancel()

    run(pipe, feed, lambda: asyncio.sleep(0))
    assert max(gaps) <= 0.1


def test_stale_turn_closes_generator():
    release = threading.Event()
    produced = []
    closed_on = []
    total = 100

    def gen(messages):
        try:
            for i in range(total):
                produced.append(i)
                yield f"sentence number {i} is here now."
                release.wait(5)
        finally:
            closed_on.append(threading.get_ident())

    llm, sink = LLM(pool(), gen, chunk=False), Sink()
    pipe = Pipeline(llm, sink)
    main_ident = []

    async def feed():
        main_ident.append(threading.get_ident())
        await pipe.put(Transcript(0, "hi"))
        await wait_for(lambda: sink.got)
        llm.turn = 1
        release.set()

    run(pipe, feed, lambda: wait_for(lambda: closed_on))
    assert len(produced) < total
    assert len(closed_on) == 1 and closed_on[0] != main_ident[0]
    assert not any(isinstance(f, Control) for f in sink.got)


def test_empty_reply_not_added_to_history():
    llm, sink = LLM(pool(), lambda messages: iter(()), chunk=False), Sink()
    pipe = Pipeline(llm, sink)

    async def feed():
        await pipe.put(Transcript(0, "hi"))

    run(pipe, feed, lambda: wait_for(lambda: sink.got))
    assert llm.messages == [{"role": "user", "content": "hi"}]


def test_tts_concatenates_all_arrays():
    def two(text, profile, language):
        yield np.zeros(1000, dtype=np.float64)
        yield np.ones(500, dtype=np.float32)

    sink = Sink()
    pipe = Pipeline(TTS(pool(), None, fn=two), sink)

    async def feed():
        await pipe.put(LLMText(0, "a"))

    run(pipe, feed, lambda: wait_for(lambda: sink.got))
    assert sink.got[0].samples.shape == (1500,) and sink.got[0].samples.dtype == np.float32


def test_tts_blank_text_emits_nothing_and_keeps_running():
    def blank(text, profile, language):
        if not text.strip():
            return
        yield np.zeros(100, dtype=np.float32)

    tts, sink = TTS(pool(), None, fn=blank), Sink()
    pipe = Pipeline(tts, sink)

    async def feed():
        await pipe.put(LLMText(0, "  "))
        await pipe.put(LLMText(0, "ok"))

    run(pipe, feed, lambda: wait_for(lambda: sink.got))
    assert len(sink.got) == 1 and tts.failures == 1


def test_fast_reply_does_not_deadlock_next_play():
    gate = asyncio.Event()
    gate.set()
    src, sp = ClipSource(gate, speed=200), SimSpeaker(gate)
    pipe = Pipeline(src, Turn(pool(), lambda audio, sr: True), ASR(pool(), lambda a, sr, lang: ""), sp)
    clip = np.ones(16000, dtype=np.float32)

    async def feed():
        await src.play(clip)
        await wait_for(lambda: len(sp.replies) == 1)
        await asyncio.wait_for(src.play(clip), 2)

    run(pipe, feed, lambda: asyncio.sleep(0))


def test_source_turn_end_and_gate():
    seen = []

    def complete(audio, sr):
        seen.append(len(audio))
        return len(audio) >= 24000

    gate = asyncio.Event()
    gate.set()
    src, sink = ClipSource(gate, speed=200), Sink()
    pipe = Pipeline(src, Turn(pool(), complete), sink)
    clip = np.ones(16000, dtype=np.float32)

    async def feed():
        await src.play(clip)
        await wait_for(lambda: any(isinstance(f, TurnEnd) for f in sink.got))
        assert not gate.is_set()
        blocked = asyncio.create_task(src.play(clip))
        await asyncio.sleep(0.1)
        assert not blocked.done() and len(sink.got) == 1
        gate.set()
        await blocked
        await wait_for(lambda: len(sink.got) == 2)

    run(pipe, feed, lambda: asyncio.sleep(0))
    assert [f.turn for f in sink.got] == [0, 1]
    assert sink.got[0].samples.dtype == np.float32 and sink.got[0].samples.ndim == 1
    assert min(seen) >= 16000


def test_source_keeps_feeding_until_turn_end_or_cap():
    done = asyncio.Event()

    class Ender(Sink):
        async def process(self, frame):
            self.got.append(frame)
            done.set()
            return
            yield

    def after(n):
        return lambda audio, sr: len(audio) >= n

    for fn, want in ((after(10**9), 20 * 16000), (after(48000), 48000)):
        gate = asyncio.Event()
        gate.set()
        done.clear()
        src, sink = ClipSource(gate, speed=500), Ender()
        pipe = Pipeline(src, Turn(pool(), fn), sink)
        clip = np.ones(16000, dtype=np.float32)

        async def feed():
            await src.play(clip, until=done)

        run(pipe, feed, lambda: wait_for(lambda: sink.got))
        assert len(sink.got) == 1 and want <= len(sink.got[0].samples) < want + BLOCK


def test_sim_speaker_end_to_end_reopens_gate():
    gate = asyncio.Event()
    sp = SimSpeaker(gate)
    pipe = Pipeline(TTS(pool(), None, fn=fake_synth), sp)

    async def feed():
        await pipe.put(LLMText(0, "a"))
        await pipe.put(LLMText(0, "b"))
        await pipe.put(Control(0, "reply_end"))

    run(pipe, feed, gate.wait)
    r = sp.replies[0]
    assert len(sp.replies) == 1 and r["first_audio"] is not None
    assert r["n_gaps"] == len(r["gaps_ms"]) and r["underflows"] == 0


def test_importing_processors_does_not_import_resona_base():
    code = (
        "import sys, resona_live.audio, resona_live.chunker, "
        "resona_live.processors.turn, resona_live.processors.asr, resona_live.processors.llm, "
        "resona_live.processors.tts, resona_live.processors.source, resona_live.processors.speaker; "
        "sys.exit('resona_base' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
