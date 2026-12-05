import asyncio
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from resona_live.frames import MIC_SR, AudioIn, Control, Interrupt, LLMText, SpeechPause, Transcript, TTSAudio, TurnEnd
from resona_live.pipeline import Pipeline, Processor
from resona_live.processors.asr import ASR
from resona_live.processors.llm import LLM
from resona_live.processors.source import BLOCK, ClipSource
from resona_live.processors.speaker import SimSpeaker
from resona_live.processors.tts import TTS
from resona_live.processors.turn import SPEECH_EPS, Turn, tail_is_quiet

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


def empty_generate(messages):
    return
    yield


def ended(sink):
    return any(isinstance(f, Control) and f.name == "reply_end" for f in sink.got)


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

    run(pipe, feed, lambda: wait_for(lambda: ended(sink)))
    assert [f.text for f in sink.got if isinstance(f, LLMText)] == [SENTENCE, "Short one here."]
    assert [f.value for f in sink.got if isinstance(f, Control) and f.name == "sentence_end"] == [(0, 1), (0, 2)]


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

    run(pipe, feed, lambda: wait_for(lambda: ended(sink)))
    kinds = [type(f) for f in sink.got if not (isinstance(f, Control) and f.name == "sentence_end")]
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

    run(pipe, feed, lambda: wait_for(lambda: sum(isinstance(f, Control) and f.name == "reply_end" for f in sink.got) == 3))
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
    pipe = Pipeline(ASR(pool(), slow, early=True), sink)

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
    assert not any(isinstance(f, Control) and f.name == "reply_end" for f in sink.got)


def test_empty_reply_not_added_to_history():
    llm, sink = LLM(pool(), empty_generate, chunk=False), Sink()
    pipe = Pipeline(llm, sink)

    async def feed():
        await pipe.put(Transcript(0, "hi"))

    run(pipe, feed, lambda: wait_for(lambda: sink.got))
    assert llm.messages == [{"role": "user", "content": "hi"}]


def user(text):
    return {"role": "user", "content": text}


def three(messages):
    yield "first sentence is here."
    yield "second sentence is here."
    yield "third sentence is here."


def replied(gen=three):
    llm = LLM(pool(), gen, chunk=False)
    asyncio.run(collect(llm, Transcript(0, "hi")))
    return llm


def test_trim_full_reply_keeps_all_sentences():
    llm = replied()
    before = list(llm.messages)
    llm.on_system(Control(1, "heard", (0, 3)))
    assert llm.messages == before and len(before) == 2


def test_trim_to_zero_keeps_a_cut_off_marker_not_the_reply():
    llm = replied()
    llm.on_system(Control(1, "heard", (0, 0)))
    assert llm.messages == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "(cut off)"}]


def test_trim_to_one_of_three_keeps_first_sentence():
    llm = replied()
    llm.on_system(Control(1, "heard", (0, 1)))
    assert llm.messages[-1] == {"role": "assistant", "content": "first sentence is here. (cut off)"}
    assert len(llm.messages) == 2


def test_trim_is_idempotent():
    llm = replied()
    llm.on_system(Control(1, "heard", (0, 2)))
    once = list(llm.messages)
    llm.on_system(Control(1, "heard", (0, 2)))
    assert llm.messages == once


def test_heard_for_unrelated_turn_is_ignored():
    llm = replied()
    before = list(llm.messages)
    llm.on_system(Control(1, "heard", (5, 1)))
    assert llm.messages == before


def test_interrupt_after_full_reply_without_heard_pops_it_then_heard_restores_n():
    llm = replied()
    llm.on_system(Interrupt(1))
    assert llm.messages == [user("hi")]
    llm.on_system(Interrupt(2))
    assert llm.messages == [user("hi")]
    llm.on_system(Control(2, "heard", (0, 2)))
    assert llm.messages == [user("hi"), {"role": "assistant", "content": "first sentence is here. second sentence is here. (cut off)"}]
    llm.on_system(Control(2, "heard", (0, 2)))
    assert len(llm.messages) == 2


def test_interrupt_after_drain_ack_does_not_trim():
    llm = replied()
    llm.on_system(Control(0, "heard", (0, 3)))
    before = list(llm.messages)
    llm.on_system(Interrupt(1))
    assert llm.messages == before


def test_heard_for_other_turn_does_not_clear_unheard():
    llm = replied()
    llm.on_system(Control(0, "heard", (5, 3)))
    llm.on_system(Interrupt(1))
    assert llm.messages == [user("hi")]


def test_interrupt_while_generating_leaves_history_to_process():
    llm = LLM(pool(), three, chunk=False)
    llm.messages.append(user("hi"))
    llm.reply_turn, llm.unheard = 0, True
    llm.on_system(Interrupt(1))
    assert llm.messages == [user("hi")]


def test_consecutive_user_transcripts_merge():
    llm = LLM(pool(), empty_generate, chunk=False)
    asyncio.run(collect(llm, Transcript(0, "hello")))
    asyncio.run(collect(llm, Transcript(1, "there")))
    assert llm.messages == [{"role": "user", "content": "hello there"}]


def test_interrupt_mid_generation_closes_generator_and_skips_history():
    release = threading.Event()
    closed = []

    def gen(messages):
        try:
            yield "first sentence is here."
            release.wait(5)
            yield "second sentence is here."
        finally:
            closed.append(True)

    llm, sink = LLM(pool(), gen, chunk=False), Sink()
    pipe = Pipeline(llm, sink)

    async def feed():
        await pipe.put(Transcript(0, "hi"))
        await wait_for(lambda: any(isinstance(f, Control) for f in sink.got))
        pipe.broadcast(Interrupt(1))
        release.set()

    run(pipe, feed, lambda: wait_for(lambda: closed))
    assert llm.messages == [{"role": "user", "content": "hi"}]
    assert not ended(sink)


def test_no_adjacent_same_role_after_interrupt_then_transcript():
    llm = replied()
    llm.on_system(Interrupt(1))
    llm.on_system(Control(1, "heard", (0, 1)))
    asyncio.run(collect(llm, Transcript(1, "wait")))
    roles = [m["role"] for m in llm.messages]
    assert roles == ["user", "assistant", "user", "assistant"]
    assert llm.messages[2]["content"] == "wait"
    llm.on_system(Interrupt(2))
    llm.on_system(Control(2, "heard", (1, 0)))
    asyncio.run(collect(llm, Transcript(2, "again")))
    assert [m["role"] for m in llm.messages[2:]] == ["user", "assistant", "user", "assistant"]
    assert [m["content"] for m in llm.messages[2:5]] == ["wait", "(cut off)", "again"]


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

    for fn, want in ((after(10**9), 48000), (after(48000), 48000)):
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


def audio(speech_blocks, silence_blocks):
    return np.concatenate([np.full(BLOCK * speech_blocks, 0.3, np.float32), np.zeros(BLOCK * silence_blocks, np.float32)])


async def collect(proc, frame):
    return [f async for f in proc.process(frame)]


def counting_asr(text="hello", early=True, **kw):
    calls = []

    def fn(a, sr, lang):
        calls.append(len(a))
        return text

    return ASR(pool(), fn, early=early, **kw), calls


def test_early_asr_reuses_speculation_when_tail_silent():
    asr, calls = counting_asr()

    async def go():
        assert await collect(asr, SpeechPause(0, audio(6, 2))) == []
        return await collect(asr, TurnEnd(0, audio(6, 5)))

    out = asyncio.run(go())
    assert calls == [BLOCK * 8] and out == [Transcript(0, "hello")]


def test_early_asr_retranscribes_when_speech_resumes():
    asr, calls = counting_asr()

    async def go():
        await collect(asr, SpeechPause(0, audio(6, 2)))
        return await collect(asr, TurnEnd(0, np.concatenate([audio(6, 2), audio(2, 3)])))

    asyncio.run(go())
    assert len(calls) == 2 and calls[1] == BLOCK * 13


def test_early_asr_ignores_speculation_from_other_turn():
    asr, calls = counting_asr()

    async def go():
        await collect(asr, SpeechPause(0, audio(6, 2)))
        await collect(asr, TurnEnd(1, audio(6, 5)))

    asyncio.run(go())
    assert len(calls) == 2


def test_early_asr_skips_when_inbox_nonempty():
    asr, calls = counting_asr()

    async def go():
        asr.inbox.put_nowait(TurnEnd(0, audio(6, 5)))
        await collect(asr, SpeechPause(0, audio(6, 2)))

    asyncio.run(go())
    assert calls == []


def test_early_asr_turn_end_during_speculation_waits_without_second_call():
    release = threading.Event()
    calls = []

    def slow(a, sr, lang):
        calls.append(len(a))
        release.wait(5)
        return "hello"

    sink = Sink()
    pipe = Pipeline(ASR(pool(), slow, early=True), sink)

    async def feed():
        await pipe.put(SpeechPause(0, audio(6, 2)))
        await wait_for(lambda: calls)
        await pipe.put(TurnEnd(0, audio(6, 5)))
        await asyncio.sleep(0.05)
        assert not sink.got
        release.set()

    run(pipe, feed, lambda: wait_for(lambda: sink.got))
    assert calls == [BLOCK * 8] and sink.got == [Transcript(0, "hello")]


def test_early_asr_off_ignores_pause():
    asr, calls = counting_asr(early=False)

    async def go():
        assert await collect(asr, SpeechPause(0, audio(6, 2))) == []
        return await collect(asr, TurnEnd(0, audio(6, 5)))

    asyncio.run(go())
    assert calls == [BLOCK * 11]


def test_early_asr_empty_text_is_reply_end():
    asr, calls = counting_asr(text="  ")

    async def go():
        await collect(asr, SpeechPause(0, audio(6, 2)))
        return await collect(asr, TurnEnd(0, audio(6, 5)))

    assert asyncio.run(go()) == [Control(0, "reply_end")] and len(calls) == 1


def feed_turn(turn, blocks):
    async def go():
        return [f for b in blocks for f in await collect(turn, AudioIn(0, b))]

    return asyncio.run(go())


def test_turn_one_pause_per_silence_run_and_again_after_speech():
    speech, quiet = np.full(BLOCK, 0.3, np.float32), np.zeros(BLOCK, np.float32)
    turn = Turn(pool(), lambda a, sr: False, pause=True)
    out = feed_turn(turn, [speech] * 6 + [quiet] * 4 + [speech] + [quiet] * 3)
    assert [len(f.samples) for f in out] == [BLOCK * 8, BLOCK * 13]
    assert all(isinstance(f, SpeechPause) for f in out)


def test_turn_pause_precedes_turn_end_and_state_resets():
    speech, quiet = np.full(BLOCK, 0.3, np.float32), np.zeros(BLOCK, np.float32)
    turn = Turn(pool(), lambda a, sr: len(a) >= BLOCK * 8, pause=True)
    out = feed_turn(turn, [speech] * 6 + [quiet] * 2)
    assert [type(f) for f in out] == [SpeechPause, TurnEnd]
    assert turn.loudest == 0.0 and turn.quiet_n == 0 and not turn.paused


def test_turn_pause_off_emits_nothing():
    speech, quiet = np.full(BLOCK, 0.3, np.float32), np.zeros(BLOCK, np.float32)
    assert feed_turn(Turn(pool(), lambda a, sr: False), [speech] * 6 + [quiet] * 4) == []


def test_turn_silence_only_never_pauses():
    assert feed_turn(Turn(pool(), lambda a, sr: False, pause=True), [np.zeros(BLOCK, np.float32)] * 10) == []


def test_tail_is_quiet_start_at_end_is_true():
    assert tail_is_quiet(audio(3, 2), BLOCK * 5, BLOCK)


def test_tail_is_quiet_soft_tail_below_ten_percent_only():
    peak = np.full(BLOCK, 0.3, np.float32)
    assert tail_is_quiet(np.concatenate([peak, np.full(BLOCK, 0.02, np.float32)]), BLOCK, BLOCK)
    assert not tail_is_quiet(np.concatenate([peak, np.full(BLOCK, 0.04, np.float32)]), BLOCK, BLOCK)


def test_tail_is_quiet_tiny_loudest_is_not_quiet():
    x = np.full(BLOCK * 3, SPEECH_EPS / 2, np.float32)
    assert not tail_is_quiet(x, BLOCK, BLOCK)


def test_tail_is_quiet_unaligned_start():
    x = audio(3, 2)
    assert tail_is_quiet(x, BLOCK * 3 + 100, BLOCK)
    assert not tail_is_quiet(x, BLOCK * 3 - 100, BLOCK)


def test_turn_pause_respects_min_s():
    speech, quiet = np.full(BLOCK, 0.3, np.float32), np.zeros(BLOCK, np.float32)
    assert feed_turn(Turn(pool(), lambda a, sr: False, pause=True), [speech] + [quiet] * 3) == []


def test_interrupt_drops_stale_spec_and_queued_frames():
    asr, calls = counting_asr()

    async def go():
        await collect(asr, SpeechPause(0, audio(6, 2)))
        asr.inbox.put_nowait(TurnEnd(0, audio(6, 5)))
        asr.on_system(Interrupt(1))
        assert asr.inbox.empty()
        return await collect(asr, TurnEnd(1, audio(6, 5)))

    assert asyncio.run(go()) == [Transcript(1, "hello")] and len(calls) == 2 and asr.spec_hits == 0


def test_asr_counts_hits_misses_skipped():
    asr, _ = counting_asr()

    async def go():
        await collect(asr, SpeechPause(0, audio(6, 2)))
        await collect(asr, TurnEnd(0, audio(6, 5)))
        await collect(asr, SpeechPause(1, audio(6, 2)))
        await collect(asr, TurnEnd(1, np.concatenate([audio(6, 2), audio(2, 3)])))
        asr.inbox.put_nowait(TurnEnd(2, audio(6, 5)))
        await collect(asr, SpeechPause(2, audio(6, 2)))

    asyncio.run(go())
    assert (asr.spec_hits, asr.spec_misses, asr.spec_skipped) == (1, 1, 1)


def test_importing_processors_does_not_import_resona_base():
    code = (
        "import sys, resona_live.audio, resona_live.chunker, "
        "resona_live.processors.turn, resona_live.processors.asr, resona_live.processors.llm, "
        "resona_live.processors.tts, resona_live.processors.source, resona_live.processors.speaker; "
        "sys.exit('resona_base' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def scripted_asr(*texts):
    it = iter(texts)
    return ASR(pool(), lambda a, sr, lang: next(it))


def test_asr_interrupt_during_transcription_carries_and_emits_nothing():
    asr = scripted_asr("hello")
    asr.turn = 1

    assert asyncio.run(collect(asr, TurnEnd(0, audio(2, 1)))) == [] and asr.carry == "hello"


def test_asr_carry_prepended_once_then_cleared():
    asr = scripted_asr("hello", "there", "again")
    asr.turn = 1

    async def go():
        await collect(asr, TurnEnd(0, audio(2, 1)))
        return await collect(asr, TurnEnd(1, audio(2, 1))), await collect(asr, TurnEnd(1, audio(2, 1)))

    first, second = asyncio.run(go())
    assert first == [Transcript(1, "hello there")] and second == [Transcript(1, "again")] and asr.carry == ""


def test_asr_empty_transcript_leaves_no_carry_or_stray_space():
    asr = scripted_asr("", "", "hi")
    asr.turn = 1

    async def go():
        stale = await collect(asr, TurnEnd(0, audio(2, 1)))
        return stale, await collect(asr, TurnEnd(1, audio(2, 1))), await collect(asr, TurnEnd(1, audio(2, 1)))

    stale, empty, hi = asyncio.run(go())
    assert stale == [] and empty == [Control(1, "reply_end")] and hi == [Transcript(1, "hi")]


def test_turn_clears_gate_before_turn_end_is_emitted():
    gate = asyncio.Event()
    gate.set()
    seen = []

    async def go():
        turn = Turn(pool(), lambda a, sr: True, gate=gate)
        async for f in turn.process(AudioIn(0, np.full(BLOCK * 5, 0.3, np.float32))):
            seen.append((type(f), gate.is_set()))

    asyncio.run(go())
    assert seen == [(TurnEnd, False)]


def test_turn_without_gate_still_emits_turn_end():
    out = feed_turn(Turn(pool(), lambda a, sr: True), [np.full(BLOCK * 5, 0.3, np.float32)])
    assert [type(f) for f in out] == [TurnEnd]


class ClearCountingEvent(asyncio.Event):
    cleared = 0

    def clear(self):
        self.cleared += 1
        super().clear()


def run_turn_through_chain(text):
    gate = ClearCountingEvent()
    gate.set()
    calls = []

    def gen(messages):
        calls.append(messages)
        yield "Fine, thanks for asking today."

    spk = SimSpeaker(gate)
    pipe = Pipeline(
        Turn(pool(), lambda a, sr: True, gate=gate),
        ASR(pool(), lambda a, sr, lang: text),
        LLM(pool(), gen, chunk=False),
        TTS(pool(), None, fn=fake_synth),
        spk,
    )

    async def feed():
        await pipe.put(AudioIn(0, np.full(16000, 0.3, np.float32)))

    async def reopened():
        await wait_for(lambda: gate.cleared and gate.is_set())

    run(pipe, feed, reopened, timeout=3)
    return calls, spk


def test_empty_asr_reopens_gate_without_llm_call():
    calls, spk = run_turn_through_chain("  ")
    assert calls == [] and spk._reply_turn is None


def test_non_empty_turn_still_replies_and_reopens_gate():
    calls, spk = run_turn_through_chain("hello")
    assert calls == [[{"role": "user", "content": "hello"}]] and len(spk.replies) == 1


def test_turn_fallback_ends_turn_after_quiet_when_model_says_unfinished():
    from resona_live.frames import MIC_SR
    from resona_live.processors.turn import FALLBACK_S, MAX_S

    speech, quiet = np.full(BLOCK, 0.3, np.float32), np.zeros(BLOCK, np.float32)
    n_quiet = int(FALLBACK_S * MIC_SR / BLOCK) + 1
    turn = Turn(pool(), lambda a, sr: False)
    out = feed_turn(turn, [speech] * 6 + [quiet] * (n_quiet + 5))
    assert [type(f) for f in out] == [TurnEnd]
    assert len(out[0].samples) <= (6 + n_quiet) * BLOCK < MAX_S * MIC_SR


def test_turn_fallback_not_before_quiet_limit():
    speech, quiet = np.full(BLOCK, 0.3, np.float32), np.zeros(BLOCK, np.float32)
    assert feed_turn(Turn(pool(), lambda a, sr: False), [speech] * 6 + [quiet] * 8) == []


def test_trim_silence_cuts_both_ends_keeps_interior_pause_and_pad():
    from resona_live.processors.tts import KEEP_HEAD, KEEP_TAIL, trim_silence

    sound = np.full(1000, 0.5, dtype=np.float32)
    clip = np.concatenate([np.zeros(24_000, np.float32), sound, np.zeros(5000, np.float32), sound, np.zeros(3 * 24_000, np.float32)])
    out = trim_silence(clip)
    assert len(out) == KEEP_HEAD + 1000 + 5000 + 1000 + KEEP_TAIL
    assert np.array_equal(out[KEEP_HEAD : KEEP_HEAD + 1000], sound)


def test_trim_silence_short_pads_and_all_silent_unchanged():
    from resona_live.processors.tts import trim_silence

    quiet = np.zeros(100, np.float32)
    assert trim_silence(quiet) is quiet
    clip = np.concatenate([np.zeros(10, np.float32), np.full(10, 0.5, np.float32), np.zeros(100, np.float32)])
    assert len(trim_silence(clip)) == 120


def test_llm_strips_cut_off_marker_the_model_echoes():
    def gen(messages):
        yield "Sure (cut off) thing."
        yield "(cut off)"
        yield "Done."

    llm = LLM(pool(), gen, chunk=False)
    out = asyncio.run(collect(llm, Transcript(0, "hi")))
    assert [f.text for f in out if isinstance(f, LLMText)] == ["Sure thing.", "Done."]
    assert llm.messages[-1]["content"] == "Sure thing. Done."


def asr_calls(texts, retry_prompt="p", n=8000):
    calls = []

    def fn(samples, sr, language, initial_prompt=None):
        calls.append(initial_prompt)
        return texts[initial_prompt is not None]

    asr = ASR(pool(), fn, retry_prompt=retry_prompt)
    out = asyncio.run(collect(asr, TurnEnd(0, np.ones(n, np.float32))))
    return calls, [f.text for f in out if isinstance(f, Transcript)]


def test_asr_short_clip_with_speech_is_retried_with_prompt_and_uses_it():
    calls, texts = asr_calls(["so", "stop"])
    assert calls == [None, "p"] and texts == ["stop"]


def test_asr_retry_empty_keeps_first_text():
    assert asr_calls(["so", ""])[1] == ["so"]


def test_asr_no_speech_is_not_retried_and_stays_empty():
    calls, texts = asr_calls(["", "no no no"])
    assert calls == [None] and texts == []


def test_asr_long_clip_and_missing_prompt_are_not_retried():
    assert asr_calls(["hello there", "x"], n=3 * 16000)[0] == [None]
    assert asr_calls(["so", "stop"], retry_prompt=None)[0] == [None]


def test_asr_hinglish_uses_swift_when_present(tmp_path, monkeypatch):
    from resona_live.processors import asr as asrmod

    monkeypatch.setattr(asrmod, "HINGLISH_DIR", tmp_path)
    monkeypatch.setitem(asrmod.HINGLISH_SWIFT, "model", str(tmp_path))
    calls = []

    def fn(samples, sr, language=None, initial_prompt=None, model=None, decode=None):
        calls.append((language, initial_prompt, model, decode))
        return "bhai ek kahani suna do"

    asr = ASR(ThreadPoolExecutor(1), fn)
    asr.hinglish = True
    assert asyncio.run(asr._transcribe(np.zeros(MIC_SR, dtype=np.float32))) == "bhai ek kahani suna do"
    assert calls == [("en", None, str(tmp_path), asrmod.HINGLISH_SWIFT["decode"])]


def test_asr_hinglish_uses_small_when_swift_missing(tmp_path, monkeypatch):
    from resona_live.processors import asr as asrmod

    monkeypatch.setattr(asrmod, "HINGLISH_DIR", tmp_path / "absent")
    calls = []

    def fn(samples, sr, language=None, initial_prompt=None, model=None, decode=None):
        calls.append((language, initial_prompt, model))
        return "Mujhe ek kahani suna do."

    asr = ASR(ThreadPoolExecutor(1), fn)
    asr.hinglish = True
    asyncio.run(asr._transcribe(np.zeros(MIC_SR, dtype=np.float32)))
    assert calls == [("hi", asrmod.HINGLISH_PROMPT, "small")]


def test_asr_hinglish_falls_back_to_english_on_other_script():
    calls = []

    def fn(samples, sr, language=None, initial_prompt=None, model=None, decode=None):
        calls.append((language, model))
        return "ॐ" if model else "Bye."

    asr = ASR(ThreadPoolExecutor(1), fn)
    asr.hinglish = True
    assert asyncio.run(asr._transcribe(np.zeros(MIC_SR, dtype=np.float32))) == "Bye."
    assert calls[1] == (None, None)


def test_asr_hinglish_falls_back_on_punctuation_only():
    def fn(samples, sr, language=None, initial_prompt=None, model=None, decode=None):
        return "। ।" if model else "Okay."

    asr = ASR(ThreadPoolExecutor(1), fn)
    asr.hinglish = True
    assert asyncio.run(asr._transcribe(np.zeros(MIC_SR, dtype=np.float32))) == "Okay."
