import asyncio
import time
from types import SimpleNamespace

import numpy as np

from resona_live.frames import TTS_SR, Control, Interrupt, TTSAudio
from resona_live.processors.speaker import BLOCK, FADE, SimSpeaker, Speaker, fade

STATUS = SimpleNamespace(output_underflow=False)
TIME = SimpleNamespace(outputBufferDacTime=1.0, currentTime=0.99)


def tone(ms: float, value: float = 0.5) -> np.ndarray:
    return np.full(int(TTS_SR * ms / 1000), value, dtype=np.float32)


def cb(sp: Speaker, n: int = 1, status=STATUS) -> np.ndarray:
    outs = []
    for _ in range(n):
        out = np.zeros((BLOCK, 1), dtype=np.float32)
        sp._callback(out, BLOCK, TIME, status)
        outs.append(out[:, 0].copy())
    return np.concatenate(outs)


def feed(sp, *frames):
    async def go():
        for f in frames:
            async for _ in sp.process(f):
                pass

    asyncio.run(go())


def test_fade_ramp():
    out = fade(np.ones(2400, dtype=np.float32))
    assert out[0] == 0 and out[-1] == 0
    assert out[240:-240].min() == 1.0
    assert np.all(np.diff(out[:240]) > 0)


def test_fade_short_chunk():
    assert len(fade(np.ones(100, dtype=np.float32))) == 100
    assert fade(np.ones(1, dtype=np.float32))[0] == 1.0
    assert len(fade(np.ones(0, dtype=np.float32))) == 0


def test_input_not_mutated():
    x = np.ones(2400, dtype=np.float32)
    frame = TTSAudio(0, x)
    feed(Speaker(asyncio.Event()), frame)
    assert np.all(x == 1.0)


def test_zero_fill_and_first_sample():
    sp = Speaker(asyncio.Event())
    assert not cb(sp).any()
    feed(sp, TTSAudio(0, tone(100)))
    out = cb(sp, 4)
    n = int(TTS_SR * 0.1)
    assert out[0] == 0 and out[n - 1] == 0
    assert out[n // 2] == 0.5
    assert not out[n:].any()
    assert sp.first_callback is not None
    assert abs(sp.first_audio - sp.first_callback - 0.01) < 1e-6


def test_gap_300ms():
    sp = Speaker(asyncio.Event())
    feed(sp, TTSAudio(0, tone(300)))
    cb(sp, 8)
    cb(sp, int(TTS_SR * 0.3 / BLOCK))
    feed(sp, TTSAudio(0, tone(300)))
    cb(sp, 8)
    assert len(sp.gaps) == 1
    # 7200 samples = 7 blocks + 32, so 992 silent in block 8, plus 7 silent blocks
    assert abs(sp.gaps[0] - (992 + 7 * BLOCK)) <= BLOCK


def test_back_to_back_and_short_gap_ignored():
    sp = Speaker(asyncio.Event())
    chunk = np.full(8 * BLOCK - 300, 0.5, dtype=np.float32)  # 300 zero samples (12.5 ms) after it
    feed(sp, TTSAudio(0, chunk))
    cb(sp, 8)
    feed(sp, TTSAudio(0, chunk))
    cb(sp, 8)
    assert sp.gaps == []


def test_underflow_status_counted_separately():
    sp = Speaker(asyncio.Event())
    cb(sp, status=SimpleNamespace(output_underflow=True))
    assert sp.underflows == 1 and sp.gaps == []


def test_gate_after_reply_end_and_drain():
    async def go():
        gate = asyncio.Event()
        sp = Speaker(gate)
        sp.loop = asyncio.get_running_loop()
        sp.stream = SimpleNamespace(latency=0.1)
        async for _ in sp.process(TTSAudio(0, tone(100))):
            pass
        async for _ in sp.process(Control(0, "reply_end")):
            pass
        cb(sp, 1)
        await asyncio.sleep(0.05)
        assert not gate.is_set()
        cb(sp, 4)
        await asyncio.sleep(0.2)
        assert not gate.is_set()
        await asyncio.sleep(0.1)
        assert gate.is_set()
        assert len(sp.replies) == 1 and sp.replies[0]["n_gaps"] == 0

    asyncio.run(go())


def test_sim_gap_and_gate():
    now = [0.0]

    async def go():
        gate = asyncio.Event()
        sp = SimSpeaker(gate, clock=lambda: now[0])
        for t, f in ((0.0, TTSAudio(0, tone(300))), (0.6, TTSAudio(0, tone(300))), (0.9, Control(0, "reply_end"))):
            now[0] = t
            async for _ in sp.process(f):
                pass
        now[0] = 10
        assert gate.is_set()
        r = sp.replies[0]
        assert r["n_gaps"] == 1 and abs(r["gaps_ms"][0] - 300) < 1
        assert r["first_audio"] == 0.0

    asyncio.run(go())


def cut_speaker(reports):
    sp = Speaker(asyncio.Event())
    sp.report = reports.append
    return sp


def interrupt(sp, turn=1):
    async def go():
        sp.on_system(Interrupt(turn))
        await asyncio.sleep(0)

    asyncio.run(go())


def test_cut_fades_then_zeros_and_clears():
    sp = cut_speaker([])
    feed(sp, TTSAudio(0, np.ones(4800, dtype=np.float32)))
    cb(sp)
    interrupt(sp)
    t0 = time.perf_counter()
    out = cb(sp)
    t1 = time.perf_counter()
    assert len(sp.queue) == 0 and not sp._started
    assert np.all(np.diff(out[:FADE]) <= 0) and out[0] > 0.9 and abs(out[FADE - 1]) < 1e-3
    assert not out[FADE:].any()
    assert t0 + 0.01 + FADE / TTS_SR <= sp.cut_dac <= t1 + 0.01 + FADE / TTS_SR
    assert sp.replies[0]["interrupted"]
    assert not cb(sp).any()


def test_cut_without_reply_not_recorded():
    reports = []
    sp = cut_speaker(reports)
    interrupt(sp)
    assert not cb(sp).any() and sp.replies == []
    assert reports == [] and sp.cut_dac is None


def test_heard_after_sentence_one_and_half_of_two():
    reports = []
    sp = cut_speaker(reports)
    feed(sp, TTSAudio(0, tone(100)), Control(0, "sentence_end", (0, 1)), TTSAudio(0, tone(100)), Control(0, "sentence_end", (0, 2)))
    cb(sp, 3)
    interrupt(sp)
    assert reports == [Control(1, "heard", (0, 1))]


def test_marker_on_empty_queue_counts_immediately():
    reports = []
    sp = cut_speaker(reports)
    feed(sp, Control(0, "sentence_end", (0, 1)))
    interrupt(sp)
    assert reports[0].value == (0, 1)


def test_markers_only_reply_drains():
    async def go():
        gate = asyncio.Event()
        sp = Speaker(gate)
        sp.loop = asyncio.get_running_loop()
        sp.queue.append([None, (0, 1)])
        async for _ in sp.process(Control(0, "reply_end")):
            pass
        cb(sp)
        assert not sp.queue and len(sp.replies) == 1
        await asyncio.sleep(0.2)
        assert gate.is_set()

    asyncio.run(go())


def test_interrupt_does_not_set_gate():
    async def go():
        gate = asyncio.Event()
        sp = Speaker(gate)
        sp.loop = asyncio.get_running_loop()
        sp.stream = SimpleNamespace(latency=0.0)
        for f in (TTSAudio(0, tone(100)), Control(0, "reply_end")):
            async for _ in sp.process(f):
                pass
        sp.on_system(Interrupt(1))
        cb(sp, 2)
        await asyncio.sleep(0.3)
        assert not gate.is_set()

    asyncio.run(go())


def test_sim_interrupt_wakes_and_reports_heard():
    now = [0.0]
    reports = []

    async def go():
        gate = asyncio.Event()
        sp = SimSpeaker(gate, clock=lambda: now[0])
        sp.report = reports.append
        for t, f in (
            (0.0, TTSAudio(0, tone(1000))),
            (0.0, Control(0, "sentence_end", (0, 1))),
            (0.0, TTSAudio(0, tone(1000))),
            (0.0, Control(0, "sentence_end", (0, 2))),
        ):
            now[0] = t
            async for _ in sp.process(f):
                pass
        waiter = asyncio.create_task(anext(sp.process(Control(0, "reply_end")), None))
        await asyncio.sleep(0)
        now[0] = 1.5
        sp.on_system(Interrupt(1))
        await asyncio.wait_for(waiter, 0.5)
        await asyncio.sleep(0)
        assert not gate.is_set()
        assert reports == [Control(1, "heard", (0, 1))]
        assert sp.replies[0]["interrupted"] and sp.cut_dac == 1.5

    asyncio.run(go())


def test_cut_during_start_delay_plays_nothing():
    reports = []
    sp = Speaker(asyncio.Event(), start_delay_ms=10_000)
    sp.report = reports.append
    feed(sp, TTSAudio(0, tone(100)))
    interrupt(sp)
    assert not cb(sp).any()
    assert sp.replies[0]["interrupted"] and not sp.queue
    assert reports == [Control(1, "heard", (0, 0))]


def test_cut_with_short_head():
    sp = cut_speaker([])
    feed(sp, TTSAudio(0, np.ones(100, dtype=np.float32)))
    interrupt(sp)
    out = cb(sp)
    assert out[:100].max() > 0 and not out[100:].any()


def test_cut_with_marker_at_head():
    reports = []
    sp = cut_speaker(reports)
    feed(sp, TTSAudio(0, np.full(BLOCK, 0.5, dtype=np.float32)), Control(0, "sentence_end", (0, 1)), TTSAudio(0, tone(100)))
    cb(sp)
    assert sp.queue[0][0] is None
    interrupt(sp)
    out = cb(sp)
    assert out[:FADE].max() > 0 and not sp.queue
    assert reports == [Control(1, "heard", (0, 0))]


def test_cut_after_drain_before_reply_end():
    reports = []
    sp = cut_speaker(reports)
    feed(sp, TTSAudio(0, tone(10)), Control(0, "sentence_end", (0, 1)))
    cb(sp, 2)
    assert not sp.queue
    interrupt(sp)
    assert not cb(sp).any()
    assert reports == [Control(1, "heard", (0, 1))] and sp.replies[0]["interrupted"]


def test_double_interrupt_reports_once():
    reports = []
    sp = cut_speaker(reports)
    feed(sp, TTSAudio(0, tone(100)), Control(0, "sentence_end", (0, 1)))
    interrupt(sp, 1)
    cb(sp)
    interrupt(sp, 2)
    cb(sp)
    assert reports == [Control(1, "heard", (0, 0))] and len(sp.replies) == 1


def test_sim_no_reply_no_report():
    reports = []

    async def go():
        sp = SimSpeaker(asyncio.Event())
        sp.report = reports.append
        sp.on_system(Interrupt(1))
        sp.on_system(Interrupt(2))
        await asyncio.sleep(0)

    asyncio.run(go())
    assert reports == []


def test_drain_reports_total_heard():
    async def go():
        reports = []
        sp = Speaker(asyncio.Event())
        sp.report = reports.append
        sp.loop = asyncio.get_running_loop()
        sp.stream = SimpleNamespace(latency=0.0)
        sp.turn = 2
        for f in (
            TTSAudio(0, tone(20)), Control(0, "sentence_end", (0, 1)),
            TTSAudio(0, tone(20)), Control(0, "sentence_end", (0, 2)), Control(0, "reply_end"),
        ):
            async for _ in sp.process(f):
                pass
        cb(sp, 3)
        await asyncio.sleep(0)
        assert reports == [Control(2, "heard", (0, 2))]
        cb(sp)
        await asyncio.sleep(0)
        assert len(reports) == 1

    asyncio.run(go())


def test_drain_without_report_sends_nothing():
    async def go():
        sp = Speaker(asyncio.Event())
        sp.loop = asyncio.get_running_loop()
        sp.stream = SimpleNamespace(latency=0.0)
        for f in (TTSAudio(0, tone(20)), Control(0, "reply_end")):
            async for _ in sp.process(f):
                pass
        cb(sp, 2)
        await asyncio.sleep(0)
        assert len(sp.replies) == 1

    asyncio.run(go())


def test_sim_drain_reports_total_heard_and_none_without_report():
    now = [0.0]

    async def run_reply(report):
        sp = SimSpeaker(asyncio.Event(), clock=lambda: now[0])
        sp.report = report
        for t, f in (
            (0.0, TTSAudio(0, tone(100))), (0.0, Control(0, "sentence_end", (0, 1))),
            (0.0, TTSAudio(0, tone(100))), (0.0, Control(0, "sentence_end", (0, 2))),
        ):
            now[0] = t
            async for _ in sp.process(f):
                pass
        now[0] = 0.5
        async for _ in sp.process(Control(0, "reply_end")):
            pass
        await asyncio.sleep(0)
        assert sp.gate.is_set()

    reports = []
    asyncio.run(run_reply(reports.append))
    assert reports == [Control(0, "heard", (0, 2))]
    asyncio.run(run_reply(None))
