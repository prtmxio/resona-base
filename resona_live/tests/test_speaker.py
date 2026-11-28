import asyncio
from types import SimpleNamespace

import numpy as np

from resona_live.frames import TTS_SR, Control, TTSAudio
from resona_live.processors.speaker import BLOCK, SimSpeaker, Speaker, fade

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
