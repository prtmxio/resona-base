import asyncio

import numpy as np

from resona_live.frames import AudioIn, Interrupt
from resona_live.processors.mic import FRAME, MicSource
from resona_live.processors.speaker import OutputLevel

DT = 0.025


def const(value: float, n: int) -> list[np.ndarray]:
    return [np.full(FRAME, value, dtype=np.float32)] * n


def drive(blocks, level=None, gate_set=True, t0=0.0, **kw):
    events = []
    gate = asyncio.Event()
    if gate_set:
        gate.set()
    src = MicSource(gate, level=level, **kw)
    src.broadcast = events.append

    async def push(frame):
        events.append(frame)

    src.push = push

    async def main():
        task = asyncio.create_task(src.listen())
        for i, b in enumerate(blocks):
            src.frames.put_nowait((b, t0 + i * DT))
        while not src.frames.empty():
            await asyncio.sleep(0.001)
        await asyncio.sleep(0.01)
        task.cancel()

    asyncio.run(main())
    return src, events


def playing(until: float, rms: float = 0.2) -> OutputLevel:
    level = OutputLevel()
    level.add(0.0, until, rms)
    return level


def test_echo_below_reference_does_not_fire_but_baseline_does():
    echo = const(0.1, 40)
    _, events = drive(echo, gate_set=False)
    assert any(isinstance(e, Interrupt) for e in events)
    src, events = drive(echo, level=playing(10.0), gate_set=False, echo_k=1.0)
    assert events == [] and src.fires == []


def test_loud_user_over_echo_fires():
    src, events = drive(const(0.1, 10) + const(0.3, 12), level=playing(10.0), gate_set=False, echo_k=1.0)
    assert [type(e) for e in events] == [Interrupt, AudioIn]
    assert src.fires[0][2] is True


def test_echo_tail_after_gate_reopens_does_not_fire():
    echo = const(0.1, 45)
    _, events = drive(echo)
    assert any(isinstance(e, AudioIn) for e in events)
    src, events = drive(echo, level=playing(1.0), echo_k=1.0)
    assert events == [] and src.speaking


def test_speaking_ends_and_normal_threshold_returns():
    src, events = drive(const(0.1, 30), level=playing(0.1), echo_k=1.0)
    assert isinstance(events[0], AudioIn) and not src.speaking and src.thr == 0.01


def test_default_echo_k_leaves_threshold_alone():
    src, events = drive(const(0.1, 40), level=playing(10.0), gate_set=False)
    assert isinstance(events[0], Interrupt) and src.thr == 0.01


def test_onset_frames_counted_while_speaking_survive_the_end_of_speech():
    src, events = drive(const(0.1, 10), level=playing(0.1), echo_k=1.0, t0=0.25)
    assert isinstance(events[0], AudioIn) and not src.speaking


def test_half_duplex_covers_the_tail_after_the_reply_ends():
    level = playing(1.0, 0.2)
    _, events = drive(const(0.3, 12), level=level, t0=1.0, half_duplex=True)
    assert events == []
    _, events = drive(const(0.3, 12), level=level, t0=1.35, half_duplex=True)
    assert [type(e) for e in events] == [AudioIn]


def test_ref_window_widens_the_reference():
    level = OutputLevel()
    level.add(0.0, 0.1, 0.2)
    wide, _ = drive(const(0.1, 1), level=level, t0=0.22, echo_k=1.0, ref_window_s=0.15)
    narrow, _ = drive(const(0.1, 1), level=level, t0=0.22, echo_k=1.0, ref_window_s=0.05)
    assert wide.thr == 0.2 and narrow.thr == 0.01


def test_half_duplex_blocks_while_speaking_but_not_during_think():
    src, events = drive(const(0.3, 40), level=playing(10.0, 0.0), gate_set=False, half_duplex=True)
    assert events == []
    level = OutputLevel()
    level.add(0.0, 0.1, 0.2)
    src, events = drive(const(0.3, 12), level=level, gate_set=False, half_duplex=True, t0=5.0)
    assert isinstance(events[0], Interrupt) and not src.speaking


def test_speaking_min_frames_needs_20_while_speaking():
    level = playing(10.0, 0.001)
    kw = dict(level=level, gate_set=False, speaking_min_frames=20)
    assert drive(const(0.3, 19) + const(0.0, 5), **kw)[1] == []
    src, events = drive(const(0.0, 15) + const(0.3, 20), **kw)
    assert [type(e) for e in events] == [Interrupt, AudioIn]
    assert len(events[1].samples) == 30 * FRAME
    assert [type(e) for e in drive(const(0.3, 10), level=level, gate_set=False)[1]] == [Interrupt, AudioIn]


def test_smoothing_delays_onset_while_speaking():
    level = playing(10.0, 0.1)
    kw = dict(level=level, gate_set=False, echo_k=1.0)
    burst = const(0.0, 4) + const(0.3, 10)
    assert [type(e) for e in drive(burst, **kw)[1]] == [Interrupt, AudioIn]
    assert drive(burst, smooth=True, **kw)[1] == []
    assert len(drive(burst + const(0.3, 2), smooth=True, **kw)[1]) == 2


def test_idle_path_is_identical_with_and_without_level():
    rng = np.random.default_rng(1)
    blocks = [(0.003 * rng.standard_normal(FRAME)).astype(np.float32) for _ in range(15)] + const(0.2, 14)
    blocks += [(0.003 * rng.standard_normal(FRAME)).astype(np.float32) for _ in range(10)] + const(0.2, 11)
    base_src, base = drive(blocks, gate_set=False)
    src, got = drive(blocks, level=OutputLevel(), gate_set=False, echo_k=3.0, smooth=True, speaking_min_frames=20)
    assert [type(e) for e in base] == [type(e) for e in got] and len(base) >= 2
    for a, b in zip(base, got):
        assert a.turn == b.turn
        if isinstance(a, AudioIn):
            assert np.array_equal(a.samples, b.samples)
    assert [f[2] for f in src.fires] == [f[2] for f in base_src.fires]
