import asyncio

import numpy as np

from resona_live.frames import AudioIn, Interrupt
from resona_live.processors.mic import FRAME, MicSource

LOUD = 0.3 * np.ones(FRAME, dtype=np.float32)
QUIET = np.zeros(FRAME, dtype=np.float32)


def drive(blocks, gate_set=True, **kw):
    events = []
    gate = asyncio.Event()
    if gate_set:
        gate.set()
    src = MicSource(gate, **kw)
    src.broadcast = events.append

    async def push(frame):
        events.append(frame)

    src.push = push

    async def main():
        task = asyncio.create_task(src.listen())
        for i, b in enumerate(blocks):
            src.frames.put_nowait((b, float(i)))
        while not src.frames.empty():
            await asyncio.sleep(0.001)
        await asyncio.sleep(0.01)
        task.cancel()

    asyncio.run(main())
    return src, events


def test_silence_pushes_nothing():
    src, events = drive([QUIET] * 50)
    assert events == [] and src.fires == []


def test_tone_fires_with_preroll():
    rng = np.random.default_rng(0)
    blocks = [(0.001 * rng.standard_normal(FRAME)).astype(np.float32) for _ in range(12)] + [LOUD] * 10
    src, events = drive(blocks)
    assert len(events) == 1 and isinstance(events[0], AudioIn)
    assert events[0].samples.shape == (8000,)
    assert np.array_equal(events[0].samples, np.concatenate(blocks[-20:]))
    assert events[0].turn == 1


def test_short_burst_does_not_fire():
    src, events = drive([QUIET] * 5 + [LOUD] * 9 + [QUIET] * 5)
    assert events == []


def test_two_frame_dip_still_fires():
    src, events = drive([LOUD] * 5 + [QUIET] * 2 + [LOUD] * 5)
    assert len(events) == 1


def test_three_frame_dip_resets():
    src, events = drive([LOUD] * 5 + [QUIET] * 3 + [LOUD] * 5)
    assert events == []


def test_cough_bursts_do_not_fire():
    src, events = drive([LOUD] * 6 + [QUIET] * 4 + [LOUD] * 6)
    assert events == []


def test_floor_broadcasts_interrupt_before_audio_and_sets_gate():
    src, events = drive([QUIET] * 5 + [LOUD] * 10, gate_set=False)
    assert isinstance(events[0], Interrupt) and events[0].turn == 1
    assert isinstance(events[1], AudioIn) and events[1].turn == 1
    assert len(events) == 2
    assert src.gate.is_set() and src.turn == 1
    assert src.fires[0][2] is True


def test_idle_fire_has_no_interrupt():
    src, events = drive([LOUD] * 10)
    assert [type(e) for e in events] == [AudioIn]
    assert src.fires[0][2] is False


def test_blocks_after_fire_are_3200_of_new_turn():
    src, events = drive([QUIET] * 10 + [LOUD] * 10 + [LOUD] * 16 + [LOUD] * 3, gate_set=False)
    audio = events[1:]
    assert [e.samples.shape for e in audio] == [(8000,), (3200,), (3200,)]
    assert all(e.turn == 1 for e in audio)


def test_floor_without_speech_pushes_nothing():
    src, events = drive([QUIET] * 30, gate_set=False)
    assert events == [] and src.turn == 0


def test_fire_log_onset_before_fire():
    src, _ = drive([QUIET] * 3 + [LOUD] * 10)
    onset, t_fire, interrupt = src.fires[0]
    assert onset == 3.0 and onset <= t_fire and interrupt is False


def listen_session(script):
    pushed = []

    async def main():
        gate = asyncio.Event()
        src = MicSource(gate)
        src.broadcast = lambda f: None

        async def push(frame):
            pushed.append(frame)

        src.push = push
        task = asyncio.create_task(src.listen())
        for step in script:
            if step is None:
                gate.clear()
            elif step is True:
                gate.set()
            else:
                for b in step:
                    src.frames.put_nowait((b, 0.0))
            await asyncio.sleep(0.01)
        task.cancel()
        return src

    return asyncio.run(main()), pushed


def test_listening_ends_when_gate_clears():
    src, pushed = listen_session([True, [LOUD] * 18])
    assert src.listening and len(pushed) == 2
    src, pushed = listen_session([True, [LOUD] * 18, None, [QUIET], [LOUD] * 8])
    assert not src.listening and len(pushed) == 2


def test_floor_fires_again_after_gate_is_recleared():
    src, pushed = listen_session([[LOUD] * 10, None, [QUIET], [LOUD] * 10])
    assert [f[2] for f in src.fires] == [True, True] and src.turn == 2
    assert [p.turn for p in pushed if isinstance(p, AudioIn)] == [1, 2]
    assert src.gate.is_set()


class FixedVad:
    def __init__(self, prob):
        self.prob = prob

    def push(self, block):
        return self.prob


def test_loud_non_speech_does_not_fire_with_vad():
    src, events = drive([LOUD] * 30, vad=FixedVad(0.1))
    assert events == []


def test_loud_speech_fires_with_vad():
    src, events = drive([LOUD] * 12, vad=FixedVad(0.9))
    assert len(events) == 1 and isinstance(events[0], AudioIn)


def test_quiet_speech_still_fails_the_loudness_floor():
    src, events = drive([0.002 * np.ones(FRAME, dtype=np.float32)] * 30, vad=FixedVad(0.99))
    assert events == []


def test_speaking_uses_the_stricter_vad_threshold():
    src = MicSource(asyncio.Event(), vad=FixedVad(0.6), vad_idle=0.5, vad_speaking=0.8)
    assert src.thr_p == 0.5
    src.level = type("L", (), {"speaking": lambda self, adc: True, "ref": lambda self, a, b: 0.0})()
    src._echo_state(0.0)
    assert src.thr_p == 0.8


class Voice:
    def __init__(self, *scores):
        self.scores, self.calls = list(scores), []

    def score(self, audio):
        self.calls.append(len(audio))
        return self.scores.pop(0) if len(self.scores) > 1 else self.scores[0]


def test_matching_voice_is_accepted_at_the_first_checkpoint_with_all_held_audio():
    voice = Voice(0.9)
    src, events = drive([QUIET] * 5 + [LOUD] * 30 + [QUIET] * 14, vad=FixedVad(0.9), voice=voice)
    audio = [e for e in events if isinstance(e, AudioIn)]
    assert voice.calls[0] >= 8000 and src.checks == [(0.9, True)]
    assert len(audio) >= 1 and audio[0].turn == 1
    assert audio[0].samples.shape[0] >= 20 * FRAME  # the held frames, not just the 20-frame pre-roll


def test_other_voice_is_rejected_and_does_not_refire_while_the_burst_continues():
    voice = Voice(0.1)
    src, events = drive([LOUD] * 80, vad=FixedVad(0.9), voice=voice)
    assert events == [] and src.fires == [] and src.checks == [(0.1, False)] and len(voice.calls) == 3


def test_next_burst_after_a_rejected_one_is_checked_again():
    voice = Voice(0.1, 0.1, 0.1, 0.9)
    src, events = drive([LOUD] * 45 + [QUIET] * 14 + [LOUD] * 45 + [QUIET] * 14, vad=FixedVad(0.9), voice=voice)
    assert [ok for _, ok in src.checks] == [False, True]
    assert any(isinstance(e, AudioIn) for e in events)


def test_short_burst_is_scored_when_it_ends():
    ok, _ = drive([LOUD] * 13 + [QUIET] * 14, vad=FixedVad(0.9), voice=Voice(0.9))
    no, ev = drive([LOUD] * 13 + [QUIET] * 14, vad=FixedVad(0.9), voice=Voice(0.1))
    assert ok.checks == [(0.9, True)] and no.checks == [(0.1, False)] and ev == []


def test_stricter_voice_threshold_while_the_assistant_speaks():
    level = type("L", (), {"speaking": lambda self, adc: True, "ref": lambda self, a, b: 0.0})()
    src, _ = drive([LOUD] * 40, vad=FixedVad(0.99), voice=Voice(0.60), level=level, verify_idle=0.58, verify_speaking=0.62)
    assert src.checks and not any(ok for _, ok in src.checks)
    src, _ = drive([LOUD] * 40, vad=FixedVad(0.99), voice=Voice(0.60), verify_idle=0.58, verify_speaking=0.62)
    assert src.checks[0] == (0.60, True)


def test_rejected_burst_stays_rejected_through_a_short_pause():
    voice = Voice(0.1)
    # 45 loud frames get rejected; a 6-frame pause (shorter than END_GAP_FRAMES) must not start a new hold
    src, events = drive([LOUD] * 45 + [QUIET] * 6 + [LOUD] * 45, vad=FixedVad(0.9), voice=voice)
    assert events == [] and src.checks == [(0.1, False)] and len(voice.calls) == 3


def test_half_duplex_playback_drops_a_hold_in_progress():
    level = type("L", (), {"speaking": lambda self, adc: adc >= 20, "ref": lambda self, a, b: 0.0})()
    src, events = drive([LOUD] * 40, vad=FixedVad(0.99), voice=Voice(0.1), level=level, half_duplex=True)
    assert src.hold is None and src.hold_voiced == [] and events == []


def test_a_failing_voice_model_lets_speech_through(capsys):
    class Broken:
        def score(self, audio):
            raise RuntimeError("boom")

    src, events = drive([LOUD] * 30 + [QUIET] * 14, vad=FixedVad(0.9), voice=Broken())
    assert any(isinstance(e, AudioIn) for e in events)
    assert "voice check failed" in capsys.readouterr().err


def test_echo_adapted_thresholds_apply_inside_the_hold():
    src = MicSource(asyncio.Event(), vad=FixedVad(0.7), voice=Voice(0.9), vad_speaking=0.8)
    src.hold, src.hold_voiced, src.thr_p = [LOUD], [], 0.8
    asyncio.run(src._verify(LOUD, True, False))
    assert src.hold_voiced == [] and src.hold_gap == 1  # prob 0.7 < thr_p 0.8: the frame is not speech
    src.thr_p = 0.5
    asyncio.run(src._verify(LOUD, True, False))
    assert len(src.hold_voiced) == 1 and src.hold_gap == 0
