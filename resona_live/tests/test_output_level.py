import asyncio
from types import SimpleNamespace

import numpy as np

from resona_live.frames import TTS_SR, Control, Interrupt, TTSAudio
from resona_live.processors.speaker import BLOCK, OutputLevel, SimSpeaker, Speaker

STATUS = SimpleNamespace(output_underflow=False)


def callback(sp, now_dac: float) -> None:
    out = np.zeros((BLOCK, 1), dtype=np.float32)
    sp._callback(out, BLOCK, SimpleNamespace(outputBufferDacTime=now_dac, currentTime=0.0), STATUS)


def test_ref_is_max_of_overlapping_blocks():
    lv = OutputLevel()
    lv.add(1.0, 1.1, 0.2)
    lv.add(1.1, 1.2, 0.5)
    lv.add(1.2, 1.3, 0.1)
    assert lv.ref(1.05, 1.15) == 0.5
    assert lv.ref(1.25, 1.4) == 0.1
    assert lv.ref(1.1, 1.1001) == 0.5
    assert lv.ref(0.0, 1.0) == 0.0
    assert lv.ref(1.3, 2.0) == 0.0


def test_speaking_covers_tail_after_last_block():
    lv = OutputLevel(tail_s=0.3)
    assert not lv.speaking(0.0)
    lv.add(1.0, 1.1, 0.2)
    assert lv.speaking(1.05) and lv.speaking(1.39) and not lv.speaking(1.41)
    lv.add(2.0, 2.1, 0.2)
    assert lv.speaking(2.39) and not lv.speaking(2.41)


def test_ring_keeps_last_64_blocks():
    lv = OutputLevel()
    for i in range(100):
        lv.add(i, i + 1, float(i))
    assert len(lv.blocks) == 64 and lv.blocks[0][2] == 36.0


def test_cut_drops_future_blocks_and_ends_speech():
    lv = OutputLevel()
    lv.add(1.0, 1.1, 0.2)
    lv.add(1.1, 1.2, 0.3)
    lv.add(1.2, 1.3, 0.4)
    lv.cut(1.15)
    assert lv.ref(1.2, 1.3) == 0.0 and lv.end == 1.15 and lv.ref(1.1, 1.15) == 0.3


def test_speaker_callback_records_audio_blocks_not_silence():
    sp = Speaker(asyncio.Event())
    sp.queue.append([np.full(BLOCK * 2, 0.5, dtype=np.float32), 0])
    sp._started = True
    for i in range(4):
        callback(sp, 10.0 + i)
    levels = [r for _, _, r in sp.level.blocks]
    assert 1 <= len(levels) <= 3 and all(r > 0 for r in levels)
    b0, b1, _ = sp.level.blocks[0]
    assert abs((b1 - b0) - BLOCK / TTS_SR) < 1e-9
    assert sp.level.end == sp.level.blocks[-1][1]


def test_speaker_records_cut_fade_block():
    sp = Speaker(asyncio.Event())
    sp._started = True
    sp.queue.append([np.full(BLOCK * 4, 0.5, dtype=np.float32), 0])
    sp._reply_turn = 1
    callback(sp, 10.0)
    n = len(sp.level.blocks)
    sp._cut = True
    callback(sp, 11.0)
    assert len(sp.level.blocks) == n + 1 and sp.level.blocks[-1][2] > 0
    callback(sp, 12.0)
    assert len(sp.level.blocks) == n + 1


def test_sim_speaker_feeds_level_and_cut_ends_speech():
    now = [100.0]
    sp = SimSpeaker(asyncio.Event(), clock=lambda: now[0])

    async def go():
        for f in (TTSAudio(1, np.full(TTS_SR, 0.3, dtype=np.float32)), Control(1, "sentence_end", (1, 1))):
            async for _ in sp.process(f):
                pass

    asyncio.run(go())
    assert sp.level.speaking(100.5) and abs(sp.level.ref(100.4, 100.5) - 0.3) < 0.05
    assert sp.level.end > 100.9
    now[0] = 100.4
    sp.on_system(Interrupt(2))
    assert sp.level.end == 100.4 and sp.level.ref(100.5, 100.9) == 0.0


def test_sim_speaker_keeps_every_block_of_a_6s_reply():
    sp = SimSpeaker(asyncio.Event(), clock=lambda: 100.0)
    reply = np.concatenate([np.full(TTS_SR * 3, 0.1, dtype=np.float32), np.full(TTS_SR * 3, 0.5, dtype=np.float32)])

    async def go():
        async for _ in sp.process(TTSAudio(1, reply)):
            pass

    asyncio.run(go())
    assert len(sp.level.blocks) > 64
    assert abs(sp.level.ref(100.5, 100.6) - 0.1) < 0.02 and abs(sp.level.ref(105.5, 105.6) - 0.5) < 0.02
