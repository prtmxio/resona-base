import asyncio
import os
import sys

import numpy as np

from resona_live.audio import select_audio_device
from resona_live.frames import TTS_SR, Control, TTSAudio
from resona_live.processors.speaker import Speaker


def tone(freq: float, seconds: float) -> np.ndarray:
    t = np.arange(int(TTS_SR * seconds)) / TTS_SR
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


async def main() -> None:
    gate = asyncio.Event()
    speaker = Speaker(gate, device=select_audio_device())
    task = asyncio.create_task(speaker.run())
    await speaker.inbox.put(TTSAudio(0, tone(440, 0.3)))
    await asyncio.sleep(0.6)
    await speaker.inbox.put(TTSAudio(0, tone(660, 0.3)))
    await speaker.inbox.put(Control(0, "reply_end"))
    await asyncio.wait_for(gate.wait(), 5)
    task.cancel()
    print(speaker.replies[0])


asyncio.run(main())
sys.stdout.flush()
os._exit(0)
