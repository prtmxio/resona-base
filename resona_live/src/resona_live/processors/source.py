import asyncio

import numpy as np

from resona_live.frames import MIC_SR, AudioIn
from resona_live.pipeline import Processor

BLOCK = 3200
TAIL_S = 1.5


class ClipSource(Processor):
    def __init__(self, gate: asyncio.Event, speed: float = 1.0, maxsize: int = 4):
        super().__init__(maxsize)
        self.gate = gate
        self.speed = speed
        self.played = False

    async def play(self, clip: np.ndarray) -> None:
        # callers must serialise play(); if Turn never completes the gate stays closed and the next play() waits
        await self.gate.wait()
        self.gate.clear()
        if self.played:
            self.turn += 1
        self.played = True
        padded = np.concatenate([clip, np.zeros(int(TAIL_S * MIC_SR), dtype=np.float32)])  # (N,) + (T,) -> (N+T,)
        for i in range(0, len(padded), BLOCK):
            await self.push(AudioIn(self.turn, padded[i : i + BLOCK]))
            await asyncio.sleep(BLOCK / MIC_SR / self.speed)
