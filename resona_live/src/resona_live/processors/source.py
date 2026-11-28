import asyncio

import numpy as np

from resona_live.frames import MIC_SR, AudioIn
from resona_live.pipeline import Processor
from resona_live.processors.turn import MAX_S

BLOCK = 3200
TAIL_S = 1.5


class ClipSource(Processor):
    def __init__(self, gate: asyncio.Event, speed: float = 1.0, maxsize: int = 4):
        super().__init__(maxsize)
        self.gate = gate
        self.speed = speed
        self.played = False

    async def play(self, clip: np.ndarray, until: asyncio.Event | None = None) -> None:
        # callers must serialise play(); if Turn never completes the gate stays closed and the next play() waits
        await self.gate.wait()
        self.gate.clear()
        if self.played:
            self.turn += 1
        self.played = True
        padded = np.concatenate([clip, np.zeros(int(TAIL_S * MIC_SR), dtype=np.float32)])  # (N,) + (T,) -> (N+T,)
        for i in range(0, len(padded), BLOCK):
            await self._feed(padded[i : i + BLOCK])
        # like a live mic (and resona_base's harness): keep feeding silence until the caller sees TurnEnd,
        # up to Turn's MAX_S cap, so a clip Smart Turn scores as unfinished still ends its turn
        fed = len(padded)
        while until is not None and not until.is_set() and fed < MAX_S * MIC_SR:
            await self._feed(np.zeros(BLOCK, dtype=np.float32))
            fed += BLOCK

    async def _feed(self, block: np.ndarray) -> None:
        await self.push(AudioIn(self.turn, block))
        await asyncio.sleep(BLOCK / MIC_SR / self.speed)
