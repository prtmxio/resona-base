import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from resona_live.frames import MIC_SR, AudioIn, TurnEnd
from resona_live.pipeline import Processor

MIN_S = 1.0
MAX_S = 20.0


def _default_fn():
    from resona_base import is_turn_complete

    return is_turn_complete


class Turn(Processor):
    def __init__(self, pool: ThreadPoolExecutor, fn=None, maxsize: int = 8):
        super().__init__(maxsize)
        self.pool = pool
        self.fn = fn or _default_fn()
        self.buf: list[np.ndarray] = []
        self.n = 0
        self.current = -1
        self.done = -1

    async def process(self, frame):
        if not isinstance(frame, AudioIn) or frame.turn == self.done:
            return
        if frame.turn != self.current:
            self.current, self.buf, self.n = frame.turn, [], 0
        self.buf.append(frame.samples)
        self.n += len(frame.samples)
        if self.n < MIN_S * MIC_SR:
            return
        audio = np.concatenate(self.buf)  # [(n_i,)] -> (N,)
        if self.n >= MAX_S * MIC_SR or await asyncio.get_running_loop().run_in_executor(
            self.pool, self.fn, audio, MIC_SR
        ):
            self.done = frame.turn
            self.buf, self.n = [], 0
            yield TurnEnd(frame.turn, audio)
