import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from resona_live.frames import MIC_SR, AudioIn, SpeechPause, TurnEnd
from resona_live.pipeline import Processor

MIN_S = 1.0
MAX_S = 20.0
PAUSE_S = 0.4
FALLBACK_S = 2.0
QUIET_RATIO = 0.1
SPEECH_EPS = 1e-4


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples**2)))


def is_quiet(level: float, loudest: float) -> bool:
    return loudest > SPEECH_EPS and level < QUIET_RATIO * loudest


def tail_is_quiet(samples: np.ndarray, start: int, block: int) -> bool:
    levels = [rms(samples[i : i + block]) for i in range(0, len(samples), block)]
    loudest = max(levels)
    return all(is_quiet(rms(samples[i : i + block]), loudest) for i in range(start, len(samples), block))


def _default_fn():
    from resona_base import is_turn_complete

    return is_turn_complete


class Turn(Processor):
    def __init__(self, pool: ThreadPoolExecutor, fn=None, maxsize: int = 8, pause: bool = False,
                 gate: asyncio.Event | None = None):
        super().__init__(maxsize)
        self.gate = gate
        self.pause = pause
        self.pool = pool
        self.fn = fn or _default_fn()
        self.buf: list[np.ndarray] = []
        self.n = 0
        self.current = -1
        self.done = -1
        self.loudest = 0.0
        self.quiet_n = 0
        self.paused = False

    async def process(self, frame):
        if not isinstance(frame, AudioIn) or frame.turn == self.done:
            return
        if frame.turn != self.current:
            self.current, self.buf, self.n = frame.turn, [], 0
            self.loudest, self.quiet_n, self.paused = 0.0, 0, False
        self.buf.append(frame.samples)
        self.n += len(frame.samples)
        level = rms(frame.samples)
        self.loudest = max(self.loudest, level)
        if is_quiet(level, self.loudest):
            self.quiet_n += len(frame.samples)
        else:
            self.quiet_n, self.paused = 0, False
        if self.n < MIN_S * MIC_SR:
            return
        audio = np.concatenate(self.buf)  # [(n_i,)] -> (N,)
        if self.pause and not self.paused and self.quiet_n >= PAUSE_S * MIC_SR:
            self.paused = True
            yield SpeechPause(frame.turn, audio)
        if self.n >= MAX_S * MIC_SR or self.quiet_n >= FALLBACK_S * MIC_SR or await asyncio.get_running_loop().run_in_executor(
            self.pool, self.fn, audio, MIC_SR
        ):
            self.done = frame.turn
            self.buf, self.n = [], 0
            self.loudest, self.quiet_n, self.paused = 0.0, 0, False
            if self.gate is not None:
                self.gate.clear()
            yield TurnEnd(frame.turn, audio)
