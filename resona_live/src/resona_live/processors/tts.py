import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from resona_live.frames import TTS_SR, Control, LLMText, TTSAudio
from resona_live.pipeline import Processor


SILENCE = 0.01
KEEP_TAIL = int(0.2 * TTS_SR)
KEEP_HEAD = int(0.05 * TTS_SR)


def trim_silence(samples: np.ndarray) -> np.ndarray:
    # draws carry seconds of near-silence around the words, heard as dead air between sentences
    loud = np.flatnonzero(np.abs(samples) > SILENCE)  # (N,) -> (K,) indices of audible samples
    if len(loud) == 0:
        return samples
    return samples[max(0, loud[0] - KEEP_HEAD) : loud[-1] + 1 + KEEP_TAIL]


def _default_fn():
    from resona_base import synthesize

    return synthesize


class TTS(Processor):
    def __init__(self, pool: ThreadPoolExecutor, profile, language: str = "en-us", fn=None, maxsize: int = 8):
        super().__init__(maxsize)
        self.pool = pool
        self.profile = profile
        self.language = language
        self.fn = fn or _default_fn()
        self.failures = 0
        self.log = None

    def _render(self, text: str) -> np.ndarray | None:
        arrays = [np.asarray(a, dtype=np.float32) for a in self.fn(text, self.profile, self.language)]
        if not arrays:
            return None
        return trim_silence(np.concatenate(arrays))  # list of (Ni,) float32 -> (sum Ni,) float32

    async def process(self, frame):
        if isinstance(frame, Control):
            yield frame
        elif isinstance(frame, LLMText):
            try:
                samples = await asyncio.get_running_loop().run_in_executor(self.pool, self._render, frame.text)
            except ValueError as e:
                self.failures += 1
                if self.log:
                    self.log(f"tts dropped a sentence ({e}): {frame.text[:60]}")
                return
            if samples is None:
                self.failures += 1
                if self.log:
                    self.log(f"tts dropped a sentence (no audio): {frame.text[:60]}")
                return
            yield TTSAudio(frame.turn, samples)


def load_profile(path):
    from resona_base import VoiceProfile

    return VoiceProfile.load(path)
