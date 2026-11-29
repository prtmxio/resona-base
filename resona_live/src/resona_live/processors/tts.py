import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from resona_live.frames import Control, LLMText, TTSAudio
from resona_live.pipeline import Processor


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

    def _render(self, text: str) -> np.ndarray | None:
        arrays = [np.asarray(a, dtype=np.float32) for a in self.fn(text, self.profile, self.language)]
        if not arrays:
            return None
        return np.concatenate(arrays)  # list of (Ni,) float32 -> (sum Ni,) float32

    async def process(self, frame):
        if isinstance(frame, Control):
            yield frame
        elif isinstance(frame, LLMText):
            try:
                samples = await asyncio.get_running_loop().run_in_executor(self.pool, self._render, frame.text)
            except ValueError:
                self.failures += 1
                return
            if samples is None:
                self.failures += 1
                return
            yield TTSAudio(frame.turn, samples)


def load_profile(path):
    from resona_base import VoiceProfile

    return VoiceProfile.load(path)
