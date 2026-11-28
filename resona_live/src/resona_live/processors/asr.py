import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor

from resona_live.frames import MIC_SR, Control, Transcript, TurnEnd
from resona_live.pipeline import Processor


def _default_fn():
    from resona_base import transcribe

    return transcribe


class ASR(Processor):
    def __init__(self, pool: ThreadPoolExecutor, fn=None, language: str | None = None, maxsize: int = 2):
        super().__init__(maxsize)
        self.pool = pool
        self.fn = fn or _default_fn()
        self.language = language

    async def process(self, frame):
        if not isinstance(frame, TurnEnd):
            return
        call = functools.partial(self.fn, frame.samples, MIC_SR, self.language)
        text = (await asyncio.get_running_loop().run_in_executor(self.pool, call)).strip()
        yield Transcript(frame.turn, text) if text else Control(frame.turn, "reply_end")
