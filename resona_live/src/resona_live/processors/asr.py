import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor

from resona_live.frames import MIC_SR, Control, SpeechPause, Transcript, TurnEnd
from resona_live.pipeline import Processor
from resona_live.processors.source import BLOCK
from resona_live.processors.turn import tail_is_quiet


SHORT_S = 2.0
RETRY_PROMPT = "Stop. Wait. Hold on. No."


def _default_fn():
    from resona_base import transcribe

    return transcribe


class ASR(Processor):
    def __init__(self, pool: ThreadPoolExecutor, fn=None, language: str | None = None, maxsize: int = 2,
                 early: bool = False, retry_prompt: str | None = None):
        super().__init__(maxsize)
        self.pool = pool
        self.fn = fn or _default_fn()
        self.language = language
        self.early = early
        self.retry_prompt = retry_prompt
        self.carry = ""
        self.spec: tuple[int, int, str] | None = None
        self.spec_hits = self.spec_misses = self.spec_skipped = 0

    async def _transcribe(self, samples) -> str:
        loop = asyncio.get_running_loop()
        text = (await loop.run_in_executor(self.pool, functools.partial(self.fn, samples, MIC_SR, self.language))).strip()
        # measured: a lone "stop" is misheard about half the time ("so", "go"); a command-word prompt fixes most, but it
        # invents words on noise, so it only re-runs short clips the plain pass already found speech in
        if text and self.retry_prompt and len(samples) < SHORT_S * MIC_SR:
            call = functools.partial(self.fn, samples, MIC_SR, self.language, initial_prompt=self.retry_prompt)
            text = (await loop.run_in_executor(self.pool, call)).strip() or text
        return text

    async def process(self, frame):
        if self.spec and self.spec[0] != frame.turn:
            self.spec = None
        if isinstance(frame, SpeechPause):
            if not self.early:
                return
            if self.inbox.empty():
                self.spec = (frame.turn, len(frame.samples), await self._transcribe(frame.samples))
            else:
                self.spec_skipped += 1
            return
        if not isinstance(frame, TurnEnd):
            return
        spec, self.spec = self.spec, None
        if spec and tail_is_quiet(frame.samples, spec[1], BLOCK):
            self.spec_hits += 1
            text = spec[2]
        else:
            self.spec_misses += bool(spec)
            text = await self._transcribe(frame.samples)
        text = f"{self.carry} {text}".strip()
        if self.turn > frame.turn:
            self.carry = text
            return
        self.carry = ""
        yield Transcript(frame.turn, text) if text else Control(frame.turn, "reply_end")
