import asyncio
import functools
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from resona_live.frames import MIC_SR, Control, SpeechPause, Transcript, TurnEnd
from resona_live.pipeline import Processor
from resona_live.processors.source import BLOCK
from resona_live.processors.turn import tail_is_quiet


SHORT_S = 2.0
RETRY_PROMPT = "Stop. Wait. Hold on. No."
HINGLISH_DIR = Path(os.environ.get("RESONA_HINGLISH_ASR_PATH") or Path(__file__).parents[4] / "resona_base/models/asr_ct2/hinglish-Swift")
# measured on 20 clips read by the user: a Hindi-to-romanized-Hinglish checkpoint (Oriserve Swift, converted to int8)
# WER 0.48 at 0.37 s per clip vs 0.68 at ~1 s for whisper small + prompt (both on the user's voice, indicative only).
# Without guards it looped on a quiet clip, hence no_repeat_ngram_size and max_new_tokens.
HINGLISH_SWIFT = dict(model=str(HINGLISH_DIR), language="en", decode=dict(temperature=0.0, no_repeat_ngram_size=3, max_new_tokens=60))
HINGLISH_PROMPT = "Arre yaar, aaj ka din kaisa tha? Haan, main theek hoon, tum batao kya chal raha hai? Mujhe ek kahani suna do."
# fallback when the converted checkpoint is missing: small forced to Hindi was mostly closer than base+English but sometimes
# answered in another script or only punctuation
HINGLISH_SMALL = dict(model="small", language="hi", initial_prompt=HINGLISH_PROMPT, decode=dict(temperature=0.0))


def hinglish_call(fn, samples):
    kw = dict(HINGLISH_SWIFT if HINGLISH_DIR.is_dir() else HINGLISH_SMALL)
    return fn(samples, MIC_SR, kw.pop("language"), **kw)


def unusable(text: str) -> bool:
    # non-empty text with other-script letters, or with no Latin letter at all (a lone danda)
    return bool(text) and (any(c.isalpha() and ord(c) > 0x24F for c in text) or not any(c.isascii() and c.isalpha() for c in text))


def _default_fn():
    from resona_base import transcribe

    return transcribe


class ASR(Processor):
    def __init__(self, pool: ThreadPoolExecutor, fn=None, language: str | None = None, maxsize: int = 2,
                 early: bool = False, retry_prompt: str | None = None):
        super().__init__(maxsize)
        self.pool = pool
        self.default_fn = fn is None
        self.fn = fn or _default_fn()
        self.language = language
        self.early = early
        self.retry_prompt = retry_prompt
        self.hinglish = False
        self.carry = ""
        self.spec: tuple[int, int, str] | None = None
        self.spec_hits = self.spec_misses = self.spec_skipped = 0

    async def _transcribe(self, samples) -> str:
        loop = asyncio.get_running_loop()
        if self.hinglish:
            text = (await loop.run_in_executor(self.pool, hinglish_call, self.fn, samples)).strip()
            if not unusable(text):
                return text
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
