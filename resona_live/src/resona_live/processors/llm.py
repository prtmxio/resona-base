import asyncio
from concurrent.futures import ThreadPoolExecutor

from resona_live import chunker
from resona_live.frames import Control, LLMText, Transcript
from resona_live.pipeline import Processor


def _default_fn():
    from resona_base import generate

    return generate


class LLM(Processor):
    def __init__(
        self,
        pool: ThreadPoolExecutor,
        fn=None,
        chunk: bool = True,
        target_chars: int = 80,
        min_words: int = 6,
        maxsize: int = 2,
    ):
        super().__init__(maxsize)
        self.pool = pool
        self.fn = fn or _default_fn()
        self.chunk = chunk
        self.target_chars = target_chars
        self.min_words = min_words
        self.messages: list[dict] = []

    async def process(self, frame):
        if not isinstance(frame, Transcript):
            return
        loop = asyncio.get_running_loop()
        self.messages.append({"role": "user", "content": frame.text})
        gen = self.fn(self.messages)
        reply = []
        while (s := await loop.run_in_executor(self.pool, next, gen, None)) is not None:
            if self.turn > frame.turn:
                await loop.run_in_executor(self.pool, gen.close)
                return
            reply.append(s)
            pieces = chunker.chunk(s, self.target_chars, self.min_words) if self.chunk else [s]
            for piece in pieces:
                yield LLMText(frame.turn, piece)
        if reply:
            self.messages.append({"role": "assistant", "content": " ".join(reply)})
        yield Control(frame.turn, "reply_end")

