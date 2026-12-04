import asyncio
from concurrent.futures import ThreadPoolExecutor

from resona_live import chunker
from resona_live.frames import Control, Interrupt, LLMText, Transcript
from resona_live.pipeline import Processor


CUT_OFF = " (cut off)"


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
        self.reply_turn: int | None = None
        self.reply: list[str] = []
        self.unheard = False

    def on_system(self, frame) -> None:
        super().on_system(frame)
        if isinstance(frame, Interrupt):
            # no heard report arrived yet: provisionally nothing was heard; a later report restores reply[:n].
            # Needs Speaker.report wired, otherwise unheard never clears and every interrupt pops the reply.
            if self.unheard and self.messages and self.messages[-1]["role"] == "assistant":
                self.messages.pop()
        if isinstance(frame, Control) and frame.name == "heard":
            turn, n = frame.value
            if turn != self.reply_turn:
                return
            self.unheard = False
            if self.messages and self.messages[-1]["role"] == "assistant":
                self.messages.pop()
            # a reply that began playing but was heard 0 sentences stays as a bare marker: merging the next user turn
            # into the previous one made the model keep answering the oldest topic (measured 0/3 vs 3/3)
            text = " ".join(self.reply[:n])
            if n == 0:
                text = CUT_OFF.strip()
            elif n < len(self.reply):
                text += CUT_OFF
            self.messages.append({"role": "assistant", "content": text})

    async def process(self, frame):
        if isinstance(frame, Control):
            yield frame
            return
        if not isinstance(frame, Transcript):
            return
        loop = asyncio.get_running_loop()
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages[-1] = {"role": "user", "content": f"{self.messages[-1]['content']} {frame.text}"}
        else:
            self.messages.append({"role": "user", "content": frame.text})
        self.reply_turn, self.reply, self.unheard = frame.turn, [], True
        gen = self.fn(list(self.messages))
        while self.turn <= frame.turn:
            s = await loop.run_in_executor(self.pool, next, gen, None)
            if s is None or self.turn > frame.turn:
                break
            s = " ".join(s.replace(CUT_OFF.strip(), "").split())
            if not s:
                continue
            self.reply.append(s)
            pieces = chunker.chunk(s, self.target_chars, self.min_words) if self.chunk else [s]
            for piece in pieces:
                yield LLMText(frame.turn, piece)
            yield Control(frame.turn, "sentence_end", (frame.turn, len(self.reply)))
        await loop.run_in_executor(self.pool, gen.close)
        if self.turn > frame.turn:
            return
        if self.reply:
            self.messages.append({"role": "assistant", "content": " ".join(self.reply)})
        yield Control(frame.turn, "reply_end")
