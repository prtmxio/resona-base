import asyncio
from concurrent.futures import ThreadPoolExecutor

from resona_live.pipeline import Pipeline
from resona_live.processors.asr import ASR
from resona_live.processors.llm import LLM
from resona_live.processors.mic import MicSource
from resona_live.processors.speaker import Speaker
from resona_live.processors.tts import TTS
from resona_live.processors.turn import Turn


class App:
    def __init__(self, companions, fns=None, device=None, speaker=None, live_mic=True):
        fns = fns or {}
        self.companions, self.active, self.pending = companions, companions[0], None
        self.stop = asyncio.Event()
        self.gate = asyncio.Event()
        self.gate.set()
        pools = {k: ThreadPoolExecutor(max_workers=1) for k in ("turn", "asr", "llm", "tts")}
        self.mic = MicSource(self.gate, device=device)
        self.turn = Turn(pools["turn"], fns.get("turn"), gate=self.gate)
        self.asr = ASR(pools["asr"], fns.get("asr"))
        self.llm = LLM(pools["llm"], fns.get("llm"))
        base = self.llm.fn
        # runs on the loop thread at reply start: persona prepended and history capped on a copy
        self.llm.fn = lambda messages: base(self.active.prompt(messages))
        self.llm.messages = self.active.messages
        self.tts = TTS(pools["tts"], self.active.profile, self.active.language, fn=fns.get("tts"))
        self.spk = (speaker or (lambda g: Speaker(g, device=device)))(self.gate)
        self.pipe = Pipeline(self.mic, self.turn, self.asr, self.llm, self.tts, self.spk)
        self.mic.broadcast = self.spk.report = self.pipe.broadcast
        if not live_mic:
            self.mic.run = self.mic.listen

    def _listing(self) -> str:
        return "\n".join(f"  {i}. {c.name} ({c.language})" for i, c in enumerate(self.companions, 1))

    def command(self, line: str) -> None:
        word = line.strip().lower()
        if word in ("quit", "exit", "q"):
            self.stop.set()
            return
        target = next(
            (c for i, c in enumerate(self.companions, 1) if word in (str(i), c.name.lower())), None
        )
        if target is None:
            print(self._listing(), flush=True)
        elif target is self.active:
            self.pending = None
        else:
            self.pending = target
            if not self._idle():
                print(f"-> switching to {target.name} after this reply", flush=True)

    def _idle(self) -> bool:
        return self.gate.is_set() and not self.mic.listening

    def try_switch(self) -> bool:
        if self.pending is None or not self._idle():
            return False
        c, self.pending = self.pending, None
        self.active = c
        self.tts.profile, self.tts.language = c.profile, c.language
        self.llm.messages = c.messages
        # idle means no live reply; a stray heard report for the old reply_turn must not pop the new list
        self.llm.reply_turn, self.llm.reply, self.llm.unheard = None, [], False
        self.asr.carry = ""
        print(f"-> now talking to {c.name} ({c.language})", flush=True)
        return True

    async def _watch(self) -> None:
        while True:
            self.try_switch()
            await asyncio.sleep(0.05)

    async def run(self) -> None:
        pipe = asyncio.create_task(self.pipe.run())
        watcher = asyncio.create_task(self._watch())
        stopper = asyncio.create_task(self.stop.wait())
        try:
            await asyncio.wait({pipe, watcher, stopper}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (pipe, watcher, stopper):
                t.cancel()
            await asyncio.gather(pipe, watcher, stopper, return_exceptions=True)
        if pipe.done() and not pipe.cancelled() and pipe.exception():
            raise pipe.exception()
