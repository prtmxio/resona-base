import asyncio
import time
from collections import deque

import numpy as np

from resona_live.audio import select_audio_device
from resona_live.frames import MIC_SR, AudioIn, Interrupt
from resona_live.pipeline import Processor
from resona_live.processors.source import BLOCK
from resona_live.processors.turn import rms

FRAME = 400
MIN_FRAMES = 10
HANG = 2
PREROLL = 20
SPEECH_RMS = 0.01


class MicSource(Processor):
    def __init__(self, gate: asyncio.Event, device=None, maxsize: int = 4):
        super().__init__(maxsize)
        self.gate = gate
        self.device = device
        self.broadcast = None  # set to Pipeline.broadcast
        self.frames: asyncio.Queue = asyncio.Queue()
        self.ring: deque[np.ndarray] = deque(maxlen=PREROLL)
        self.acc: list[np.ndarray] = []
        self.listening = False
        self.voiced = 0
        self.gap = 0
        self.onset = 0.0
        self.fires: list[tuple[float, float, bool]] = []
        self.latency = 0.0
        self.overflows = 0

    async def run(self) -> None:
        import sounddevice as sd

        if self.broadcast is None:
            raise RuntimeError("MicSource.broadcast must be set to Pipeline.broadcast before run()")
        loop = asyncio.get_running_loop()

        def callback(indata, n, time_info, status):
            if status.input_overflow:
                self.overflows += 1
            adc = time.perf_counter() - (time_info.currentTime - time_info.inputBufferAdcTime)
            block = indata[:, 0].copy()  # (FRAME, 1) -> (FRAME,)
            loop.call_soon_threadsafe(self.frames.put_nowait, (block, adc))

        device = self.device if self.device is not None else select_audio_device()
        with sd.InputStream(samplerate=MIC_SR, channels=1, dtype="float32", blocksize=FRAME,
                            device=device, callback=callback) as stream:
            self.latency = stream.latency
            await self.listen()

    async def listen(self) -> None:
        while True:
            block, adc = await self.frames.get()
            self.ring.append(block)
            floor = not self.gate.is_set()
            if self.listening and not floor:
                self.acc.append(block)
                if len(self.acc) == BLOCK // FRAME:
                    out, self.acc = np.concatenate(self.acc), []  # 8 x (400,) -> (3200,)
                    await self.push(AudioIn(self.turn, out))
                continue
            self.listening, self.acc = False, []
            if self._voiced(block, adc):
                await self._start(interrupt=floor)

    def _voiced(self, block: np.ndarray, adc: float) -> bool:
        if rms(block) >= SPEECH_RMS:
            if self.voiced == 0:
                self.onset = adc
            self.voiced += 1
            self.gap = 0
        else:
            self.gap += 1
            if self.gap > HANG:
                self.voiced = 0
        return self.voiced >= MIN_FRAMES

    async def _start(self, interrupt: bool) -> None:
        self.turn += 1
        if interrupt:
            self.broadcast(Interrupt(self.turn))
            self.gate.set()
        self.fires.append((self.onset, time.perf_counter(), interrupt))
        self.listening = True
        self.voiced = self.gap = 0
        preroll = np.concatenate(list(self.ring))  # 20 x (400,) -> (8000,)
        await self.push(AudioIn(self.turn, preroll))
