import asyncio
import time
from collections import deque

import numpy as np

from resona_live.audio import select_audio_device
from resona_live.frames import MIC_SR, AudioIn, Interrupt
from resona_live.pipeline import Processor
from resona_live.processors.source import BLOCK
from resona_live.processors.speaker import OutputLevel
from resona_live.processors.turn import rms

FRAME = 400
MIN_FRAMES = 10
HANG = 2
PREROLL = 20
SPEECH_RMS = 0.01
ECHO_WINDOW_S = 0.15
SMOOTH = 0.2


class MicSource(Processor):
    def __init__(self, gate: asyncio.Event, device=None, maxsize: int = 4, level: OutputLevel | None = None,
                 echo_k: float | None = None, half_duplex: bool = False, smooth: bool = False,
                 speaking_min_frames: int = MIN_FRAMES, ref_window_s: float = ECHO_WINDOW_S, vad=None,
                 vad_idle: float = 0.5, vad_speaking: float = 0.8, speech_rms: float = SPEECH_RMS):
        super().__init__(maxsize)
        self.level, self.echo_k, self.half_duplex, self.ref_window_s = level, echo_k, half_duplex, ref_window_s
        self.smooth, self.speaking_min_frames = smooth, speaking_min_frames
        self.vad, self.vad_idle, self.vad_speaking, self.speech_rms = vad, vad_idle, vad_speaking, speech_rms
        self.thr, self.thr_p, self.need, self.speaking = speech_rms, vad_idle, MIN_FRAMES, False
        self.prev_x = self.prev_r = None
        self.gate = gate
        self.device = device
        self.broadcast = None  # set to Pipeline.broadcast
        self.frames: asyncio.Queue = asyncio.Queue()
        self.ring: deque[np.ndarray] = deque(maxlen=max(PREROLL, speaking_min_frames + 10))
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
            if self.vad is not None:
                self.vad.push(block)
            if self.level is not None:
                self._echo_state(adc)
            floor = not self.gate.is_set()
            if self.listening and not floor:
                self.acc.append(block)
                if len(self.acc) == BLOCK // FRAME:
                    out, self.acc = np.concatenate(self.acc), []  # 8 x (400,) -> (3200,)
                    await self.push(AudioIn(self.turn, out))
                continue
            self.listening, self.acc = False, []
            if self.speaking and self.half_duplex:
                self.voiced = 0
                continue
            if self._voiced(block, adc):
                await self._start(interrupt=floor)

    def _echo_state(self, adc: float) -> None:
        self.speaking = self.level.speaking(adc)
        if not self.speaking:
            self.thr, self.thr_p, self.need = self.speech_rms, self.vad_idle, MIN_FRAMES
            self.prev_x = self.prev_r = None
            return
        r = self.level.ref(adc - self.ref_window_s, adc + FRAME / MIC_SR)
        if self.smooth:
            r = r if self.prev_r is None else SMOOTH * r + (1 - SMOOTH) * self.prev_r
            self.prev_r = r
        # without a calibrated echo_k the threshold stays SPEECH_RMS and only the tail guard and half-duplex act
        self.thr = self.speech_rms if self.echo_k is None else max(self.speech_rms, self.echo_k * r)
        self.thr_p = self.vad_speaking
        self.need = self.speaking_min_frames

    def _voiced(self, block: np.ndarray, adc: float) -> bool:
        x = rms(block)
        if self.smooth and self.speaking:
            x = x if self.prev_x is None else SMOOTH * x + (1 - SMOOTH) * self.prev_x
            self.prev_x = x
        # the loudness floor stays: Silero ignores level, so a quiet talker across the room would otherwise count
        if x >= self.thr and (self.vad is None or self.vad.prob >= self.thr_p):
            if self.voiced == 0:
                self.onset = adc
            self.voiced += 1
            self.gap = 0
        else:
            self.gap += 1
            if self.gap > HANG:
                self.voiced = 0
        return self.voiced >= self.need

    async def _start(self, interrupt: bool) -> None:
        self.turn += 1
        if interrupt:
            self.broadcast(Interrupt(self.turn))
            self.gate.set()
        self.fires.append((self.onset, time.perf_counter(), interrupt))
        self.listening = True
        self.voiced = self.gap = 0
        preroll = np.concatenate(list(self.ring)[-max(PREROLL, self.need + 10) :])  # up to max(20, need + 10) x (400,) -> (n * 400,); (8000,) when idle
        await self.push(AudioIn(self.turn, preroll))
