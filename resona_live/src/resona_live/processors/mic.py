import asyncio
import sys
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
END_GAP_FRAMES = 12  # 300 ms
CHECKPOINTS = (8000, 12000, 16000)  # samples of voiced audio at which the burst is scored: 0.5, 0.75 and 1.0 s


class MicSource(Processor):
    def __init__(self, gate: asyncio.Event, device=None, maxsize: int = 4, level: OutputLevel | None = None,
                 echo_k: float | None = None, half_duplex: bool = False, smooth: bool = False,
                 speaking_min_frames: int = MIN_FRAMES, ref_window_s: float = ECHO_WINDOW_S, vad=None,
                 vad_idle: float = 0.5, vad_speaking: float = 0.8, speech_rms: float = SPEECH_RMS, voice=None,
                 verify_idle: float = 0.57, verify_speaking: float = 0.60):
        super().__init__(maxsize)
        self.level, self.echo_k, self.half_duplex, self.ref_window_s = level, echo_k, half_duplex, ref_window_s
        self.smooth, self.speaking_min_frames = smooth, speaking_min_frames
        self.vad, self.vad_idle, self.vad_speaking, self.speech_rms = vad, vad_idle, vad_speaking, speech_rms
        self.thr, self.thr_p, self.need, self.speaking = speech_rms, vad_idle, MIN_FRAMES, False
        self.voice, self.verify_idle, self.verify_speaking = voice, verify_idle, verify_speaking
        self.hold: list[np.ndarray] | None = None  # frames kept while a burst is checked against the enrolled voice
        self.hold_voiced: list[np.ndarray] = []
        self.rejected = False
        self.voice_failed = False
        self.checked = self.hold_gap = self.reject_quiet = 0
        self.checks: list[tuple[float, bool]] = []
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
                self.hold, self.hold_voiced, self.rejected = None, [], False
                continue
            fired = self._voiced(block, adc)
            if self.hold is not None:
                await self._verify(block, fired, floor)
            elif self.rejected:
                # a rejected speaker stays rejected through short pauses; only END_GAP_FRAMES of quiet clears it
                self.reject_quiet = 0 if self._is_speech(block) else self.reject_quiet + 1
                self.rejected = self.reject_quiet < END_GAP_FRAMES
            elif fired:
                if self.voice is None:
                    await self._start(interrupt=floor)
                else:
                    self.hold = list(self.ring)
                    self.hold_voiced = list(self.ring)[-self.need :]
                    self.checked = self.hold_gap = 0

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

    def _is_speech(self, block: np.ndarray) -> bool:
        return rms(block) >= self.thr and (self.vad is None or self.vad.prob >= self.thr_p)

    async def _verify(self, block: np.ndarray, fired: bool, floor: bool) -> None:
        self.hold.append(block)
        # a pause inside a sentence must not end the burst: only END_GAP_FRAMES without speech does
        speech = self._is_speech(block)
        if speech:
            self.hold_voiced.append(block)
        self.hold_gap = 0 if speech else self.hold_gap + 1
        ended = self.hold_gap >= END_GAP_FRAMES
        voiced = np.concatenate(self.hold_voiced) if self.hold_voiced else np.zeros(0, np.float32)  # k x (400,) -> (k * 400,)
        due = len(voiced) >= CHECKPOINTS[min(self.checked, len(CHECKPOINTS) - 1)]
        enough = len(voiced) >= CHECKPOINTS[-1]
        if not (due or ended):
            return
        self.checked += 1
        thr = self.verify_speaking if self.speaking else self.verify_idle
        try:
            score = self.voice.score(voiced)
        except Exception as e:
            # a failing voice model must not kill the mic loop or lock the user out: fail open and say so once
            if not self.voice_failed:
                print(f"warning: voice check failed ({type(e).__name__}); letting speech through", file=sys.stderr, flush=True)
            self.voice_failed, score = True, 1.0
        if score >= thr:
            hold, self.hold, self.hold_voiced = self.hold, None, []
            self.checks.append((score, True))
            await self._start(interrupt=floor, preroll=np.concatenate(hold))  # all held frames -> (n * 400,)
        elif enough or ended:
            self.checks.append((score, False))
            self.hold, self.hold_voiced, self.rejected, self.reject_quiet = None, [], fired, 0

    async def _start(self, interrupt: bool, preroll: np.ndarray | None = None) -> None:
        self.turn += 1
        if interrupt:
            self.broadcast(Interrupt(self.turn))
            self.gate.set()
        self.fires.append((self.onset, time.perf_counter(), interrupt))
        self.listening = True
        self.voiced = self.gap = 0
        if preroll is None:
            preroll = np.concatenate(list(self.ring)[-max(PREROLL, self.need + 10) :])  # up to max(20, need + 10) x (400,) -> (n * 400,); (8000,) when idle
        await self.push(AudioIn(self.turn, preroll))
