import asyncio
import threading
import time
from collections import deque

import numpy as np

from resona_live.frames import TTS_SR, Control, TTSAudio
from resona_live.pipeline import Processor

FADE = 240
MIN_GAP = 480
BLOCK = 1024


def fade(samples: np.ndarray) -> np.ndarray:
    out = np.array(samples, dtype=np.float32)  # (N,) copy, float32; frames are frozen
    n = min(FADE, len(out) // 2)
    if n:
        ramp = (0.5 * (1 - np.cos(np.pi * np.arange(n) / n))).astype(np.float32)  # (n,) float64 -> (n,) float32
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
    return out


class _SpeakerBase(Processor):
    def __init__(self, gate: asyncio.Event, start_delay_ms: float = 0, maxsize: int = 8):
        super().__init__(maxsize)
        self.gate = gate
        self.start_delay = start_delay_ms / 1000
        self.replies: list[dict] = []
        self._reset_reply()

    def _reset_reply(self) -> None:
        self.gaps: list[int] = []
        self.underflows = 0
        self.first_audio: float | None = None
        self.first_callback: float | None = None

    def _add_gap(self, samples: int) -> None:
        if samples > MIN_GAP:
            self.gaps.append(samples)

    def _finish_reply(self) -> None:
        self.replies.append(
            {
                "gaps_ms": [g * 1000 / TTS_SR for g in self.gaps],
                "n_gaps": len(self.gaps),
                "underflows": self.underflows,
                "first_audio": self.first_audio,
                "first_callback": self.first_callback,
            }
        )
        self._reset_reply()


class Speaker(_SpeakerBase):
    def __init__(self, gate: asyncio.Event, device=None, **kw):
        super().__init__(gate, **kw)
        self.device = device
        self.stream = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.queue: deque[list] = deque()
        self.lock = threading.Lock()
        self._started = False
        self._ready_at = 0.0
        self._gap_run = 0
        self._pending_end = False

    async def run(self) -> None:
        import sounddevice as sd

        self.stream = sd.OutputStream(
            samplerate=TTS_SR, channels=1, dtype="float32", blocksize=BLOCK,
            device=self.device, callback=self._callback,
        )
        with self.stream:
            await super().run()

    async def process(self, frame):
        self.loop = asyncio.get_running_loop()
        if isinstance(frame, TTSAudio):
            data = fade(frame.samples)
            with self.lock:
                self.queue.append([data, 0])
                if not self._started:
                    self._started = True
                    self._ready_at = time.perf_counter() + self.start_delay
        elif isinstance(frame, Control) and frame.name == "reply_end":
            with self.lock:
                self._pending_end = True
        return
        yield

    def _callback(self, outdata, frames, time_info, status) -> None:
        now = time.perf_counter()
        out = np.zeros(frames, dtype=np.float32)
        drained = False
        with self.lock:
            if status.output_underflow:
                self.underflows += 1
            filled = 0
            if self._started and now >= self._ready_at:
                while filled < frames and self.queue:
                    item = self.queue[0]
                    data, pos = item
                    k = min(frames - filled, len(data) - pos)
                    out[filled : filled + k] = data[pos : pos + k]
                    filled += k
                    item[1] = pos + k
                    if item[1] >= len(data):
                        self.queue.popleft()
                if filled:
                    if self.first_callback is None:
                        self.first_callback = now
                        self.first_audio = now + (time_info.outputBufferDacTime - time_info.currentTime)
                    self._add_gap(self._gap_run)
                    self._gap_run = 0
                if self.first_callback is not None:
                    self._gap_run += frames - filled
            if self._pending_end and not self.queue:
                self._pending_end = False
                self._started = False
                self._gap_run = 0
                self._finish_reply()
                drained = True
        outdata[:, 0] = out  # outdata (frames, 1); column 0 is (frames,)
        if drained and self.loop is not None:
            delay = (self.stream.latency if self.stream is not None else 0) + 0.15
            self.loop.call_soon_threadsafe(self.loop.call_later, delay, self.gate.set)


class SimSpeaker(_SpeakerBase):
    def __init__(self, gate: asyncio.Event, clock=time.perf_counter, **kw):
        super().__init__(gate, **kw)
        self.clock = clock
        self._play_end: float | None = None

    async def process(self, frame):
        if isinstance(frame, TTSAudio):
            data = fade(frame.samples)
            now = self.clock()
            if self._play_end is None:
                start = now + self.start_delay
                self.first_audio = self.first_callback = start
            else:
                self._add_gap(round(max(0.0, now - self._play_end) * TTS_SR))
                start = max(now, self._play_end)
            self._play_end = start + len(data) / TTS_SR
        elif isinstance(frame, Control) and frame.name == "reply_end":
            if self._play_end is not None:
                await asyncio.sleep(max(0.0, self._play_end - self.clock()))
            self._play_end = None
            self._finish_reply()
            self.gate.set()
        return
        yield
