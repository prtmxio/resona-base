import asyncio
import contextlib
import math
import threading
import time
from collections import deque

import numpy as np

from resona_live.frames import TTS_SR, Control, Interrupt, TTSAudio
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


class OutputLevel:
    def __init__(self, tail_s: float = 0.3, maxlen: int = 64):
        self.tail_s = tail_s
        self.blocks: deque[tuple[float, float, float]] = deque(maxlen=maxlen)
        self.end = -math.inf
        self.lock = threading.Lock()

    def add(self, t0: float, t1: float, rms: float) -> None:
        with self.lock:
            self.blocks.append((t0, t1, rms))
            self.end = t1

    def ref(self, t0: float, t1: float) -> float:
        with self.lock:
            return max((r for b0, b1, r in self.blocks if b1 > t0 and b0 < t1), default=0.0)

    def speaking(self, t: float) -> bool:
        return t < self.end + self.tail_s

    def cut(self, t: float) -> None:
        with self.lock:
            while self.blocks and self.blocks[-1][0] >= t:
                self.blocks.pop()
            self.end = min(self.end, t)


class _SpeakerBase(Processor):
    def __init__(self, gate: asyncio.Event, start_delay_ms: float = 0, maxsize: int = 8):
        super().__init__(maxsize)
        self.gate = gate
        self.start_delay = start_delay_ms / 1000
        self.replies: list[dict] = []
        self.report = None  # set to Pipeline.broadcast; heard reports go through loop.call_soon
        self.cut_dac: float | None = None
        self.level = OutputLevel()
        self._reply_turn: int | None = None
        self._reset_reply()

    def _reset_reply(self) -> None:
        self.gaps: list[int] = []
        self.underflows = 0
        self.first_audio: float | None = None
        self.first_callback: float | None = None

    def _add_gap(self, samples: int) -> None:
        if samples > MIN_GAP:
            self.gaps.append(samples)

    def _begin_reply(self, turn: int) -> None:
        if self._reply_turn is None:
            self._reply_turn = turn
            self.cut_dac = None

    def _report_heard(self, turn: int, reply_turn: int, heard: int) -> None:
        if self.report is not None:
            asyncio.get_running_loop().call_soon(self.report, Control(turn, "heard", (reply_turn, heard)))

    def _finish_reply(self, interrupted: bool = False) -> None:
        self.replies.append(
            {
                "interrupted": interrupted,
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
        self._cut = False
        self._heard = 0

    def on_system(self, frame) -> None:
        super().on_system(frame)
        if isinstance(frame, Interrupt):
            with self.lock:
                reply_turn, self._reply_turn = self._reply_turn, None
                if reply_turn is None:
                    return
                self._cut = True
                heard = self._heard
            self._report_heard(frame.turn, reply_turn, heard)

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
                self._begin_reply(frame.turn)
                self.queue.append([data, 0])
                if not self._started:
                    self._started = True
                    self._ready_at = time.perf_counter() + self.start_delay
        elif isinstance(frame, Control) and frame.name == "sentence_end":
            with self.lock:
                self._begin_reply(frame.turn)
                # value is (turn, n) with n the cumulative count of sentences ended so far
                if self.queue:
                    self.queue.append([None, frame.value])
                else:
                    self._heard = frame.value[1]
        elif isinstance(frame, Control) and frame.name == "reply_end":
            with self.lock:
                self._pending_end = True
        return
        yield

    def _apply_cut(self, out: np.ndarray, frames: int, now: float, time_info) -> None:
        self._cut = False
        n = 0
        head = next((i for i in self.queue if i[0] is not None), None)
        if head is not None and self._started and now >= self._ready_at:
            n = min(FADE, frames, len(head[0]) - head[1])
            ramp = (0.5 * (1 + np.cos(np.pi * np.arange(n) / n))).astype(np.float32)  # (n,) float64 -> (n,) float32, 1 -> 0
            out[:n] = head[0][head[1] : head[1] + n] * ramp  # (n,) * (n,) -> (n,) into out[:n]
        self.cut_dac = now + (time_info.outputBufferDacTime - time_info.currentTime) + n / TTS_SR
        self.queue.clear()
        self._started = False
        self._pending_end = False
        self._gap_run = 0
        self._heard = 0
        self._finish_reply(interrupted=True)

    def _callback(self, outdata, frames, time_info, status) -> None:
        now = time.perf_counter()
        out = np.zeros(frames, dtype=np.float32)
        drained = False
        ack = None
        with self.lock:
            if status.output_underflow:
                self.underflows += 1
            filled = 0
            if self._cut:
                self._apply_cut(out, frames, now, time_info)
            playing = self._started and now >= self._ready_at
            while filled < frames and self.queue:
                item = self.queue[0]
                data, pos = item
                if data is None:
                    self._heard = pos[1]
                    self.queue.popleft()
                    continue
                if not playing:
                    break
                k = min(frames - filled, len(data) - pos)
                out[filled : filled + k] = data[pos : pos + k]
                filled += k
                item[1] = pos + k
                if item[1] >= len(data):
                    self.queue.popleft()
            if playing:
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
                if self._reply_turn is not None:
                    ack = Control(self.turn, "heard", (self._reply_turn, self._heard))
                self._heard = 0
                self._reply_turn = None
                self._finish_reply()
                drained = True
        if out.any():
            dac = now + (time_info.outputBufferDacTime - time_info.currentTime)
            self.level.add(dac, dac + frames / TTS_SR, float(np.sqrt(np.mean(out**2))))
        outdata[:, 0] = out  # outdata (frames, 1); column 0 is (frames,)
        if drained and self.loop is not None:
            delay = (self.stream.latency if self.stream is not None else 0) + 0.15
            self.loop.call_soon_threadsafe(self.loop.call_later, delay, self.gate.set)
            if ack is not None and self.report is not None:
                self.loop.call_soon_threadsafe(self.report, ack)


class SimSpeaker(_SpeakerBase):
    def __init__(self, gate: asyncio.Event, clock=time.perf_counter, **kw):
        super().__init__(gate, **kw)
        # the sim records a whole queued reply at once, so the ring must hold all of it
        self.level = OutputLevel(maxlen=4096)
        self.clock = clock
        self._play_end: float | None = None
        self._markers: list[tuple[float, tuple]] = []
        self._wake = asyncio.Event()

    def on_system(self, frame) -> None:
        super().on_system(frame)
        if isinstance(frame, Interrupt):
            reply_turn, self._reply_turn = self._reply_turn, None
            if reply_turn is None:
                return
            now = self.clock()
            heard = max((v[1] for t, v in self._markers if t <= now), default=0)
            self.cut_dac = now
            self.level.cut(now)
            self._finish_reply(interrupted=True)
            self._play_end = None
            self._markers.clear()
            self._wake.set()
            self._report_heard(frame.turn, reply_turn, heard)

    async def process(self, frame):
        if isinstance(frame, TTSAudio):
            data = fade(frame.samples)
            now = self.clock()
            self._begin_reply(frame.turn)
            if self._play_end is None:
                start = now + self.start_delay
                self.first_audio = self.first_callback = start
            else:
                self._add_gap(round(max(0.0, now - self._play_end) * TTS_SR))
                start = max(now, self._play_end)
            self._play_end = start + len(data) / TTS_SR
            for i in range(0, len(data), BLOCK):
                block = data[i : i + BLOCK]
                if block.any():
                    self.level.add(start + i / TTS_SR, start + (i + len(block)) / TTS_SR, float(np.sqrt(np.mean(block**2))))
        elif isinstance(frame, Control) and frame.name == "sentence_end":
            self._begin_reply(frame.turn)
            self._markers.append((self.clock() if self._play_end is None else self._play_end, frame.value))
        elif isinstance(frame, Control) and frame.name == "reply_end":
            self._wake.clear()
            if self._play_end is not None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), max(0.0, self._play_end - self.clock()))
            if self.turn > frame.turn:
                return
            reply_turn, self._reply_turn = self._reply_turn, None
            heard = max((v[1] for _, v in self._markers), default=0)
            self._play_end = None
            self._markers.clear()
            self._finish_reply()
            self.gate.set()
            if reply_turn is not None:
                self._report_heard(self.turn, reply_turn, heard)
        return
        yield
