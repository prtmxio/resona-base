from dataclasses import dataclass
from typing import Any

import numpy as np

MIC_SR = 16_000
TTS_SR = 24_000


@dataclass(frozen=True, slots=True)
class Frame:
    turn: int


@dataclass(frozen=True, slots=True)
class AudioIn(Frame):
    samples: np.ndarray  # (N,) float32 at MIC_SR


@dataclass(frozen=True, slots=True)
class VAD(Frame):
    speaking: bool


@dataclass(frozen=True, slots=True)
class TurnEnd(Frame):
    samples: np.ndarray  # (N,) float32 at MIC_SR


@dataclass(frozen=True, slots=True)
class SpeechPause(Frame):
    samples: np.ndarray  # (N,) float32 at MIC_SR: speech plus ~0.4 s silence so far


@dataclass(frozen=True, slots=True)
class Transcript(Frame):
    text: str


@dataclass(frozen=True, slots=True)
class LLMText(Frame):
    text: str


@dataclass(frozen=True, slots=True)
class TTSAudio(Frame):
    samples: np.ndarray  # (N,) float32 at TTS_SR


@dataclass(frozen=True, slots=True)
class Interrupt(Frame):
    pass


@dataclass(frozen=True, slots=True)
class Control(Frame):
    name: str
    value: Any = None
