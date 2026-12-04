import os

import numpy as np
from faster_whisper import WhisperModel

from .util import to_mono_16k

# "base" runs in ~0.5s per turn on CPU. distil-large-v3 took ~5s: Whisper pads
# every clip to a 30s window, so the large encoder's cost is fixed per call,
# and on these Hinglish clips it was no more accurate.
_ASR_MODEL = os.environ.get("RESONA_ASR_PATH", "base")

# "small" is multilingual and auto-detects language per call, but a 4-5s clip
# with quiet leading/trailing audio gives it too little signal — it'll pin the
# wrong language outright rather than mis-transcribe within the right one.
# Pinned to English for now; M6's Hinglish work will need this adjustable
# again (set RESONA_ASR_LANGUAGE=auto to fall back to detection, or e.g. "hi").
_ASR_LANGUAGE = os.environ.get("RESONA_ASR_LANGUAGE", "en")

# initial_prompt biases decoding toward whatever text you put here — it's a
# nudge on the decoder's priors, not grammar-constrained output, so a few
# names/words the model tends to mis-hear (not full sentences) is the right
# shape for it. Empty by default; set e.g. RESONA_ASR_INITIAL_PROMPT="Svati, Resona".
_ASR_INITIAL_PROMPT = os.environ.get("RESONA_ASR_INITIAL_PROMPT", "")

_asrs: dict[str, WhisperModel] = {}


def _get_asr(model: str | None = None) -> WhisperModel:
    name = model or _ASR_MODEL
    if name not in _asrs:
        # CPU, not CUDA: ASR, the LLM, and the TTS backbone are all
        # GPU-resident singletons once M4's harness is running, and together
        # they overrun the RTX 2050's ~3.68GiB usable VRAM (confirmed via
        # nvidia-smi — backbone context creation failed at ~3.6GiB used).
        # Same constraint that already put NeuCodec on CPU in tts.py.
        # int8 is CTranslate2's primary CPU quant path anyway, not just a
        # GPU speed trick, so this costs little.
        _asrs[name] = WhisperModel(name, device="cpu", compute_type="int8")
    return _asrs[name]


def _resolve_language(language: str | None) -> str | None:
    language = language if language is not None else _ASR_LANGUAGE
    return None if language == "auto" else language


def transcribe(
    audio: np.ndarray, sr: int, language: str | None = None, initial_prompt: str | None = None, model: str | None = None,
    temperature: float | None = None,
) -> str:
    whisper = _get_asr(model)
    audio = to_mono_16k(audio, sr)
    # condition_on_previous_text=False: distilled decoders (e.g. distil-large-v3)
    # are prone to repetition/hallucination when primed with prior-segment text;
    # our clips are short standalone turns, so cross-segment conditioning buys
    # nothing anyway.
    segments, _info = whisper.transcribe(
        audio,
        language=_resolve_language(language),
        vad_filter=True,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt or _ASR_INITIAL_PROMPT or None,
        # a fixed temperature turns off Whisper's re-decode ladder, which took about 15 s on one noisy Hindi clip
        **({} if temperature is None else {"temperature": temperature}),
    )
    return " ".join(segment.text.strip() for segment in segments).strip()
