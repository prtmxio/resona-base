import difflib
import os
import re
from pathlib import Path
from typing import Iterator

import librosa
import numpy as np
import torch

# torch>=2.6 defaults torch.load to weights_only=True, which breaks
# neucodec's own internal `torch.load(ckpt_path, map_location)` call on its
# pytorch_model.bin checkpoint. Patched here rather than in the installed
# package; safe because the checkpoint is an official neuphonic release.
_torch_load = torch.load


def _patched_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)


torch.load = _patched_load

from neutts import NeuTTS

from .phonemize_hi import HinglishPhonemizer
from .util import resample, split_sentences
from .voice_profile import VoiceProfile

_HINGLISH_LANGUAGE = "hi-romanized"

# The v3 Hinglish fine-tune, resolved from the repo root so scripts run from
# any directory. RESONA_BACKBONE_PATH=models/neutts-air-Q4_0.gguf for stock.
_DEFAULT_BACKBONE = Path(__file__).resolve().parents[2] / "models" / "neutts-hinglish-v3-Q8_0.gguf"
_BACKBONE_REPO = os.environ.get("RESONA_BACKBONE_PATH", str(_DEFAULT_BACKBONE))

# Reference codes are prepended to the backbone prompt on every synthesize()
# call, so a long reference clip is a permanent per-sentence cost, not just a
# slow enroll. NeuTTS-style cloning saturates well under this, so trim.
_REF_MAX_SECONDS = 12
_REF_SR = 16000
_REF_PEAK = 0.9
_MIN_VOICED_RMS = 1e-3
_TRIM_PAD_S = 0.1

_tts: NeuTTS | None = None


def _get_tts() -> NeuTTS:
    global _tts
    if _tts is None:
        # Backbone on GPU (llama.cpp, the token-by-token loop). Codec on
        # CPU: NeuCodec's semantic sub-model (facebook/w2v-bert-2.0, fp32)
        # alone is ~2.3GB, which doesn't fit alongside the backbone in the
        # RTX 2050's ~3.68GiB usable VRAM. Codec runs once per call, so CPU
        # cost is fine.
        _tts = NeuTTS(
            backbone_repo=_BACKBONE_REPO,
            # NeuTTS passes this to llama.cpp as a flag for GGUF backbones but
            # to torch.device() for HF ones, where only "cuda" is valid.
            backbone_device="gpu" if _BACKBONE_REPO.endswith("gguf") else "cuda",
            codec_repo="neuphonic/neucodec",
            codec_device="cpu",
            language="en-us",
        )
    return _tts


def _trim_to_speech(audio: np.ndarray, sr: int) -> np.ndarray:
    # A fixed top_db trim keeps a noisy tail (room hiss, breath) as "speech" on
    # a quiet mic; thresholding between this clip's own noise floor and speech
    # level trims by what is actually voiced. Interior pauses are kept.
    frame, hop = int(0.025 * sr), int(0.010 * sr)
    # (T,) -> (1, F) -> (F,)
    rms = librosa.feature.rms(y=audio, frame_length=frame, hop_length=hop)[0]
    floor, speech = np.percentile(rms, [10, 90])
    threshold = max(floor + 0.25 * (speech - floor), _MIN_VOICED_RMS)
    voiced = np.flatnonzero(rms > threshold)
    if voiced.size == 0:
        return librosa.effects.trim(audio, top_db=35)[0]
    pad = int(_TRIM_PAD_S * sr)
    # rms frames are centered, so frame i spans i*hop -/+ frame//2
    start = max(0, voiced[0] * hop - frame // 2 - pad)
    end = min(len(audio), voiced[-1] * hop + frame // 2 + pad)
    return audio[start:end]


def enroll(ref_audio: np.ndarray, ref_text: str, ref_language: str = "en-us") -> VoiceProfile:
    tts = _get_tts()
    # Target codes are generated as a direct continuation of the reference
    # codes, so a reference ending in mic silence primes the backbone to keep
    # producing silence. Trim before the length cap so the cap spends its
    # budget on speech.
    ref_audio = _trim_to_speech(ref_audio, _REF_SR)[: _REF_MAX_SECONDS * _REF_SR]
    # The model copies the reference's loudness, so normalizing here keeps
    # output level (and the fixed _SILENT_PEAK) valid for every speaker.
    peak = np.abs(ref_audio).max() if len(ref_audio) else 0.0
    if peak >= 1e-4:
        ref_audio = (ref_audio * (_REF_PEAK / peak)).astype(np.float32)
    # [T] -> [1, 1, T]: NeuCodec's tensor-input path expects [B, 1, T] and,
    # unlike its path-based load, does not resample — ref_audio must
    # already be mono float32 @ 16kHz (see util.resample for callers).
    wav_tensor = torch.from_numpy(ref_audio).float().unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        # [1, 1, T] -> [1, 1, F] -> [F]: squeeze batch and channel dims off
        # the codec's frame-indexed token sequence.
        ref_codes = tts.codec.encode_code(audio_or_path=wav_tensor).squeeze(0).squeeze(0)
    return VoiceProfile(ref_codes=ref_codes, ref_text=ref_text, ref_language=ref_language)


_phonemizers: dict[str, object] = {}


def _phonemizer_for(language: str, tts: NeuTTS):
    if language not in _phonemizers:
        if language == _HINGLISH_LANGUAGE:
            # espeak-ng has no romanized-Hindi mode of its own — the vendor's
            # plain eSpeak-code loader can't serve this language.
            _phonemizers[language] = HinglishPhonemizer()
        else:
            tts._load_phonemizer(language, _BACKBONE_REPO)
            _phonemizers[language] = tts.phonemizer
    return _phonemizers[language]


_TEMPERATURE = float(os.environ.get("RESONA_TEMPERATURE", "1.0"))
# lora3's guard, restored after a looser recalibration (4-14 phonemes/s,
# cap at 2.8) let repeating/babbling draws through: a draw outside
# 5.6-14.3 phonemes/s has cut off or babbled and is resampled, and
# generation is capped so a runaway draw can't burn the whole context.
_PHONEMES_PER_S = 10.0
_RATE_RANGE = (7.0, 13.0)
_MIN_LENGTH_RATIO = {"en-us": 0.7, "hi-romanized": 0.7}
_MAX_LENGTH_RATIO = 1.8
_HARD_CAP_RATIO = 2.5
_MAX_ATTEMPTS = 3
_SILENT_PEAK = 0.1
_MAX_PEAK = 0.95

# A draw can be the right length and loud yet not say the sentence ("Hello."
# for "Hello, how are you today?"); RESONA_TTS_VERIFY=1 transcribes
# length-passing draws with Whisper tiny and checks for the words they should
# contain. Off by default: benchmarked, tiny rejected 34/86 clips the judge
# heard as fine and caught only 9/19 bad ones, and the extra retries raised
# Hinglish synth time from ~4s to ~17s per sentence -- unusable live.
_VERIFY = os.environ.get("RESONA_TTS_VERIFY", "0") == "1"
_VERIFY_MODEL = "tiny"
_PASS_SCORE = {"en-us": 0.8, "hi-romanized": 2 / 3}
_FUZZY_MATCH = 0.7
# Whisper writes these as digits ("7.30"), so they can't be matched as words.
NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "million",
}
_verifier = None


def words(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z']*", text.lower())


def _get_verifier():
    global _verifier
    if _verifier is None:
        from faster_whisper import WhisperModel

        # CPU int8: the backbone holds the GPU, and tiny is cheap enough on CPU
        _verifier = WhisperModel(_VERIFY_MODEL, device="cpu", compute_type="int8")
    return _verifier


def _content_score(tts: NeuTTS, sentence: str, language: str, wav: np.ndarray) -> float | None:
    if language == _HINGLISH_LANGUAGE:
        # Whisper can't spell romanized Hindi, so only the sentence's English
        # words are checked, fuzzily ("Vinders" for "vendors").
        targets = [core.lower() for lang, core, _ in tts.phonemizer.routes(sentence) if lang == "en" and core]
        fuzzy = True
    else:
        targets = [w for w in words(sentence) if w not in NUMBER_WORDS]
        fuzzy = False
    if not targets:
        return None
    segments, _ = _get_verifier().transcribe(
        resample(wav, 24_000, _REF_SR).astype(np.float32), language="en", beam_size=1
    )
    heard = words(" ".join(seg.text for seg in segments))
    if fuzzy:
        found = sum(any(difflib.SequenceMatcher(None, t, h).ratio() >= _FUZZY_MATCH for h in heard) for t in targets)
    else:
        heard_set = set(heard)
        found = sum(t in heard_set for t in targets)
    return found / len(targets)


_CODES_PER_S = 50


def _phoneme_count(phones: str) -> int:
    return len(re.sub(r"[ˈˌːˑ\s.,?!;:'\"\-।]", "", phones))


def _generate(tts: NeuTTS, phones: str, ref_codes: torch.Tensor, ref_phones: str, max_codes: int) -> list[int]:
    # Same prompt as NeuTTS._infer_ggml, built here so the sampling
    # temperature is ours to set and the reference text can be phonemized
    # in its own language rather than the target sentence's.
    codes_str = "".join(f"<|speech_{int(i)}|>" for i in ref_codes.flatten())
    prompt = (
        f"user: Convert the text to speech:<|TEXT_PROMPT_START|>{ref_phones} {phones}"
        f"<|TEXT_PROMPT_END|>\nassistant:<|SPEECH_GENERATION_START|>{codes_str}"
    )
    output = tts.backbone(
        prompt,
        max_tokens=max_codes,
        temperature=_TEMPERATURE,
        top_k=50,
        stop=["<|SPEECH_GENERATION_END|>"],
    )
    return [int(n) for n in re.findall(r"<\|speech_(\d+)\|>", output["choices"][0]["text"])]


def _decode(tts: NeuTTS, codes: list[int]) -> np.ndarray:
    with torch.no_grad():
        # [F] -> [1, 1, F] in, [1, 1, F*480] out -> [F*480] at 24kHz
        wav = tts.codec.decode_code(torch.tensor(codes, dtype=torch.long)[None, None, :].to(tts.codec.device))
    wav = wav.cpu().numpy()[0, 0, :]
    return wav if tts.watermarker is None else tts.watermarker.apply_watermark(wav, sample_rate=24_000)


def _speak(
    tts: NeuTTS, sentence: str, profile: VoiceProfile, ref_phones: str, language: str, rate: float = _PHONEMES_PER_S
) -> np.ndarray:
    if not _BACKBONE_REPO.endswith("gguf"):
        return tts.infer(sentence, profile.ref_codes, profile.ref_text)
    phones = " ".join(tts.phonemizer.phonemize([sentence])[0].split())
    expected = max(1.0, _phoneme_count(phones) / rate * _CODES_PER_S)
    max_codes = min(tts.max_context, int(_HARD_CAP_RATIO * expected) + _CODES_PER_S)
    min_ratio = _MIN_LENGTH_RATIO.get(language, 0.5)
    candidates = []
    for attempt in range(_MAX_ATTEMPTS):
        codes = _generate(tts, phones, profile.ref_codes, ref_phones, max_codes)
        if not codes:
            continue
        ratio = len(codes) / expected
        if not min_ratio <= ratio <= _MAX_LENGTH_RATIO:
            # Length is known from the token count, so decoding waits until
            # this draw is actually the best one left.
            candidates.append(((False, -1.0, -abs(ratio - 1)), attempt, codes, None))
            continue
        wav = _decode(tts, codes)
        # A draw of the right length can still be near-silent codec noise:
        # measured peaks 0.016-0.026 for those vs >=0.38 for every real clip.
        if np.abs(wav).max() < _SILENT_PEAK:
            continue
        score = _content_score(tts, sentence, language, wav) if _VERIFY else None
        ok = score is None or score >= _PASS_SCORE.get(language, 0.8)
        if ok:
            return wav
        candidates.append(((False, score, -abs(ratio - 1)), attempt, None, wav))
    # Prefer passing draws, then the most words heard, then the length
    # closest to expected; earlier attempts win ties.
    for _, _, codes, wav in sorted(candidates, key=lambda c: (c[0], -c[1]), reverse=True):
        if wav is None:
            wav = _decode(tts, codes)
            if np.abs(wav).max() < _SILENT_PEAK:
                continue
        return wav
    raise ValueError("No valid speech tokens found in the output.")


def _limit_peak(wav: np.ndarray) -> np.ndarray:
    # The backbone copies the reference's loudness and can overshoot full
    # scale (peaks up to 1.45 measured), which clips on playback. Only scale
    # down, so the waveform shape is kept and quiet sentences stay as they are.
    peak = float(np.abs(wav).max())
    return wav * (_MAX_PEAK / peak) if peak > _MAX_PEAK else wav


def synthesize(text: str, profile: VoiceProfile, language: str = "en-us") -> Iterator[np.ndarray]:
    tts = _get_tts()
    # The reference text is phonemized in its own language, not the target
    # sentence's: the Hinglish phonemizer would turn an English reference's
    # "the", "to", "hi" into Hindi words the reference audio never says.
    ref_phones = " ".join(_phonemizer_for(profile.ref_language, tts).phonemize([profile.ref_text])[0].split())
    tts.phonemizer = _phonemizer_for(language, tts)
    rate = _PHONEMES_PER_S
    if profile.ref_text.strip():
        # One short clip is a noisy estimate, so clamp to a plausible range.
        ref_seconds = len(profile.ref_codes.flatten()) / _CODES_PER_S
        rate = min(_RATE_RANGE[1], max(_RATE_RANGE[0], _phoneme_count(ref_phones) / ref_seconds))
    for sentence in split_sentences(text):
        yield _limit_peak(_speak(tts, sentence, profile, ref_phones, language, rate))
