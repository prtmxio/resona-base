import os
from pathlib import Path

import numpy as np

from resona_live.frames import MIC_SR

VOICE_FILE = Path(os.environ.get("RESONA_VOICE_FILE") or Path(__file__).parents[3] / "data/private/my_voice.npz")
# 1.5 s windows with a 0.75 s hop: closest to Resemblyzer's own 1.6 s window. On one speaker's clips a 2 s segment gave a
# 0.01 gap between the user's lowest and the other voices' highest score, 1.5 s gave 0.10 (small sample, synthetic others)
SEGMENT_S = 1.5
HOP_S = 0.75
MAX_SCORE_S = 1.0


class VoiceId:
    """Cosine similarity of a speech clip to one enrolled voice print (Resemblyzer GE2E, CPU)."""

    def __init__(self, print_: np.ndarray, encoder=None):
        self.print_ = print_ / np.linalg.norm(print_)  # (256,)
        if encoder is None:
            from resemblyzer import VoiceEncoder

            # CPU: the 4 GB GPU is already full with the LLM and the TTS backbone
            encoder = VoiceEncoder(device="cpu")
        self.encoder = encoder

    def score(self, audio: np.ndarray) -> float:
        e = self.encoder.embed_utterance(audio[: int(MAX_SCORE_S * MIC_SR)].astype(np.float32), rate=16)  # (n,) -> (256,)
        return float(e @ self.print_)

    @classmethod
    def load(cls, path=VOICE_FILE, encoder=None) -> "VoiceId":
        return cls(np.load(path)["print"], encoder)

    @classmethod
    def enroll(cls, voiced: np.ndarray, path=VOICE_FILE, encoder=None) -> "VoiceId":
        """voiced: (n,) 16 kHz speech with silence already removed; the print is the mean of 1.5 s window embeddings."""
        seg, hop = int(SEGMENT_S * MIC_SR), int(HOP_S * MIC_SR)
        if len(voiced) < 3 * MIC_SR:
            raise ValueError(f"need at least 3 s of speech, got {len(voiced) / MIC_SR:.1f} s")
        v = cls(np.ones(256, dtype=np.float32), encoder)  # throwaway print; only the encoder is used here
        parts = [voiced[i : i + seg] for i in range(0, len(voiced) - seg + 1, hop)]
        embs = np.stack([v.encoder.embed_utterance(p.astype(np.float32), rate=16) for p in parts])  # (k, 256)
        mean = embs.mean(0)  # (256,)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{"print": mean / np.linalg.norm(mean)})
        return cls(mean, v.encoder)
