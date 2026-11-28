import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav

_encoder: VoiceEncoder | None = None


def _get_encoder() -> VoiceEncoder:
    global _encoder
    if _encoder is None:
        _encoder = VoiceEncoder()
    return _encoder


def speaker_similarity(
    ref_audio: np.ndarray, ref_sr: int, syn_audio: np.ndarray, syn_sr: int
) -> float:
    encoder = _get_encoder()
    ref_wav = preprocess_wav(ref_audio, source_sr=ref_sr)
    syn_wav = preprocess_wav(syn_audio, source_sr=syn_sr)
    # embed_utterance() L2-normalizes its output, so cosine similarity
    # between two embeddings is just their dot product.
    ref_embed = encoder.embed_utterance(ref_wav)
    syn_embed = encoder.embed_utterance(syn_wav)
    return float(np.dot(ref_embed, syn_embed))
