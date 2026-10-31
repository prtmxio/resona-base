import numpy as np
import torch

_predictor = None


def _get_predictor():
    global _predictor
    if _predictor is None:
        # UTMOS inference only — a pretrained MOS predictor, never retrained.
        _predictor = torch.hub.load("tarepan/SpeechMOS:main", "utmos22_strong", trust_repo=True)
    return _predictor


def naturalness(audio: np.ndarray, sr: int) -> float:
    predictor = _get_predictor()
    wav = torch.from_numpy(audio).float().unsqueeze(0)  # (T,) -> (1, T)
    return predictor(wav, sr).item()
