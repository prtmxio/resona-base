import numpy as np

CHUNK = 512  # Silero's fixed window at 16 kHz


class FrameVad:
    """Per-frame speech probability from Silero for frames that are not a multiple of its 512-sample window."""

    def __init__(self, model=None):
        if model is None:
            from silero_vad import load_silero_vad

            model = load_silero_vad(onnx=True)
        self.model = model
        self.pending = np.zeros(0, dtype=np.float32)
        self.prob = 0.0

    def push(self, block: np.ndarray) -> float:
        import torch

        # (pending + n,) float32; every full 512 samples is one Silero call, the remainder waits for the next block
        self.pending = np.concatenate([self.pending, block.astype(np.float32, copy=False)])
        while len(self.pending) >= CHUNK:
            chunk, self.pending = self.pending[:CHUNK], self.pending[CHUNK:]
            self.prob = float(self.model(torch.from_numpy(chunk), 16000))
        return self.prob

    def reset(self) -> None:
        self.model.reset_states()
        self.pending = np.zeros(0, dtype=np.float32)
        self.prob = 0.0
