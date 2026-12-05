import numpy as np

from resona_live.processors.vad import CHUNK, FrameVad


class Stub:
    def __init__(self):
        self.calls = []
        self.resets = 0

    def __call__(self, x, sr):
        self.calls.append((len(x), sr))
        return 0.25 * len(self.calls)

    def reset_states(self):
        self.resets += 1


def test_runs_one_call_per_full_chunk_and_keeps_remainder():
    m = Stub()
    v = FrameVad(m)
    for _ in range(5):  # 5 x 400 = 2000 samples = 3 full chunks + 464 left
        v.push(np.zeros(400, np.float32))
    assert m.calls == [(CHUNK, 16000)] * 3
    assert len(v.pending) == 2000 - 3 * CHUNK


def test_prob_holds_between_chunks_and_reset_clears():
    m = Stub()
    v = FrameVad(m)
    seen = [v.push(np.zeros(400, np.float32)) for _ in range(5)]
    assert seen == [0.0, 0.25, 0.5, 0.75, 0.75]  # the 5th block leaves 464 samples, short of a chunk
    v.reset()
    assert (v.prob, len(v.pending), m.resets) == (0.0, 0, 1)


def test_real_silero_calls_silence_non_speech():
    v = FrameVad()
    assert max(v.push(np.zeros(400, np.float32)) for _ in range(20)) < 0.1
