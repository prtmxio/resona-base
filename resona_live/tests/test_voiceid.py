import numpy as np
import pytest

from resona_live.processors.voiceid import MAX_SCORE_S, SEGMENT_S, VoiceId


class Enc:
    def __init__(self, vec):
        self.vec, self.lengths = np.asarray(vec, dtype=np.float32), []

    def embed_utterance(self, audio, rate=None):
        self.lengths.append(len(audio))
        return self.vec


def test_score_is_cosine_to_the_print_and_only_uses_the_first_second():
    enc = Enc([1.0, 0.0])
    vid = VoiceId(np.array([1.0, 1.0]), enc)
    assert vid.score(np.zeros(32000, np.float32)) == pytest.approx(1 / np.sqrt(2))
    assert enc.lengths == [int(MAX_SCORE_S * 16000)]


def test_enroll_averages_overlapping_windows_and_roundtrips(tmp_path):
    enc = Enc([0.0, 2.0])
    path = tmp_path / "v.npz"
    vid = VoiceId.enroll(np.zeros(5 * 16000, np.float32), path, enc)
    assert set(enc.lengths) == {int(SEGMENT_S * 16000)} and len(enc.lengths) == 5
    assert np.allclose(vid.print_, [0.0, 1.0])
    assert np.allclose(VoiceId.load(path, enc).print_, [0.0, 1.0])


def test_enroll_refuses_too_little_speech(tmp_path):
    with pytest.raises(ValueError, match="at least 3 s"):
        VoiceId.enroll(np.zeros(2 * 16000, np.float32), tmp_path / "v.npz", Enc([1.0, 0.0]))
