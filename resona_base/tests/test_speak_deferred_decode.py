import random
from types import SimpleNamespace

import numpy as np
import pytest

from resona_base import tts as T

PHONES = 100
EXPECTED = 100.0
RATE = 50.0


def old_speak(tts, sentence, profile, ref_phones, language, rate):
    phones = " ".join(tts.phonemizer.phonemize([sentence])[0].split())
    expected = max(1.0, T._phoneme_count(phones) / rate * T._CODES_PER_S)
    max_codes = min(tts.max_context, int(T._HARD_CAP_RATIO * expected) + T._CODES_PER_S)
    min_ratio = T._MIN_LENGTH_RATIO.get(language, 0.5)
    best_key, best_wav = None, None
    for _ in range(T._MAX_ATTEMPTS):
        codes = T._generate(tts, phones, profile.ref_codes, ref_phones, max_codes)
        if not codes:
            continue
        wav = T._decode(tts, codes)
        if np.abs(wav).max() < T._SILENT_PEAK:
            continue
        ratio = len(codes) / expected
        length_ok = min_ratio <= ratio <= T._MAX_LENGTH_RATIO
        score = T._content_score(tts, sentence, language, wav) if (T._VERIFY and length_ok) else None
        ok = length_ok and (score is None or score >= T._PASS_SCORE.get(language, 0.8))
        key = (ok, (1.0 if score is None else score) if length_ok else -1.0, -abs(ratio - 1))
        if best_key is None or key > best_key:
            best_key, best_wav = key, wav
        if ok:
            break
    if best_wav is None:
        raise ValueError("No valid speech tokens found in the output.")
    return best_wav


class Harness:
    """Draw = (n_codes, peak, score); wav[1] encodes the draw id as id * 1e-4, below any peak."""

    def __init__(self, monkeypatch, draws):
        self.draws = draws
        self.next = 0
        self.decodes = 0
        self.tts = SimpleNamespace(
            max_context=2048, phonemizer=SimpleNamespace(phonemize=lambda xs: ["a" * PHONES for _ in xs])
        )
        self.profile = SimpleNamespace(ref_codes=None)
        monkeypatch.setattr(T, "_BACKBONE_REPO", "x.gguf")
        monkeypatch.setattr(T, "_generate", self.generate)
        monkeypatch.setattr(T, "_decode", self.decode)
        monkeypatch.setattr(T, "_content_score", self.score)

    def generate(self, tts, phones, ref_codes, ref_phones, max_codes):
        i = self.next
        self.next += 1
        n = self.draws[i][0]
        return [i] * n

    def decode(self, tts, codes):
        self.decodes += 1
        i = codes[0]
        return np.array([self.draws[i][1], i * 1e-4], dtype=np.float32)

    def score(self, tts, sentence, language, wav):
        return self.draws[round(float(wav[1]) * 1e4)][2]

    def run(self, fn):
        self.next = self.decodes = 0
        try:
            out = fn(self.tts, "s", self.profile, "", "en-us", RATE)
        except ValueError:
            out = None
        return out, self.decodes


def new_run(h):
    return h.run(T._speak)


def old_run(h):
    return h.run(old_speak)


OK, LOUD, QUIET = 100, 0.9, 0.01


def draw(n, peak=LOUD, score=None):
    return (n, peak, score)


def test_first_ok(monkeypatch):
    h = Harness(monkeypatch, [draw(100), draw(100), draw(100)])
    out, n = new_run(h)
    assert round(float(out[1]) * 1e4) == 0 and n == 1


def test_too_long_then_ok_decodes_only_ok(monkeypatch):
    h = Harness(monkeypatch, [draw(300), draw(100), draw(100)])
    out, n = new_run(h)
    assert round(float(out[1]) * 1e4) == 1 and n == 1
    assert old_run(h)[1] == 2


def test_all_too_long_best_by_closeness(monkeypatch):
    h = Harness(monkeypatch, [draw(300), draw(200), draw(250)])
    out, n = new_run(h)
    assert round(float(out[1]) * 1e4) == 1 and n == 1
    assert old_run(h)[1] == 3


def test_equal_keys_earlier_attempt_wins(monkeypatch):
    h = Harness(monkeypatch, [draw(300), draw(300), draw(300)])
    out, n = new_run(h)
    assert round(float(out[1]) * 1e4) == 0 and n == 1
    assert np.array_equal(out, old_run(h)[0])


def test_equal_keys_first_silent_falls_to_second(monkeypatch):
    h = Harness(monkeypatch, [draw(300, QUIET), draw(300), draw(300)])
    out, n = new_run(h)
    assert round(float(out[1]) * 1e4) == 1 and n == 2
    assert np.array_equal(out, old_run(h)[0])


def test_preferred_pending_silent_uses_next(monkeypatch):
    h = Harness(monkeypatch, [draw(300), draw(200, QUIET), draw(250)])
    out, n = new_run(h)
    assert round(float(out[1]) * 1e4) == 2 and n == 2
    assert np.array_equal(out, old_run(h)[0])


def test_all_silent_raises(monkeypatch):
    h = Harness(monkeypatch, [draw(300, QUIET), draw(100, QUIET), draw(10, QUIET)])
    assert new_run(h)[0] is None
    assert old_run(h)[0] is None


def test_empty_codes_skipped(monkeypatch):
    h = Harness(monkeypatch, [draw(0), draw(100), draw(100)])
    out, n = new_run(h)
    assert round(float(out[1]) * 1e4) == 1 and n == 1


@pytest.mark.parametrize("verify", [False, True])
def test_randomized_equivalence(monkeypatch, verify):
    monkeypatch.setattr(T, "_VERIFY", verify)
    rng = random.Random(1234)
    old_total = new_total = fewer = 0
    for _ in range(500):
        draws = []
        for _ in range(rng.randint(1, 3)):
            n = rng.choice([0, rng.randint(1, 69), rng.randint(70, 180), rng.randint(181, 400)])
            peak = rng.choice([QUIET, LOUD, 0.5])
            draws.append((n, peak, rng.choice([0.0, 0.5, 0.8, 1.0])))
        h = Harness(monkeypatch, draws)
        monkeypatch.setattr(T, "_MAX_ATTEMPTS", len(draws))
        o_out, o_dec = old_run(h)
        n_out, n_dec = new_run(h)
        assert (o_out is None) == (n_out is None)
        if o_out is not None:
            assert np.array_equal(o_out, n_out)
        assert n_dec <= o_dec
        fewer += n_dec < o_dec
        old_total += o_dec
        new_total += n_dec
    assert fewer > 0
    print(f"verify={verify}: mean decodes old {old_total / 500:.3f} new {new_total / 500:.3f}")
