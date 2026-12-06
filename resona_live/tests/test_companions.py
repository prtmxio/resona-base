import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from resona_live.companions import RULES, AudioConfig, Companion, cap, load_audio, load_companions

EXAMPLE = Path(__file__).resolve().parents[1] / "companions.example.toml"


def fake_load(path):
    return SimpleNamespace(ref_language="en-us", path=path)


@pytest.fixture
def profiles(tmp_path):
    d = tmp_path / "profiles"
    d.mkdir()
    for n in ("jo", "dave", "aarav"):
        (d / f"{n}.pt").write_bytes(b"")
    return d


def write(tmp_path, body):
    p = tmp_path / "c.toml"
    p.write_text(body)
    return p


def entry(name="Jo", profile="jo", language="en-us", personality="hi"):
    return f'[[companion]]\nname = "{name}"\nprofile = "{profile}"\nlanguage = "{language}"\npersonality = "{personality}"\n'


def test_example_parses(profiles):
    cs = load_companions(EXAMPLE, fake_load, profiles)
    assert [c.name for c in cs] == ["Jo", "Dave", "Aarav"]
    assert cs[0].profile.path == profiles / "jo.pt"


def test_no_companions(profiles, tmp_path):
    with pytest.raises(ValueError, match="no \\[\\[companion\\]\\]"):
        load_companions(write(tmp_path, ""), fake_load, profiles)


def test_duplicate_names_case_insensitive(profiles, tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        load_companions(write(tmp_path, entry("Jo") + entry("jO", "dave")), fake_load, profiles)


def test_bad_language(profiles, tmp_path):
    with pytest.raises(ValueError, match="language"):
        load_companions(write(tmp_path, entry(language="fr")), fake_load, profiles)


def test_missing_profile_lists_existing(profiles, tmp_path):
    with pytest.raises(ValueError) as e:
        load_companions(write(tmp_path, entry(profile="nope")), fake_load, profiles)
    assert str(e.value) == f"Jo: profile 'nope' not found in {profiles}; available: ['aarav', 'dave', 'jo']"


def test_long_personality(profiles, tmp_path):
    with pytest.raises(ValueError, match="personality"):
        load_companions(write(tmp_path, entry(personality="x" * 801)), fake_load, profiles)


def test_personality_limit_boundary(profiles, tmp_path):
    assert load_companions(write(tmp_path, entry(personality="x" * 800)), fake_load, profiles)


def test_env_fallback(profiles, tmp_path, monkeypatch):
    monkeypatch.setenv("RESONA_PROFILES_DIR", str(profiles))
    assert load_companions(write(tmp_path, entry()), fake_load)[0].name == "Jo"


def test_no_profiles_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("RESONA_PROFILES_DIR", raising=False)
    with pytest.raises(ValueError, match="RESONA_PROFILES_DIR"):
        load_companions(write(tmp_path, entry()), fake_load)


def test_missing_profile_key(profiles, tmp_path):
    body = '[[companion]]\nname = "Jo"\nlanguage = "en-us"\n'
    with pytest.raises(ValueError, match="missing profile key"):
        load_companions(write(tmp_path, body), fake_load, profiles)


def test_malformed_toml(profiles, tmp_path):
    with pytest.raises(ValueError, match="c.toml"):
        load_companions(write(tmp_path, "[[companion"), fake_load, profiles)


def test_missing_file(profiles, tmp_path):
    with pytest.raises(ValueError, match="nope.toml: companions file not found"):
        load_companions(tmp_path / "nope.toml", fake_load, profiles)


def test_name_too_long(profiles, tmp_path):
    with pytest.raises(ValueError, match="name is 41 chars"):
        load_companions(write(tmp_path, entry(name="n" * 41)), fake_load, profiles)


def test_non_string_name_and_personality(profiles, tmp_path):
    with pytest.raises(ValueError, match="companion #1: name"):
        load_companions(write(tmp_path, '[[companion]]\nname = 3\n'), fake_load, profiles)
    body = '[[companion]]\nname = "Jo"\nprofile = "jo"\nlanguage = "en-us"\npersonality = 5\n'
    with pytest.raises(ValueError, match="companion #1 \\(Jo\\): personality"):
        load_companions(write(tmp_path, body), fake_load, profiles)


def test_corrupt_profile_names_companion_and_file(profiles, tmp_path):
    def boom(path):
        raise RuntimeError("secret detail")

    with pytest.raises(ValueError) as e:
        load_companions(write(tmp_path, entry()), boom, profiles)
    assert str(e.value) == "Jo: could not load profile jo.pt: RuntimeError"


def test_import_does_not_pull_resona_base():
    code = "import sys, resona_live.companions; sys.exit('resona_base' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_cap_empty_and_exact_limit():
    assert cap([]) == []
    h = [{"role": "user", "content": "x" * 5}, {"role": "assistant", "content": "y" * 5}, {"role": "user", "content": "z" * 5}]
    assert cap(h, 15) == h


def test_cap_even_length_over_limit_keeps_last_pair():
    h = pairs(2, 100)
    assert cap(h, 50) == h[2:]


def test_language_mismatch_warns(profiles, tmp_path, capsys):
    cs = load_companions(write(tmp_path, entry(language="hi-romanized")), fake_load, profiles)
    assert len(cs) == 1
    assert "ref_language" in capsys.readouterr().err


def test_prompt_persona_first_and_no_mutation():
    c = Companion("Jo", None, "en-us", "Be nice.")
    c.messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    before = [dict(m) for m in c.messages]
    p = c.prompt(c.messages)
    assert p[0]["content"].startswith("In this conversation you are Jo. Be nice.")
    assert p[1] == {"role": "assistant", "content": "Okay."}
    assert [m["role"] for m in p] == ["user", "assistant", "user", "assistant", "user"]
    assert c.messages == before


def pairs(n, size):
    out = []
    for i in range(n):
        out += [{"role": "user", "content": "u" * size}, {"role": "assistant", "content": "a" * size}]
    return out


def test_cap_under_limit_unchanged():
    h = pairs(2, 10)
    assert cap(h) == h


def test_cap_drops_oldest_pairs_and_starts_with_user():
    h = [{"role": "user", "content": f"{i}" * 100} if i % 2 == 0 else {"role": "assistant", "content": f"{i}" * 100} for i in range(7)]
    v = cap(h, 350)
    assert v == h[4:]
    assert v[0]["role"] == "user"
    assert len(h) == 7


def test_cap_huge_single_message_truncated_copy():
    h = [{"role": "user", "content": "x" * 50 + "tail"}]
    v = cap(h, 10)
    assert v[0]["content"] == "x" * 6 + "tail"
    assert h[0]["content"].startswith("x" * 50)


def test_persona_not_counted_or_dropped():
    c = Companion("Jo", None, "en-us", "p" * 700)
    p = c.prompt(pairs(1, 10))
    assert len(p) == 4
    assert p[0]["content"].endswith(f"{'p' * 700} {RULES}")
    p = c.prompt([{"role": "user", "content": "x" * 7000}])
    assert len(p) == 3 and len(p[2]["content"]) == 6000


def test_separate_messages_lists():
    a, b = Companion("A", None, "en-us", ""), Companion("B", None, "en-us", "")
    a.messages.append({"role": "user", "content": "hi"})
    assert b.messages == []


@pytest.mark.parametrize("name", ["quit", "Exit", "Q", "2", "007"])
def test_reserved_and_numeric_names_rejected(profiles, tmp_path, name):
    with pytest.raises(ValueError, match="collides with the quit/number commands"):
        load_companions(write(tmp_path, entry(name=name)), fake_load, profiles)


def test_audio_table_defaults_and_values(tmp_path):
    assert load_audio(write(tmp_path, entry())) == AudioConfig()
    body = ("[audio]\necho_k = 1.5\necho_tail_ms = 200\nref_window_ms = 100\nspeaking_min_ms = 500\n"
            "smooth = true\nhalf_duplex = true\n" + entry())
    assert load_audio(write(tmp_path, body)) == AudioConfig(1.5, 200, 100, 500, True, True)
    assert load_audio(write(tmp_path, "[audio]\nspeaking_min_ms = 0\n" + entry())).speaking_min_ms == 0


@pytest.mark.parametrize("line, message", [
    ("bogus = 1", "unknown"),
    ('echo_k = "x"', "audio.echo_k must be a number"),
    ("echo_k = true", "audio.echo_k must be a number"),
    ("echo_k = 0", "audio.echo_k = 0 outside"),
    ("echo_k = 1000", "outside"),
    ("echo_tail_ms = -1", "outside"),
    ("ref_window_ms = 5000", "outside"),
    ("speaking_min_ms = -5", "outside"),
    ("smooth = 1", "audio.smooth must be true or false"),
    ('half_duplex = "yes"', "audio.half_duplex must be true or false"),
])
def test_audio_table_rejects_bad_values(tmp_path, line, message):
    with pytest.raises(ValueError, match=message):
        load_audio(write(tmp_path, f"[audio]\n{line}\n" + entry()))


def test_audio_not_a_table(tmp_path):
    with pytest.raises(ValueError, match="must be a table"):
        load_audio(write(tmp_path, "audio = 3\n" + entry()))


def test_audio_aec_keys(tmp_path):
    cfg = load_audio(write(tmp_path, "[audio]\naec = true\naec_warmup_s = 5\n" + entry()))
    assert cfg.aec is True and cfg.aec_warmup_s == 5
    default = load_audio(write(tmp_path, entry()))
    assert default.aec is False and default.aec_warmup_s == 3
    assert load_audio(write(tmp_path, "[audio]\naec_warmup_s = 0\n" + entry())).aec_warmup_s == 0


@pytest.mark.parametrize("line, message", [
    ("aec = 1", "audio.aec must be true or false"),
    ('aec = "yes"', "audio.aec must be true or false"),
    ("aec_warmup_s = -1", "outside"),
    ("aec_warmup_s = 99", "outside"),
    ('aec_warmup_s = "3"', "audio.aec_warmup_s must be a number"),
])
def test_audio_aec_rejects_bad_values(tmp_path, line, message):
    with pytest.raises(ValueError, match=message):
        load_audio(write(tmp_path, f"[audio]\n{line}\n" + entry()))


def test_hinglish_prompt_adds_number_rule():
    from resona_live.companions import HINGLISH_RULES

    hi = Companion("Bob", None, "hi-romanized", "Be terse.").prompt([])[0]["content"]
    en = Companion("Ann", None, "en-us", "Be terse.").prompt([])[0]["content"]
    assert HINGLISH_RULES in hi and HINGLISH_RULES not in en


def test_audio_vad_keys(tmp_path):
    f = tmp_path / "a.toml"
    f.write_text("[audio]\nvad = false\nvad_speaking = 0.9\nspeech_rms = 0.02\nverify = false\nverify_idle = 0.5\n")
    a = load_audio(f)
    assert (a.vad, a.vad_speaking, a.speech_rms, a.vad_idle) == (False, 0.9, 0.02, 0.5)
    assert (a.verify, a.verify_idle, a.verify_speaking) == (False, 0.5, 0.60)
    for bad in ("speech_rms = 0\n", "vad_idle = 1.5\n", 'vad = "yes"\n', "verify_speaking = 2\n"):
        f.write_text("[audio]\n" + bad)
        with pytest.raises(ValueError):
            load_audio(f)
