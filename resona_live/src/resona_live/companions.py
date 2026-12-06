import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HISTORY_CHARS = 6000
MAX_PERSONALITY_CHARS = 800
MAX_NAME_CHARS = 40
LANGUAGES = ("en-us", "hi-romanized")
RESERVED_NAMES = ("quit", "exit", "q")


RULES = (
    "Rule: the one to three sentence limit does not apply when the user asks for something long, "
    "such as reciting a recipe, a story, a list or counting. Then start right away, without asking "
    "questions, and give all of it in many sentences, every item written out, never 'and so on'. If the user changes the request, drop the old one "
    "and do the new one. If the user says stop or forget it, answer in a few words and let it go. "
    "Never write markdown or stage directions."
)

# the Hinglish TTS reads digits as Hindi number words, but the LLM garbles Hindi numbers past ten ("giya ek" for 11)
HINGLISH_RULES = (
    "Numbers: whenever you count or say a number, write it as digits, never as Hindi words, and when counting always go "
    "all the way to the number asked. Example: 'Ek se paanch tak ginti: 1, 2, 3, 4, 5.' Example: 'Ek se bees tak ginti: "
    "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20.'"
)


def cap(history: list[dict], limit: int = HISTORY_CHARS) -> list[dict]:
    view = list(history)
    # a 2-message history stays over the limit (only a lone message is truncated); unreachable at call time
    while len(view) > 2 and sum(len(m["content"]) for m in view) > limit:
        view = view[2:]
    if len(view) == 1 and len(view[0]["content"]) > limit:
        view = [{**view[0], "content": view[0]["content"][-limit:]}]
    return view


@dataclass(frozen=True)
class AudioConfig:
    echo_k: float | None = None
    echo_tail_ms: float = 300
    ref_window_ms: float = 150
    speaking_min_ms: float = 0
    smooth: bool = False
    half_duplex: bool = False
    aec: bool = False
    aec_warmup_s: float = 3
    vad: bool = True
    vad_idle: float = 0.5
    vad_speaking: float = 0.8
    speech_rms: float = 0.01
    verify: bool = True
    verify_idle: float = 0.57
    verify_speaking: float = 0.60


AUDIO_MAX = {"echo_k": 100, "echo_tail_ms": 2000, "ref_window_ms": 1000, "speaking_min_ms": 5000, "aec_warmup_s": 30, "vad_idle": 1, "vad_speaking": 1, "speech_rms": 1, "verify_idle": 1, "verify_speaking": 1}


def load_audio(path) -> AudioConfig:
    with open(path, "rb") as f:
        table = tomllib.load(f).get("audio", {})
    if not isinstance(table, dict):
        raise ValueError(f"{path}: [audio] must be a table")
    unknown = sorted(set(table) - set(AudioConfig.__dataclass_fields__))
    if unknown:
        raise ValueError(f"{path}: unknown [audio] keys {unknown}")
    for key, value in table.items():
        if key in ("smooth", "half_duplex", "aec", "vad", "verify"):
            if not isinstance(value, bool):
                raise ValueError(f"{path}: audio.{key} must be true or false")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path}: audio.{key} must be a number")
        elif not 0 <= value <= AUDIO_MAX[key] or (key in ("echo_k", "speech_rms") and value == 0):
            raise ValueError(f"{path}: audio.{key} = {value} outside {'(0' if key in ('echo_k', 'speech_rms') else '[0'}, {AUDIO_MAX[key]}]")
    return AudioConfig(**table)


@dataclass
class Companion:
    name: str
    profile: Any
    language: str
    personality: str
    messages: list[dict] = field(default_factory=list)

    def prompt(self, history: list[dict]) -> list[dict]:
        rules = f"{RULES} {HINGLISH_RULES}" if self.language == "hi-romanized" else RULES
        persona = [
            {"role": "user", "content": f"In this conversation you are {self.name}. {self.personality} {rules}".strip()},
            {"role": "assistant", "content": "Okay."},
        ]
        return [*persona, *cap(history)]


def load_companions(path, load_profile, profiles_dir=None) -> list[Companion]:
    root = profiles_dir or os.environ.get("RESONA_PROFILES_DIR")
    if not root:
        raise ValueError("profiles dir not set: pass profiles_dir or set RESONA_PROFILES_DIR")
    root = Path(root)
    try:
        with open(path, "rb") as f:
            entries = tomllib.load(f).get("companion", [])
    except FileNotFoundError:
        raise ValueError(f"{path}: companions file not found") from None
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{path}: {e}") from None
    if not entries:
        raise ValueError(f"{path}: no [[companion]] entries")
    companions, seen = [], set()
    for i, entry in enumerate(entries, 1):
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{path}: companion #{i}: name must be a non-empty string")
        if len(name) > MAX_NAME_CHARS:
            raise ValueError(f"companion #{i}: name is {len(name)} chars, max {MAX_NAME_CHARS}")
        if name.lower() in RESERVED_NAMES or name.isdigit():
            raise ValueError(f"{path}: companion name {name!r} collides with the quit/number commands")
        if name.lower() in seen:
            raise ValueError(f"{path}: duplicate companion name {name!r}")
        seen.add(name.lower())
        language = entry.get("language")
        if language not in LANGUAGES:
            raise ValueError(f"{name}: language {language!r} not in {LANGUAGES}")
        personality = entry.get("personality", "")
        if not isinstance(personality, str):
            raise ValueError(f"companion #{i} ({name}): personality must be a string")
        if len(personality) > MAX_PERSONALITY_CHARS:
            raise ValueError(f"{name}: personality is {len(personality)} chars, max {MAX_PERSONALITY_CHARS}")
        profile_name = entry.get("profile")
        if not isinstance(profile_name, str) or not profile_name:
            raise ValueError(f"companion #{i} ({name}): missing profile key")
        profile_file = root / f"{profile_name}.pt"
        if not profile_file.is_file():
            have = sorted(p.stem for p in root.glob("*.pt"))
            raise ValueError(f"{name}: profile {profile_name!r} not found in {root}; available: {have}")
        try:
            profile = load_profile(profile_file)
        except Exception as e:
            raise ValueError(f"{name}: could not load profile {profile_file.name}: {type(e).__name__}") from e
        ref = getattr(profile, "ref_language", None)
        if ref != language:
            print(f"warning: {name}: language {language!r} != profile ref_language {ref!r}", file=sys.stderr)
        companions.append(Companion(name, profile, language, personality))
    return companions
