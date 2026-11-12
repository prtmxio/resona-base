import argparse
import json
import os
import re
from pathlib import Path

import jiwer
import librosa
import numpy as np
import soundfile as sf

from mos import naturalness
from sentences import TEST_SENTENCES
from sim import speaker_similarity
from synth_wer import synth_wer

from resona_base import VoiceProfile, synthesize, transcribe

PROFILES_DIR = Path("profiles")
SAMPLES_DIR = Path("vendor/neutts-air/samples")
REFS_DIR = Path("eval/refs")
RESULTS_DIR = Path("eval/results")

TTS_SR = 24000
REF_SR = 16000


def _loose_roman(text: str) -> str:
    # Whisper (language="en") writes Hinglish speech in its own ad-hoc roman
    # spelling ("krdunga" vs "kar dunga", "hoon" vs "hun"), so exact-word WER
    # mostly measures spelling luck. Lowercase, drop spaces/punctuation and
    # collapse repeated letters before a character-level diff.
    text = re.sub(r"[^a-z0-9]", "", text.lower())
    return re.sub(r"(.)\1+", r"\1", text)


def loose_cer(reference_text: str, hypothesis_text: str) -> float:
    ref = _loose_roman(reference_text)
    hyp = _loose_roman(hypothesis_text)
    return jiwer.cer(ref, hyp) if hyp else 1.0


def _error(category: str, text: str, hypothesis: str) -> float:
    return synth_wer(text, hypothesis) if category == "pure-EN" else loose_cer(text, hypothesis)


def _load_reference(name: str) -> tuple[np.ndarray, dict[tuple[str, int], np.ndarray]]:
    # Your own recordings of the eval sentences (scripts/record_eval_refs.py)
    # double as the SIM reference -- all clips joined is a far steadier
    # speaker embedding than one short sample -- and as the human ceiling for
    # the error metric. Stock voices fall back to NeuTTS's bundled sample.
    ref_dir = REFS_DIR / name
    human = {}
    for category, (_language, sentences) in TEST_SENTENCES.items():
        for i in range(len(sentences)):
            path = ref_dir / f"{category}_{i}.wav"
            if path.exists():
                human[(category, i)], _ = librosa.load(path, sr=REF_SR, mono=True)
    if human:
        return np.concatenate(list(human.values())), human
    ref_audio, _ = librosa.load(SAMPLES_DIR / f"{name}.wav", sr=REF_SR, mono=True)
    return ref_audio, human


_MAX_ATTEMPTS = 3


def _synthesize_with_retries(text: str, profile: VoiceProfile, language: str) -> tuple[np.ndarray, int]:
    # A sampled backbone can emit <|SPEECH_GENERATION_END|> before any speech
    # token, which NeuTTS raises on. Resample instead of aborting the run, and
    # report how many failed draws it took -- that count is itself a defect metric.
    for failures in range(_MAX_ATTEMPTS):
        try:
            return np.concatenate(list(synthesize(text, profile, language=language))), failures
        except ValueError as e:
            if "No valid speech tokens" not in str(e):
                raise
    return np.zeros(TTS_SR // 10, dtype=np.float32), _MAX_ATTEMPTS


def eval_voice(name: str, audio_dir: Path | None, refs: str | None) -> list[dict]:
    profile = VoiceProfile.load(PROFILES_DIR / f"{name}.pt")
    ref_audio, human = _load_reference(refs or name)

    results = []
    for category, (language, sentences) in TEST_SENTENCES.items():
        for i, text in enumerate(sentences):
            syn_audio, failures = _synthesize_with_retries(text, profile, language)
            if audio_dir is not None:
                sf.write(audio_dir / f"{name}_{category}_{i}.wav", syn_audio, TTS_SR)

            hypothesis = transcribe(syn_audio, TTS_SR, language="en")
            row = {
                "voice": name,
                "category": category,
                "text": text,
                "hypothesis": hypothesis,
                "sim": speaker_similarity(ref_audio, REF_SR, syn_audio, TTS_SR),
                "err": _error(category, text, hypothesis),
                "mos": naturalness(syn_audio, TTS_SR),
                "empty_draws": failures,
            }
            if (category, i) in human:
                human_hyp = transcribe(human[(category, i)], REF_SR, language="en")
                row["human_hypothesis"] = human_hyp
                row["human_err"] = _error(category, text, human_hyp)

            results.append(row)
            ceiling = f" (you: {row['human_err']:.3f})" if "human_err" in row else ""
            if failures:
                ceiling += f" [empty draws: {failures}]"
            print(
                f'  [{name}/{category}] sim={row["sim"]:.3f} err={row["err"]:.3f}{ceiling} '
                f'mos={row["mos"]:.2f}  "{text}" -> "{hypothesis}"'
            )
    return results


def summarize(rows: list[dict]) -> dict:
    stats = {
        "n": len(rows),
        "sim_mean": sum(r["sim"] for r in rows) / len(rows),
        "err_mean": sum(r["err"] for r in rows) / len(rows),
        "mos_mean": sum(r["mos"] for r in rows) / len(rows),
        "empty_draws": sum(r["empty_draws"] for r in rows),
    }
    human = [r["human_err"] for r in rows if "human_err" in r]
    if human:
        stats["human_err_mean"] = sum(human) / len(human)
    return stats


def write_markdown(path: Path, tag: str, backbone: str, all_rows: list[dict], per_category: dict[str, dict]) -> None:
    lines = [f"# M5 eval — {tag}", "", f"backbone: `{backbone}`", ""]
    lines.append("err = WER for pure-EN, loose romanized CER for code-mixed (approximate, compare runs only)")
    lines.append("human err = same metric on your own recording of the sentence -- the best a perfect TTS could score")
    lines.append("")
    lines.append("| category | n | SIM | err | human err | MOS |")
    lines.append("|---|---|---|---|---|---|")
    for category, s in per_category.items():
        human = f"{s['human_err_mean']:.3f}" if "human_err_mean" in s else "—"
        lines.append(
            f"| {category} | {s['n']} | {s['sim_mean']:.3f} | {s['err_mean']:.3f} | {human} | {s['mos_mean']:.2f} |"
        )
    lines.append("")

    for category in per_category:
        lines.append(f"## {category}")
        lines.append("")
        lines.append("| voice | text | sim | err | mos | hypothesis |")
        lines.append("|---|---|---|---|---|---|")
        for r in all_rows:
            if r["category"] == category:
                lines.append(
                    f"| {r['voice']} | {r['text']} | {r['sim']:.3f} | {r['err']:.3f} | {r['mos']:.2f} | {r['hypothesis']} |"
                )
        lines.append("")

    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="M5 eval: SIM / WER / MOS over pure-EN and code-mixed sentences.")
    parser.add_argument("--tag", required=True, help="results file name, e.g. stock_v1 or lora_v1")
    parser.add_argument("--voices", nargs="+", default=["jo", "dave"], help="profiles/<name>.pt to evaluate")
    parser.add_argument(
        "--refs", help="eval/refs/<name> to score against, when the profile isn't named after them (pritam_en -> pritam)"
    )
    parser.add_argument("--save-audio", action="store_true", help="write each synthesized clip to eval/results/audio/<tag>/")
    args = parser.parse_args()

    backbone = os.environ.get("RESONA_BACKBONE_PATH", "neuphonic/neutts-air-q4-gguf")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    audio_dir = None
    if args.save_audio:
        audio_dir = RESULTS_DIR / "audio" / args.tag
        audio_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for name in args.voices:
        print(f"Evaluating {name}...")
        all_rows.extend(eval_voice(name, audio_dir, args.refs))

    per_category = {
        category: summarize([r for r in all_rows if r["category"] == category]) for category in TEST_SENTENCES
    }
    for category, s in per_category.items():
        human = f" (you: {s['human_err_mean']:.3f})" if "human_err_mean" in s else ""
        print(
            f"{category}: sim={s['sim_mean']:.3f} err={s['err_mean']:.3f}{human} "
            f"mos={s['mos_mean']:.2f} empty_draws={s['empty_draws']}"
        )

    json_path = RESULTS_DIR / f"{args.tag}.json"
    md_path = RESULTS_DIR / f"{args.tag}.md"
    json_path.write_text(
        json.dumps(
            {"backbone": backbone, "voices": args.voices, "rows": all_rows, "per_category": per_category}, indent=2
        )
    )
    write_markdown(md_path, args.tag, backbone, all_rows, per_category)
    print(f"\nWrote {json_path} and {md_path}")
    if audio_dir is not None:
        print(f"Audio in {audio_dir}/")


if __name__ == "__main__":
    main()
