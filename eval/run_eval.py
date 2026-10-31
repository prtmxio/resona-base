import json
from pathlib import Path

import librosa
import numpy as np

from mos import naturalness
from sim import speaker_similarity
from synth_wer import synth_wer

from resona_base import VoiceProfile, synthesize, transcribe

PROFILES_DIR = Path("profiles")
SAMPLES_DIR = Path("vendor/neutts-air/samples")
RESULTS_DIR = Path("eval/results")

VOICES = ["jo", "dave"]

TEST_SENTENCES = [
    "Hello, how are you today?",
    "What time does the train leave?",
    "I'll meet you at seven thirty tomorrow.",
    "My friend Priya is coming over this weekend.",
    "After finishing the report, she grabbed her coat, locked the door, and walked out into the cold evening air.",
    "That's absolutely incredible, I can't believe it worked!",
]

TTS_SR = 24000
REF_SR = 16000


def eval_voice(name: str) -> list[dict]:
    profile = VoiceProfile.load(PROFILES_DIR / f"{name}.pt")
    ref_audio, _ = librosa.load(SAMPLES_DIR / f"{name}.wav", sr=REF_SR, mono=True)

    results = []
    for text in TEST_SENTENCES:
        syn_audio = np.concatenate(list(synthesize(text, profile)))

        hypothesis = transcribe(syn_audio, TTS_SR)
        wer = synth_wer(text, hypothesis)
        sim = speaker_similarity(ref_audio, REF_SR, syn_audio, TTS_SR)
        mos = naturalness(syn_audio, TTS_SR)

        results.append(
            {"voice": name, "text": text, "hypothesis": hypothesis, "sim": sim, "wer": wer, "mos": mos}
        )
        print(f'  [{name}] sim={sim:.3f} wer={wer:.3f} mos={mos:.2f}  "{text}"')
    return results


def summarize(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "sim_mean": sum(r["sim"] for r in rows) / len(rows),
        "wer_mean": sum(r["wer"] for r in rows) / len(rows),
        "mos_mean": sum(r["mos"] for r in rows) / len(rows),
    }


def write_markdown(path: Path, all_rows: list[dict], overall: dict, per_voice: dict[str, dict]) -> None:
    lines = ["# M5 Baseline — stock NeuTTS (resona_base v0)", ""]
    lines.append("| category | n | SIM | WER | MOS |")
    lines.append("|---|---|---|---|---|")
    lines.append(
        f"| pure-EN | {overall['n']} | {overall['sim_mean']:.3f} | {overall['wer_mean']:.3f} | {overall['mos_mean']:.2f} |"
    )
    lines.append("| pure-HI | — | blocked — needs language param on synthesize()/transcribe(), revisit at M6 |||")
    lines.append("| code-mixed | — | blocked — needs language param on synthesize()/transcribe(), revisit at M6 |||")
    lines.append("")

    for name, stats in per_voice.items():
        lines.append(f"## {name}")
        lines.append(f"SIM {stats['sim_mean']:.3f} · WER {stats['wer_mean']:.3f} · MOS {stats['mos_mean']:.2f}")
        lines.append("")
        lines.append("| text | sim | wer | mos | hypothesis |")
        lines.append("|---|---|---|---|---|")
        for r in all_rows:
            if r["voice"] == name:
                lines.append(f"| {r['text']} | {r['sim']:.3f} | {r['wer']:.3f} | {r['mos']:.2f} | {r['hypothesis']} |")
        lines.append("")

    path.write_text("\n".join(lines))


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    per_voice: dict[str, dict] = {}

    for name in VOICES:
        print(f"Evaluating {name}...")
        rows = eval_voice(name)
        all_rows.extend(rows)
        per_voice[name] = summarize(rows)

    overall = summarize(all_rows)
    print(f"\noverall: sim={overall['sim_mean']:.3f} wer={overall['wer_mean']:.3f} mos={overall['mos_mean']:.2f}")

    (RESULTS_DIR / "baseline_v0.json").write_text(
        json.dumps(
            {
                "rows": all_rows,
                "per_voice": per_voice,
                "overall": overall,
                "hi": "blocked - needs language param, revisit at M6",
                "code_mixed": "blocked - needs language param, revisit at M6",
            },
            indent=2,
        )
    )
    write_markdown(RESULTS_DIR / "baseline_v0.md", all_rows, overall, per_voice)
    print(f"\nWrote {RESULTS_DIR / 'baseline_v0.json'} and {RESULTS_DIR / 'baseline_v0.md'}")


if __name__ == "__main__":
    main()
