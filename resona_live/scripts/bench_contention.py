import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

SR = 24000
ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = ROOT.parent / "resona_base" / "profiles"
OUT_PATH = ROOT / "eval" / "results" / "bench_contention.json"
FAKE_OUT_PATH = ROOT / "eval" / "results" / "fake_bench_contention.json"
FIT_PATH = ROOT / "eval" / "results" / "bench_tts_chunks.json"
REPEATS = 10
PROMPT = [{"role": "user", "content": "Tell me about your weekend, what you did and how you felt about it."}]

TEXTS = [
    "I think we should try again tomorrow morning.",
    "The coffee here is surprisingly good, honestly.",
    "She said she would call us back later tonight.",
    "Let's meet near the old bridge after lunch.",
    "I was thinking we could walk to the market.",
    "That movie was longer than I expected, but fun.",
]


llm_active = threading.Event()


def fake_synth(text, profile, language="en-us"):
    audio_s = len(text) / 30
    work = 0.01 + 0.05 * audio_s
    while work > 0:
        slow = 1.5 if os.environ.get("FAKE_B_SLOW") and llm_active.is_set() else 1.0
        time.sleep(0.005)
        work -= 0.005 / slow
    yield np.zeros(int(audio_s * SR), dtype=np.float32)


def fake_generate(messages):
    if os.environ.get("FAKE_LLM_DIES") and threading.current_thread() is not threading.main_thread():
        raise RuntimeError("fake llm died")
    llm_active.set()
    try:
        for i in range(3):
            time.sleep(0.05)
            yield f"This is fake sentence number {i} of the reply."
    finally:
        llm_active.clear()


def run_synth(synth, profile, text: str) -> tuple[float, float] | None:
    t0 = time.perf_counter()
    try:
        arrays = [np.asarray(a, dtype=np.float32) for a in synth(text, profile, "en-us")]
    except ValueError:
        return None
    wall = time.perf_counter() - t0
    if not arrays:
        return None
    return wall, sum(len(a) for a in arrays) / SR


def drain_llm(generate, stop: threading.Event, counts: dict) -> None:
    while not stop.is_set():
        for sentence in generate(list(PROMPT)):
            counts["sentences"] += 1
            counts["words"] += len(sentence.split())
            if stop.is_set():
                return


def run_b(synth, generate, profile, text: str) -> tuple[tuple[float, float] | None, dict]:
    counts = {"sentences": 0, "words": 0}
    stop = threading.Event()
    go = threading.Barrier(2)

    def llm():
        go.wait()
        try:
            drain_llm(generate, stop, counts)
        except Exception as e:
            counts["error"] = repr(e)

    thread = threading.Thread(target=llm, daemon=True)
    thread.start()
    try:
        go.wait()
        result = run_synth(synth, profile, text)
    finally:
        stop.set()
        thread.join()
    return result, counts


def stats(ratios: list[float]) -> dict:
    q1, med, q3 = np.percentile(ratios, [25, 50, 75])
    return {"median": float(med), "iqr": float(q3 - q1), "q1": float(q1), "q3": float(q3),
            "min": float(min(ratios)), "max": float(max(ratios)), "n": len(ratios)}


def retry_threshold(rows: list[dict], fake: bool):
    if FIT_PATH.exists() and not fake:
        f = json.loads(FIT_PATH.read_text())["fits"]["all"]
        return lambda r: r["wall_s"] > 1.6 * (f["o"] + f["rho"] * r["audio_s"]), "bench_tts_chunks fit"
    med = float(np.median([r["ratio"] for r in rows if r["cond"] == "A"]))
    return lambda r: r["ratio"] > 1.6 * med, "1.6x median of A" + (" (fake: fit not applied)" if fake else "")


def bootstrap_median_ci(values: list[float]) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    meds = np.median(rng.choice(values, size=(1000, len(values))), axis=1)  # (n,) -> (1000, n) -> (1000,)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(lo), float(hi)


def paired_ratios(rows: list[dict]) -> list[float]:
    ratios = {(r["cond"], r["rep"], r["text_idx"]): r["ratio"] for r in rows if r["valid"] and not r["failed"]}
    return [ratios[("B", rep, k)] / ratios[("A", rep, k)]
            for cond, rep, k in sorted(ratios) if cond == "A" and ("B", rep, k) in ratios]


def verdict(pairs: list[float]) -> tuple[str, dict]:
    if not pairs:
        return "invalid: no valid paired rows", {}
    med = float(np.median(pairs))
    lo, hi = bootstrap_median_ci(pairs)
    stat = {"median_ratio": med, "ci95": [lo, hi], "n_pairs": len(pairs)}
    if lo <= 1.0 <= hi and abs(med - 1) <= 0.05:
        return "within noise", stat
    if lo > 1.0:
        return f"B slower by {100 * (med - 1):.0f}%", stat
    if hi < 1.0:
        return f"B faster by {100 * (1 - med):.0f}%", stat
    return "inconclusive (CI contains 1.0 but median ratio is more than 5% off)", stat


def run(voice: str, fake: bool, out: Path, repeats: int) -> None:
    if fake:
        synth, generate, profile = fake_synth, fake_generate, None
    else:
        from resona_base import VoiceProfile, generate, synthesize as synth

        profile = VoiceProfile.load(PROFILES_DIR / f"{voice}.pt")
    run_synth(synth, profile, TEXTS[0])
    list(generate(list(PROMPT)))

    rows = []
    for rep in range(repeats):
        for k, text in enumerate(TEXTS):
            for cond in "AB" if (rep * len(TEXTS) + k) % 2 == 0 else "BA":
                counts = {"sentences": 0, "words": 0}
                if cond == "A":
                    result = run_synth(synth, profile, text)
                else:
                    result, counts = run_b(synth, generate, profile, text)
                valid = "error" not in counts and (cond == "A" or counts["sentences"] > 0)
                row = {"cond": cond, "rep": rep, "text_idx": k, "failed": result is None, "valid": valid, **counts}
                if result is not None:
                    row.update(wall_s=result[0], audio_s=result[1], ratio=result[0] / result[1])
                rows.append(row)
        print(f"\rrepeat {rep + 1}/{repeats}", end="", flush=True)
    print()

    invalid_b = sum(not r["valid"] for r in rows)
    if invalid_b:
        print(f"WARNING: {invalid_b} B rows invalid (LLM thread raised or produced 0 sentences); excluded from the verdict")
    good = [r for r in rows if not r["failed"] and r["valid"]]
    is_retry, retry_rule = retry_threshold(good, fake)
    summary = {}
    for cond in "AB":
        rs = [r for r in good if r["cond"] == cond]
        summary[cond] = {
            **(stats([r["ratio"] for r in rs]) if rs else {"median": float("nan"), "iqr": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0}),
            "failures": sum(r["failed"] for r in rows if r["cond"] == cond),
            "retry_suspected": sum(is_retry(r) for r in rs),
        }
    summary["B"]["invalid"] = invalid_b
    b_rows = [r for r in rows if r["cond"] == "B" and r["valid"]]
    summary["B"]["llm_sentences_per_call"] = float(np.mean([r["sentences"] for r in b_rows])) if b_rows else 0.0
    summary["B"]["llm_words_per_call"] = float(np.mean([r["words"] for r in b_rows])) if b_rows else 0.0
    text, paired = verdict(paired_ratios(rows))
    result = {"verdict": text, "paired": paired, "retry_rule": retry_rule,
              "fake": fake, "summary": summary, "rows": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    if fake:
        print("FAKE: sleep-based stand-ins, numbers are not measurements")
    print("wall/audio_s per synthesize call (pooled, descriptive only; lower is better)")
    print(f"{'cond':<6}{'median':>8}{'IQR':>8}{'min':>8}{'max':>8}{'n':>5}{'retry?':>8}{'fail':>6}")
    for cond, label in (("A", "alone"), ("B", "w/LLM")):
        s = summary[cond]
        print(f"{label:<6}{s['median']:>8.3f}{s['iqr']:>8.3f}{s['min']:>8.3f}{s['max']:>8.3f}"
              f"{s['n']:>5}{s['retry_suspected']:>8}{s['failures']:>6}")
    b = summary["B"]
    print(f"LLM during B: {b['llm_sentences_per_call']:.1f} sentences, {b['llm_words_per_call']:.1f} words "
          f"per TTS call (words as token proxy); retry rule: {retry_rule}")
    if paired:
        print(f"paired B/A wall/audio_s per (rep, text): median {paired['median_ratio']:.3f}, 95% CI "
              f"[{paired['ci95'][0]:.3f}, {paired['ci95'][1]:.3f}], n={paired['n_pairs']} "
              f"(bootstrap 1000 resamples; order alternates ABBA)")
    print(f"verdict: {result['verdict']}")
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="does TTS slow down while the LLM generates?")
    parser.add_argument("--voice", default="pritam", help="profile name under resona_base/profiles/")
    parser.add_argument("--fake", action="store_true", help="no models: sleep-based stand-ins")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run(args.voice, args.fake, args.out or (FAKE_OUT_PATH if args.fake else OUT_PATH), 2 if args.fake else REPEATS)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
