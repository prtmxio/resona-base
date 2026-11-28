import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

SR = 24000
PROFILES_DIR = Path(__file__).resolve().parents[2] / "resona_base" / "profiles"
OUT_PATH = Path(__file__).resolve().parents[1] / "eval" / "results" / "bench_tts_chunks.json"
REPEATS = 5

TEXTS = {
    "en-us": {
        2: ["Good morning.", "Thanks, friend.", "Sounds great.", "Not really.", "See you."],
        4: ["I missed you today.", "That was really funny.", "Let me think again.",
            "We should leave soon.", "It looks like rain."],
        6: ["I think we should try again.", "Did you eat anything yet today?",
            "The coffee here is surprisingly good.", "She said she would call later.",
            "Let's meet near the old bridge."],
        10: ["I was thinking we could walk to the market tomorrow.",
             "The movie was longer than I expected, but still enjoyable.",
             "Can you remind me what time the train leaves tonight?",
             "I tried cooking something new yesterday and it actually worked.",
             "It has been raining all week and I am tired."],
        16: ["I did not expect the day to turn out this well after such a rough start.",
             "We could stop by the bakery on the way home and pick up some fresh bread.",
             "When you get a moment, could you send me the notes from yesterday's long meeting please?",
             "My sister called this morning to say that she is coming to visit us next weekend.",
             "The weather was so nice that we decided to have lunch outside in the back garden."],
    },
    "hi-romanized": {
        2: ["Kaise ho?", "Thik hai.", "Chalo bhai.", "Kya hua?", "Bahut badhiya."],
        4: ["Mujhe bhookh lagi hai.", "Kal milte hain phir.", "Ye kaafi mazedaar tha.",
            "Wapas kab aaoge tum?", "Abhi thoda busy hoon."],
        6: ["Mujhe lagta hai hum late hain.", "Kya tumne aaj kuch khaya hai?",
            "Is baar chai main banata hoon.", "Wo kal shaam tak aa jayega.",
            "Mujhe ye gaana bahut pasand aaya."],
        10: ["Kal subah main jaldi market jaane ka soch raha hoon.",
             "Mujhe nahi pata ki wo der se kahan gayi hai.",
             "Film thodi lambi thi lekin mujhe phir bhi pasand aayi.",
             "Agar tumhe der ho rahi hai main akela chalta hoon.",
             "Aaj office mein kaam zyada tha isliye main thak gaya."],
        16: ["Mujhe lagta hai ki hum sabko ek baar saath baithkar is baare mein baat karni chahiye.",
             "Kal raat ko hum sab dost milkar bahar khaana khaane gaye aur humein bahut maza aaya.",
             "Agar tum thodi der ruk sako to main tumhe sab kuch araam se samjha deta hoon.",
             "Meri behen ne subah phone karke bataya ki wo agle hafte hamare ghar aa rahi hai.",
             "Baarish ki wajah se aaj hum bahar nahi ja paaye lekin ghar par bhi maza aaya."],
    },
}


def theil_sen(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    i, j = np.triu_indices(len(x), k=1)
    dx = x[j] - x[i]
    keep = dx != 0
    rho = float(np.median((y[j] - y[i])[keep] / dx[keep]))
    return float(np.median(y - rho * x)), rho


def bootstrap_ci(x: np.ndarray, y: np.ndarray, n: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    fits = np.array([theil_sen(x[idx], y[idx]) for idx in rng.integers(0, len(x), (n, len(x)))])
    o_lo, o_hi = np.percentile(fits[:, 0], [2.5, 97.5])
    r_lo, r_hi = np.percentile(fits[:, 1], [2.5, 97.5])
    return {"o_ci": [float(o_lo), float(o_hi)], "rho_ci": [float(r_lo), float(r_hi)]}


def fit(audio_s: np.ndarray, wall: np.ndarray) -> dict:
    o, rho = theil_sen(audio_s, wall)
    return {"o": o, "rho": rho, **bootstrap_ci(audio_s, wall), "n": len(wall)}


def edge_silence_ms(samples: np.ndarray, sr: int = SR) -> tuple[float, float]:
    frame = sr // 100
    n = len(samples) // frame
    frames = samples[: n * frame].reshape(n, frame)  # (T,) -> (n_frames, 10 ms)
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    voiced = np.flatnonzero(rms >= 0.02 * np.abs(samples).max())
    if len(voiced) == 0:
        return n * 10.0, n * 10.0
    return voiced[0] * 10.0, (n - 1 - voiced[-1]) * 10.0


def selftest() -> bool:
    rng = np.random.default_rng(1)
    audio_s = rng.uniform(0.5, 8.0, 200)
    wall = 0.3 + 0.5 * audio_s + rng.normal(0, 0.02, 200)
    wall[:8] += 5.0
    f = fit(audio_s, wall)
    print(f"fit o={f['o']:.3f} (true 0.3) rho={f['rho']:.3f} (true 0.5) o_ci={f['o_ci']} rho_ci={f['rho_ci']}")
    fit_ok = abs(f["o"] - 0.3) < 0.05 and abs(f["rho"] - 0.5) < 0.02
    ci_ok = f["o_ci"][0] <= 0.3 <= f["o_ci"][1] and f["rho_ci"][0] <= 0.5 <= f["rho_ci"][1]

    t = np.arange(int(0.5 * SR)) / SR
    tone = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    lead, trail = edge_silence_ms(np.concatenate([np.zeros(int(0.2 * SR)), tone, np.zeros(int(0.3 * SR))]))
    print(f"silence lead={lead:.0f}ms (true 200) trail={trail:.0f}ms (true 300)")
    sil_ok = abs(lead - 200) <= 10 and abs(trail - 300) <= 10
    ok = fit_ok and ci_ok and sil_ok
    print("PASS" if ok else f"FAIL fit={fit_ok} ci={ci_ok} silence={sil_ok}")
    return ok


def run(voice: str) -> None:
    from resona_base import VoiceProfile, synthesize

    profile = VoiceProfile.load(PROFILES_DIR / f"{voice}.pt")

    def call(text: str, language: str) -> tuple[float, np.ndarray | None]:
        t0 = time.perf_counter()
        try:
            samples = next(synthesize(text, profile, language))
        except ValueError:
            return time.perf_counter() - t0, None
        return time.perf_counter() - t0, samples

    for language, buckets in TEXTS.items():
        call(buckets[4][0], language)

    jobs = [(lang, b, text) for lang, buckets in TEXTS.items() for b, texts in buckets.items()
            for text in texts for _ in range(REPEATS)]
    random.Random(0).shuffle(jobs)

    rows = []
    for k, (language, bucket, text) in enumerate(jobs):
        wall, samples = call(text, language)
        row = {"language": language, "bucket": bucket, "words": len(text.split()), "text": text, "wall_s": wall}
        if samples is None:
            row["failed"] = True
        else:
            lead, trail = edge_silence_ms(samples)
            row.update(failed=False, audio_s=len(samples) / SR, lead_ms=lead, trail_ms=trail)
        rows.append(row)
        print(f"\r{k + 1}/{len(jobs)}", end="", flush=True)
    print()

    ok = [r for r in rows if not r["failed"]]
    audio_s = np.array([r["audio_s"] for r in ok])
    wall = np.array([r["wall_s"] for r in ok])
    fits = {"all": fit(audio_s, wall)}
    for language in TEXTS:
        sel = np.array([r["language"] == language for r in ok])
        fits[language] = fit(audio_s[sel], wall[sel])
    for r in ok:
        r["retry"] = bool(r["wall_s"] > 1.6 * (fits["all"]["o"] + fits["all"]["rho"] * r["audio_s"]))

    summary = []
    for language in TEXTS:
        for bucket in TEXTS[language]:
            rs = [r for r in rows if r["language"] == language and r["bucket"] == bucket]
            good = [r for r in rs if not r["failed"]]
            q1, med, q3 = np.percentile([r["wall_s"] for r in good], [25, 50, 75])
            summary.append({
                "language": language, "bucket": bucket, "n": len(rs), "failures": len(rs) - len(good),
                "wall_median": med, "wall_iqr": q3 - q1,
                "retries": sum(r["retry"] for r in good),
                "lead_ms_median": float(np.median([r["lead_ms"] for r in good])),
                "trail_ms_median": float(np.median([r["trail_ms"] for r in good])),
            })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"fits": fits, "summary": summary, "rows": rows}, indent=2))

    print(f"{'lang':<13}{'words':>6}{'wall med':>10}{'IQR':>8}{'retry':>6}{'lead':>7}{'trail':>7}{'fail':>5}")
    for s in summary:
        print(f"{s['language']:<13}{s['bucket']:>6}{s['wall_median']:>10.2f}{s['wall_iqr']:>8.2f}"
              f"{s['retries']:>6}{s['lead_ms_median']:>7.0f}{s['trail_ms_median']:>7.0f}{s['failures']:>5}")
    for name, f in fits.items():
        print(f"{name:<13} o={f['o']:.3f}s [{f['o_ci'][0]:.3f}, {f['o_ci'][1]:.3f}]  "
              f"rho={f['rho']:.3f} [{f['rho_ci'][0]:.3f}, {f['rho_ci'][1]:.3f}]  n={f['n']}")
    print(f"retries {sum(s['retries'] for s in summary)}  failures {sum(s['failures'] for s in summary)}")
    print(f"wrote {OUT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="fit synthesize wall = o + rho * audio_s per chunk")
    parser.add_argument("--voice", default="pritam", help="profile name under resona_base/profiles/")
    parser.add_argument("--selftest", action="store_true", help="check the fit/silence code on synthetic data")
    args = parser.parse_args()
    if args.selftest:
        ok = selftest()
        sys.stdout.flush()
        os._exit(0 if ok else 1)
    run(args.voice)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
