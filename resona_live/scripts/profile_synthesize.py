import cProfile
import json
import os
import pstats
import random
import statistics as st
import sys
import time
from pathlib import Path

SR = 24000
PROFILES_DIR = Path(__file__).resolve().parents[2] / "resona_base" / "profiles"
OUT_PATH = Path(__file__).resolve().parents[1] / "eval" / "results" / "profile_synthesize.json"
REPEATS = 5
SEED = 0

SENTENCES = {
    4: ["I missed you today.", "That was really funny."],
    6: ["I think we should try again.", "She said she would call later."],
    10: ["I was thinking we could walk to the market tomorrow.",
         "The movie was longer than I expected, but still enjoyable."],
}

# (file suffix, function name) -> stage; cumulative time is read from the per-call profile
STAGES = {
    "phonemize": ("neutts/phonemizers.py", "phonemize"),
    "backbone": ("resona_base/tts.py", "_generate"),
    "codec": ("neucodec/model.py", "decode_code"),
    "watermark": ("perth_watermarker.py", "apply_watermark"),
}
TOKEN_FN = ("llama_cpp/_internals.py", "sample")


def lookup(stats, spec):
    suffix, name = spec
    ct = nc = 0
    for (path, _, fn), (_, n, _, cum, _) in stats.stats.items():
        if fn == name and path.endswith(suffix):
            ct += cum
            nc += n
    return ct, nc


def run(texts, profile, profiled):
    from resona_base import synthesize

    rows = []
    for words, text in texts:
        pr = cProfile.Profile() if profiled else None
        t0 = time.perf_counter()
        if pr:
            pr.enable()
        wav = next(synthesize(text, profile, "en-us"))
        if pr:
            pr.disable()
        row = {"words": words, "wall_s": time.perf_counter() - t0, "audio_s": len(wav) / SR}
        if pr:
            stats = pstats.Stats(pr)
            for k, spec in STAGES.items():
                row[f"{k}_s"], n = lookup(stats, spec)
                if k == "backbone":
                    row["attempts"] = n
            row["tokens"] = lookup(stats, TOKEN_FN)[1]
            row["other_s"] = row["wall_s"] - sum(row[f"{k}_s"] for k in STAGES)
        rows.append(row)
    return rows


def med(rows, key):
    return st.median(r[key] for r in rows) if rows else float("nan")


def main():
    from resona_base import VoiceProfile, synthesize

    profile = VoiceProfile.load(PROFILES_DIR / "pritam.pt")
    texts = [(w, t) for w, ts in SENTENCES.items() for t in ts for _ in range(REPEATS)]
    random.Random(SEED).shuffle(texts)
    next(synthesize("Warming up the model now.", profile, "en-us"))

    prof = run(texts, profile, True)
    plain = run(texts, profile, False)
    for i, (p, u) in enumerate(zip(prof, plain)):
        p["bucket"] = i
    json.dump({"profiled": prof, "unprofiled": plain}, open(OUT_PATH, "w"), indent=1)

    stage_keys = [f"{k}_s" for k in STAGES] + ["other_s"]
    print("\nper-stage median seconds (profiled pass), share of wall")
    print(f"{'group':10s} {'n':>3s} {'wall':>7s} " + " ".join(f"{k[:-2]:>16s}" for k in stage_keys))
    for name, sel in [("1 attempt", [r for r in prof if r["attempts"] == 1]),
                      (">=2 att.", [r for r in prof if r["attempts"] >= 2])]:
        wall = med(sel, "wall_s")
        cells = " ".join(f"{med(sel, k):7.3f} ({100 * med(sel, k) / wall:4.0f}%)" for k in stage_keys)
        print(f"{name:10s} {len(sel):3d} {wall:7.3f} {cells}")

    print("\nattempts per call (calls with 1/2/3+)")
    for w in [None, *SENTENCES]:
        sel = [r for r in prof if w is None or r["words"] == w]
        c = [sum(r["attempts"] == a for r in sel) for a in (1, 2)] + [sum(r["attempts"] >= 3 for r in sel)]
        print(f"{'all' if w is None else f'{w} words':8s} {c}")

    one = [r for r in prof if r["attempts"] == 1]
    multi = [r for r in prof if r["attempts"] >= 2]
    print(f"\nprofiled median wall: 1-attempt {med(one, 'wall_s'):.3f}s, multi {med(multi, 'wall_s'):.3f}s")
    print(f"unprofiled median wall (all, attempts unknown): {med(plain, 'wall_s'):.3f}s; "
          f"profiled all: {med(prof, 'wall_s'):.3f}s; "
          f"profiler inflation (sum wall): {sum(r['wall_s'] for r in prof) / sum(r['wall_s'] for r in plain):.2f}x")
    print(f"median tokens/attempt: {st.median(r['tokens'] / r['attempts'] for r in prof):.0f}; "
          f"median backbone s/attempt: {st.median(r['backbone_s'] / r['attempts'] for r in prof):.3f}")
    print(f"median codec+watermark s/attempt: "
          f"{st.median((r['codec_s'] + r['watermark_s']) / r['attempts'] for r in prof):.3f}")
    if multi:
        extra = st.median(r["wall_s"] / r["attempts"] for r in multi)
        print(f"median wall per attempt in multi-attempt calls (cost of one rejected attempt): {extra:.3f}s")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
