import argparse
import asyncio
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from resona_live.frames import MIC_SR, TTS_SR, AudioIn, LLMText, Transcript, TTSAudio, TurnEnd
from resona_live.pipeline import Pipeline
from resona_live.processors.asr import ASR
from resona_live.processors.llm import LLM
from resona_live.processors.source import BLOCK, ClipSource
from resona_live.processors.speaker import MIN_GAP, SimSpeaker, Speaker
from resona_live.processors.tts import TTS
from resona_live.processors.turn import MAX_S, Turn

ROOT = Path(__file__).resolve().parents[1]
REFS_DIR = ROOT.parent / "resona_base" / "eval" / "refs" / "pritam"
PROFILES_DIR = ROOT.parent / "resona_base" / "profiles"
RESULTS_DIR = ROOT / "eval" / "results"
DEFAULT_CLIPS = [f"pure-EN_{i}" for i in range(5)]
SPEECH_RMS = 0.01
BASELINE_MS = 3374
MODELLED_WAIT_MS = 900
REPLY_TIMEOUT_S = 90
FIT_PATH = RESULTS_DIR / "bench_tts_chunks.json"
OVERHEAD_SPLIT_S = 0.4


def fake_fns() -> dict:
    def synth(text, profile, language="en-us"):
        audio_s = len(text) / 120
        time.sleep(0.05 + 0.8 * audio_s)
        yield np.zeros(int(audio_s * TTS_SR), dtype=np.float32)

    def generate(messages):
        for s in ("Well, I think we should go to the market today, and then we can cook dinner together.",
                  "That sounds like a plan, so let me know when you are ready."):
            time.sleep(0.05)
            yield s

    return {"turn": lambda audio, sr: len(audio) >= 1.4 * MIC_SR, "asr": lambda audio, sr, lang: "hello how are you doing today",
            "llm": generate, "tts": synth}


def fake_clips(n: int = 2) -> list[np.ndarray]:
    t = np.arange(int(0.6 * MIC_SR)) / MIC_SR
    speech = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)  # (T,) float32
    return [np.concatenate([speech, np.zeros(int(0.6 * MIC_SR), np.float32)]) for _ in range(n)]  # (T,) -> (T + 0.6*MIC_SR,)


def load_clips(names: list[str]) -> list[np.ndarray]:
    import soundfile as sf

    clips = []
    for name in names:
        audio, sr = sf.read(REFS_DIR / f"{name}.wav", dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # (T, C) -> (T,)
        if sr != MIC_SR:
            g = math.gcd(MIC_SR, sr)
            audio = resample_poly(audio, MIC_SR // g, sr // g).astype(np.float32)  # (T,) float64 -> (T*16000/sr,) float32
        clips.append(audio)
    return clips


def speech_end_block(clip: np.ndarray) -> int:
    rms = [np.sqrt(np.mean(clip[i : i + BLOCK] ** 2)) for i in range(0, len(clip), BLOCK)]
    loud = [i for i, r in enumerate(rms) if r > SPEECH_RMS]
    if not loud:
        raise ValueError(f"clip is silent (no block above rms {SPEECH_RMS})")
    return max(loud)


def warmup(fns: dict, profile) -> None:
    zeros = np.zeros(MIC_SR, dtype=np.float32)  # 1 s of silence, (16000,)
    fns["turn"](zeros, MIC_SR)
    fns["asr"](zeros, MIC_SR, None)
    list(fns["llm"]([{"role": "user", "content": "hi"}]))
    list(fns["tts"]("Hello there.", profile, "en-us"))


def real_fns() -> dict:
    from resona_base import generate, is_turn_complete, synthesize, transcribe

    return {"turn": is_turn_complete, "asr": transcribe, "llm": generate, "tts": synthesize}


def tap(proc, fn) -> None:
    orig = proc.push

    async def push(frame):
        fn(frame)
        await orig(frame)

    proc.push = push


def sentence_starts(pieces: list[str], sentences: list[str]) -> set[int]:
    starts, si, acc = set(), 0, ""
    for i, p in enumerate(pieces):
        while si < len(sentences) and not sentences[si].split():
            si += 1
        if not acc:
            starts.add(i)
        acc = f"{acc} {p}" if acc else p
        if si < len(sentences) and acc == " ".join(sentences[si].split()):
            si, acc = si + 1, ""
    return starts


async def run_once(mode, clips, pools, fns, profile, args, early=False) -> list[dict]:
    gate = asyncio.Event()
    gate.set()
    events: list[tuple] = []
    state = {"block": 0, "end_block": 0, "n_audio": 0}

    def add(name, turn, info=None):
        events.append((time.perf_counter(), name, turn, info))

    src = ClipSource(gate, speed=8.0 if args.fake else 1.0)
    turn = Turn(pools["turn"], fn=fns.get("turn"), pause=early)
    asr = ASR(pools["asr"], fn=fns.get("asr"), early=early)
    llm = LLM(pools["llm"], fn=fns.get("llm"), chunk=mode == "chunk",
              target_chars=args.target_chars, min_words=args.min_words)
    tts = TTS(pools["tts"], profile, "en-us", fn=fns.get("tts"))
    if args.sink == "sim":
        speaker = SimSpeaker(gate)
    else:
        from resona_live.audio import select_audio_device

        speaker = Speaker(gate, device=select_audio_device())

    def on_source(frame):
        if isinstance(frame, AudioIn):
            if state["block"] == state["end_block"]:
                add("speech_end", frame.turn)
            state["block"] += 1

    tap(src, on_source)
    turn_done = asyncio.Event()

    def on_turn(frame):
        if isinstance(frame, TurnEnd):
            add("turn_end", frame.turn, len(frame.samples))
            turn_done.set()

    tap(turn, on_turn)
    tap(asr, lambda f: add("transcript", f.turn, f.text) if isinstance(f, Transcript) else None)
    tap(llm, lambda f: add("llm_text", f.turn, f.text) if isinstance(f, LLMText) else None)
    tap(tts, lambda f: add("tts_audio", f.turn, len(f.samples)) if isinstance(f, TTSAudio) else None)

    llm_fn = llm.fn

    def traced_generate(messages):
        for s in llm_fn(messages):
            add("sentence", src.turn, s)
            yield s

    llm.fn = traced_generate
    render = tts._render

    def traced_render(text):
        samples = None
        try:
            samples = render(text)
        finally:
            add("render", src.turn, (text, samples is not None))
        return samples

    tts._render = traced_render
    process = speaker.process

    async def counted_process(frame):
        if isinstance(frame, TTSAudio):
            state["n_audio"] += 1
        async for out in process(frame):
            yield out

    speaker.process = counted_process
    add_gap = speaker._add_gap

    def traced_add_gap(samples):
        if samples > MIN_GAP:
            add("gap", src.turn, state["n_audio"] - 1)
        add_gap(samples)

    speaker._add_gap = traced_add_gap

    task = asyncio.create_task(Pipeline(src, turn, asr, llm, tts, speaker).run())
    spec = []
    try:
        for i, clip in enumerate(clips):
            before = (asr.spec_hits, asr.spec_misses, asr.spec_skipped)
            llm.messages = []
            state.update(block=0, end_block=speech_end_block(clip), n_audio=0)
            turn_done.clear()
            await src.play(clip, until=turn_done)
            deadline = time.perf_counter() + REPLY_TIMEOUT_S
            while len(speaker.replies) <= i:
                if task.done():
                    task.result()
                if time.perf_counter() > deadline:
                    raise TimeoutError(f"no reply_end for clip {i}")
                await asyncio.sleep(0.01)
            spec.append(dict(zip(("spec_hits", "spec_misses", "spec_skipped"),
                                 (a - b for a, b in zip((asr.spec_hits, asr.spec_misses, asr.spec_skipped), before)))))
    finally:
        task.cancel()
    return [{**turn_row(mode, i, events, speaker.replies[i]), **spec[i]} for i in range(len(clips))]


def turn_row(mode: str, turn: int, events: list[tuple], reply: dict) -> dict:
    ev = [e for e in events if e[2] == turn]

    def first(name):
        return next((t for t, n, _, _ in ev if n == name), None)

    def all_info(name):
        return [info for _, n, _, info in ev if n == name]

    t_speech, t_turn, t_asr, t_llm, t_tts = (first(n) for n in ("speech_end", "turn_end", "transcript", "llm_text", "tts_audio"))
    t_audio = reply["first_audio"]
    turn_samples = next((info for _, n, _, info in ev if n == "turn_end"), None)
    stamps = [t_speech, t_turn, t_asr, t_llm, t_tts, t_audio]
    stages = None
    wait_ms = (t_turn - t_speech) * 1000 if t_turn is not None and t_speech is not None else None
    capped = bool((turn_samples or 0) >= MAX_S * MIC_SR or (wait_ms or 0) >= MAX_S * 1000 - BLOCK / MIC_SR * 1000)
    if all(s is not None for s in stamps):
        stages = {k: (b - a) * 1000 for k, a, b in
                  zip(("wait", "asr", "llm", "tts", "output"), stamps, stamps[1:])}
    renders = all_info("render")
    pieces = [t for t, _ in renders]
    ok_idx = [i for i, (_, ok) in enumerate(renders) if ok]
    starts = sentence_starts(pieces, all_info("sentence"))
    kinds = []
    for k in all_info("gap"):
        boundary = 0 <= k < len(ok_idx) and ok_idx[k] in starts
        kinds.append("boundary" if boundary else "mid")
    sentences = all_info("sentence")
    first_sentence = sentences[0] if sentences else ""
    heard = (all_info("transcript") or [""])[0]
    return {
        "mode": mode, "turn": turn,
        "heard": heard, "heard_chars": len(heard), "heard_words": len(heard.split()),
        "first_sentence_chars": len(first_sentence), "first_sentence_words": len(first_sentence.split()),
        "n_sentences": len(sentences), "early_turn_end": bool(stages and stages["wait"] < 0), "truncated": False,
        "capped": capped,
        "post_turn_ms": (t_audio - t_turn) * 1000 if t_audio is not None and t_turn is not None else None,
        "wait_ms": wait_ms,
        "ttfa_ms": (t_audio - t_speech) * 1000 if t_audio is not None and t_speech is not None else None,
        "stages_ms": stages,
        "chunk_chars": [len(p) for p in pieces], "n_chunks": len(pieces),
        "tts_failures": sum(not ok for _, ok in renders),
        "gaps_ms": reply["gaps_ms"], "n_gaps": reply["n_gaps"], "gap_kinds": kinds,
        "underflows": reply["underflows"],
    }


def mode_order(modes: list[str], rep: int) -> list[str]:
    return modes if rep % 2 == 0 else modes[::-1]


def bootstrap_median_ci(values: list[float]) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    meds = np.median(rng.choice(values, size=(1000, len(values))), axis=1)  # (n,) -> (1000, n) -> (1000,)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(lo), float(hi)


def paired_diffs(rows: list[dict]) -> list[float]:
    by = {(r["mode"], r["turn"], r["rep"]): r["post_turn_ms"] for r in rows if r["post_turn_ms"] is not None}
    keys = sorted({(t, rep) for m, t, rep in by if m == "chunk"})
    return [by[("chunk", t, rep)] - by[("sentence", t, rep)] for t, rep in keys if ("sentence", t, rep) in by]


PAIRED_METRICS = {
    "post_turn_ms": lambda r: r["post_turn_ms"],
    "tts_stage_ms": lambda r: (r["stages_ms"] or {}).get("tts"),
    "gap_total_ms": lambda r: sum(r["gaps_ms"]),
}


def paired_pools_diffs(rows: list[dict], metric: str) -> list[float]:
    by = {(r["pools"], r["turn"], r["rep"]): v for r in rows if (v := PAIRED_METRICS[metric](r)) is not None}
    keys = sorted({(t, rep) for p, t, rep in by if p == "shared"})
    return [by[("shared", t, rep)] - by[("separate", t, rep)] for t, rep in keys if ("separate", t, rep) in by]


EARLY_METRICS = {
    "ttfa_ms": lambda r: None if r["capped"] else r["ttfa_ms"],
    "wait_ms": lambda r: None if r["capped"] else r["wait_ms"],
    "post_turn_ms": lambda r: r["post_turn_ms"],
    "asr_stage_ms": lambda r: (r["stages_ms"] or {}).get("asr"),
}


def paired_early_diffs(rows: list[dict], metric: str) -> list[float]:
    by = {(r["early"], r["turn"], r["rep"]): v for r in rows if (v := EARLY_METRICS[metric](r)) is not None}
    keys = sorted({(t, rep) for e, t, rep in by if e})
    return [by[(True, t, rep)] - by[(False, t, rep)] for t, rep in keys if (False, t, rep) in by]


def text_differs(rows: list[dict]) -> tuple[int, list[tuple]]:
    by = {(r["early"], r["turn"], r["rep"]): r["heard"] for r in rows}
    pairs = [(t, rep, by[(True, t, rep)], by[(False, t, rep)]) for e, t, rep in sorted(by) if e and (False, t, rep) in by]
    return len(pairs), [p for p in pairs if p[2] != p[3]]


def make_pools(kind: str) -> dict:
    pools = {k: ThreadPoolExecutor(max_workers=1) for k in ("turn", "asr", "llm", "tts")}
    if kind == "shared":
        pools["tts"] = pools["llm"]
    return pools


def flag_truncated(rows: list[dict]) -> None:
    longest: dict[int, int] = {}
    for r in rows:
        longest[r["turn"]] = max(longest.get(r["turn"], 0), r["heard_words"])
    for r in rows:
        r["truncated"] = r["heard_words"] < 0.6 * longest[r["turn"]]


def fixed_overhead() -> tuple[float, list[float]] | None:
    if not FIT_PATH.exists():
        return None
    fit = json.loads(FIT_PATH.read_text())["fits"]["all"]
    return fit["o"], fit["o_ci"]


def ttfa_targets(fit: tuple[float, list[float]] | None) -> list[int]:
    if fit is None:
        return [2400, 2700]
    return [2700 if fit[0] > OVERHEAD_SPLIT_S else 2400]


def pct(values: list[float], qs=(25, 50, 75)) -> list[float]:
    return [float(x) for x in np.percentile(values, qs)] if values else [float("nan")] * len(qs)


def aggregate(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["post_turn_ms"] is not None]
    post = [r["post_turn_ms"] for r in ok]
    uncapped = [r for r in rows if not r["capped"]]
    waits = [r["wait_ms"] for r in uncapped if r["wait_ms"] is not None]
    ttfas = [r["ttfa_ms"] for r in uncapped if r["ttfa_ms"] is not None]
    gaps = [g for r in rows for g in r["gaps_ms"]]
    q1, med, q3 = pct(post)
    staged = [r["stages_ms"] for r in ok if r["stages_ms"]]
    stages = {k: float(np.median([st[k] for st in staged])) for k in ("asr", "llm", "tts", "output")} if staged else {}
    return {
        "turns": len(rows), "turns_with_audio": len(ok), "capped": sum(r["capped"] for r in rows),
        "post_turn_median": med, "post_turn_iqr": q3 - q1, "post_turn_min": min(post, default=float("nan")),
        "post_turn_max": max(post, default=float("nan")), "stage_median_ms": stages,
        "uncapped_wait_median_ms": pct(waits)[1], "uncapped_ttfa_median_ms": pct(ttfas)[1], "uncapped_n": len(uncapped),
        "uncapped_post_turn_median_ms": pct([r["post_turn_ms"] for r in uncapped if r["post_turn_ms"] is not None])[1],
        "chunks_per_reply_median": float(np.median([r["n_chunks"] for r in rows])),
        "gaps_per_turn_median": float(np.median([r["n_gaps"] for r in rows])),
        "gap_median_ms": pct(gaps)[1] if gaps else 0.0, "gap_p90_ms": pct(gaps, (90,))[0] if gaps else 0.0, "gap_max_ms": max(gaps, default=0.0),
        "gap_total_per_turn_median_ms": float(np.median([sum(r["gaps_ms"]) for r in rows])),
        "gaps_mid": sum(k == "mid" for r in rows for k in r["gap_kinds"]),
        "gaps_boundary": sum(k == "boundary" for r in rows for k in r["gap_kinds"]),
        "underflows": sum(r["underflows"] for r in rows),
        "tts_failures": sum(r["tts_failures"] for r in rows),
    }


def dod_lines(agg: dict, targets: list[int]) -> list[str]:
    def line(label, ok):
        return f"  [{'n/a ' if ok is None else 'PASS' if ok else 'FAIL'}] {label}"

    s, c = agg.get("sentence"), agg.get("chunk")
    lines = []
    if c and s:
        for t in targets:
            lines.append(line(f"chunk median post-turn {c['post_turn_median']:.0f} ms <= {t}", c["post_turn_median"] <= t))
        lines.append(line(f"chunk {s['post_turn_median'] - c['post_turn_median']:.0f} ms below sentence post-turn (>= 800)",
                          s["post_turn_median"] - c["post_turn_median"] >= 800))
        extra = c["gap_total_per_turn_median_ms"] - s["gap_total_per_turn_median_ms"]
        lines.append(line(f"median total gap/turn +{extra:.0f} ms vs sentence (<= 300)", extra <= 300))
    else:
        lines.append(line("chunk vs sentence checks need --mode both", None))
    if c:
        lines.append(line(f"chunk median gap {c['gap_median_ms']:.0f} ms <= 300", c["gap_median_ms"] <= 300))
    if s:
        dev = 100 * (s["post_turn_median"] / BASELINE_MS - 1)
        lines.append(line(f"sentence post-turn median {s['post_turn_median']:.0f} ms vs {BASELINE_MS} ms "
                          f"({dev:+.0f}%, within +-15%)", abs(dev) <= 15))
    return lines


def report(agg: dict, rows: dict[str, list[dict]], args) -> dict:
    print(f"\nrun_l1 mode={args.mode} pools={args.pools} early_asr={args.early_asr} sink={args.sink} target_chars={args.target_chars} "
          f"min_words={args.min_words} repeats={args.repeats}" + ("  [FAKE: numbers are not measurements]" if args.fake else ""))
    print("measured: post-turn latency (first audio minus TurnEnd emission, the headline), stage times, gaps "
          "(perf_counter on this machine; end-of-turn wait is the real wait through ClipSource blocks and is_turn_complete, not modelled).")
    print("note: the old baseline (measure_latency.py) added a modelled end-of-turn wait even for clips Smart Turn never "
          "completes; this run measures it and reports capped turns separately.")
    if args.sink == "sim":
        print("sim sink: gaps are arrival vs modelled playback end; first audio is the modelled start.")
    print(f"estimate: {BASELINE_MS} ms sentence post-turn baseline = turn check 40 + ASR 535 + LLM first sentence 174 + "
          "TTS first sentence 2625 (sum from the old measured baseline).")
    w = max(9, *(len(k) + 1 for k in agg))
    head = f"{'mode':<{w}}{'turns':>6}{'post med':>9}{'IQR':>7}{'min':>7}{'max':>7}{'gaps/t':>7}{'gap med':>8}{'p90':>7}{'max':>7}{'gap tot':>8}{'mid/bnd':>9}{'uf':>4}{'fail':>5}"
    print(head)
    for mode, a in agg.items():
        print(f"{mode:<{w}}{a['turns']:>6}{a['post_turn_median']:>9.0f}{a['post_turn_iqr']:>7.0f}{a['post_turn_min']:>7.0f}"
              f"{a['post_turn_max']:>7.0f}{a['gaps_per_turn_median']:>7.1f}{a['gap_median_ms']:>8.0f}"
              f"{a['gap_p90_ms']:>7.0f}{a['gap_max_ms']:>7.0f}{a['gap_total_per_turn_median_ms']:>8.0f}"
              f"{a['gaps_mid']:>5}/{a['gaps_boundary']:<3}{a['underflows']:>4}{a['tts_failures']:>5}")
        print("   stage medians ms: " + "  ".join(f"{k} {v:.0f}" for k, v in a["stage_median_ms"].items())
              + f"   chunks/reply {a['chunks_per_reply_median']:.1f}")
        print(f"   capped turns {a['capped']}/{a['turns']}; non-capped only (n={a['uncapped_n']}): end-of-turn wait median "
              f"{a['uncapped_wait_median_ms']:.0f} ms, end-to-end ttfa from speech end median {a['uncapped_ttfa_median_ms']:.0f} ms, "
              f"post-turn median {a['uncapped_post_turn_median_ms']:.0f} ms (capped turns transcribe 20 s of mostly silence, so ASR is not comparable)")
    print("replies differ between runs: generate() has no seed, so sentence and chunk modes see different replies.")
    print("speech_end is the push time of the last loud block (audio ends 0-0.2 s later): wait and end-to-end ttfa carry a "
          "clip-dependent offset of at most 0.2 s, identical in both modes, so it does not bias the comparison.")
    if args.sink == "sim":
        print("sim sink omits output device latency and callback quantization (up to ~43 ms, ~21 ms average): sim ttfa is "
              "lower than device ttfa and the output stage is ~0 by construction.")
    else:
        print("mid/boundary gap attribution is approximate on the device sink.")
    print("order: ABBA (mode order reversed on odd repeats); both modes warmed up with a throwaway run before timing"
          + (" (fake: no warm-up run)." if args.fake else "."))
    flagged = {m: sum(r["early_turn_end"] or r["truncated"] for r in rs) for m, rs in rows.items()}
    early = sum(r["early_turn_end"] for rs in rows.values() for r in rs)
    trunc = sum(r["truncated"] for rs in rows.values() for r in rs)
    print(f"early-turn-end guard: {early} rows with negative wait, {trunc} rows with truncated transcript "
          f"(flagged, kept in the JSON, per mode {flagged})")
    first = {m: float(np.median([r["first_sentence_chars"] for r in rs])) for m, rs in rows.items()}
    words = {m: float(np.median([r["first_sentence_words"] for r in rs])) for m, rs in rows.items()}
    print("median first-sentence length: " + "  ".join(f"{m} {first[m]:.0f} chars / {words[m]:.0f} words" for m in rows))
    out = {"first_sentence_chars_median": first, "first_sentence_words_median": words, "flagged": flagged}
    if len(first) == 2 and min(first.values()) > 0 and max(first.values()) > 1.2 * min(first.values()):
        print("WARNING: median first-sentence lengths differ by more than 20% between modes; "
              "the comparison is confounded by reply length.")
    if "sentence" in rows and "chunk" in rows:
        diffs = paired_diffs(rows["sentence"] + rows["chunk"])
        if diffs:
            lo, hi = bootstrap_median_ci(diffs)
            med = float(np.median(diffs))
            out["paired_post_turn_chunk_minus_sentence_ms"] = {"median": med, "ci95": [lo, hi], "n": len(diffs)}
            print(f"paired POST-TURN latency (post_turn_ms) chunk - sentence per (clip, repeat): median {med:.0f} ms, 95% CI [{lo:.0f}, {hi:.0f}] "
                  f"(n={len(diffs)}, bootstrap 1000 resamples); unpaired medians: sentence "
                  f"{agg['sentence']['post_turn_median']:.0f} ms, chunk {agg['chunk']['post_turn_median']:.0f} ms")
    if args.pools == "both":
        for name in PAIRED_METRICS:
            diffs = paired_pools_diffs(rows[f"{args.mode}/shared"] + rows[f"{args.mode}/separate"], name)
            if diffs:
                lo, hi = bootstrap_median_ci(diffs)
                med = float(np.median(diffs))
                out.setdefault("paired_pools_shared_minus_separate", {})[name] = {"median": med, "ci95": [lo, hi], "n": len(diffs)}
                print(f"paired {name} shared - separate per (clip, repeat): median {med:+.0f} ms, 95% CI [{lo:.0f}, {hi:.0f}] "
                      f"(n={len(diffs)}, bootstrap 1000 resamples)" + (" -> within noise" if lo <= 0 <= hi else ""))
        print("pools experiment: no DoD, result is the paired shared-minus-separate difference")
        return out
    if args.early_asr == "both":
        for name in EARLY_METRICS:
            diffs = paired_early_diffs(rows[f"{args.mode}/early-on"] + rows[f"{args.mode}/early-off"], name)
            if diffs:
                lo, hi = bootstrap_median_ci(diffs)
                med = float(np.median(diffs))
                out.setdefault("paired_early_on_minus_off", {})[name] = {"median": med, "ci95": [lo, hi], "n": len(diffs)}
                print(f"paired {name} early-on - early-off per (clip, repeat): median {med:+.0f} ms, 95% CI [{lo:.0f}, {hi:.0f}] "
                      f"(n={len(diffs)}, bootstrap 1000 resamples)" + (" -> within noise" if lo <= 0 <= hi else ""))
        n_pairs, differ = text_differs(rows[f"{args.mode}/early-on"] + rows[f"{args.mode}/early-off"])
        out["early_text_differs"] = {"fraction": len(differ) / max(n_pairs, 1), "n": n_pairs}
        print(f"transcripts differing between early-on and early-off: {len(differ)}/{n_pairs} paired turns")
        if args.show_text:
            for t, rep, on, off in differ:
                print(f"  clip {t} rep {rep}: on={on!r} off={off!r}")
        on_rows = rows[f"{args.mode}/early-on"]
        print("reuse: " + ", ".join(f"{k} {sum(r[k] for r in on_rows)}" for k in ("spec_hits", "spec_misses", "spec_skipped")))
        print("headline is ttfa_ms (from speech end, capped turns excluded); wait_ms shows whether speculative Whisper delays "
              "TurnEnd itself; post_turn_ms and asr_stage_ms are secondary.")
        print("early-asr experiment: no DoD, result is the paired on-minus-off difference")
        return out
    fit = fixed_overhead()
    targets = ttfa_targets(fit)
    if fit is None:
        print(f"{FIT_PATH.name} missing: fixed overhead unknown, showing both post-turn thresholds {targets}")
    else:
        print(f"fitted fixed overhead o = {fit[0]:.3f} s (95% CI {fit[1][0]:.3f}-{fit[1][1]:.3f}) "
              f"{'>' if fit[0] > OVERHEAD_SPLIT_S else '<='} {OVERHEAD_SPLIT_S} s -> chunk post-turn target <= {targets[0]} ms (provisional; "
              f"plan target {targets[0] + MODELLED_WAIT_MS} ms from speech end minus the modelled {MODELLED_WAIT_MS / 1000:.1f} s wait)"
              + ("  [fit is from real runs; fake numbers are not comparable]" if args.fake else ""))
    print("DoD checks (provisional" + (", fake data" if args.fake else "") + "):")
    print("\n".join(dod_lines(agg, targets)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="end-to-end time to first audio and gaps, on recorded clips")
    parser.add_argument("--mode", choices=["sentence", "chunk", "both"], default="both")
    parser.add_argument("--pools", choices=["separate", "shared", "both"], default="separate",
                        help="shared: llm and tts run on one single-worker executor")
    parser.add_argument("--early-asr", choices=["on", "off", "both"], default="off",
                        help="on: transcribe at a 0.4 s pause so TurnEnd can reuse it")
    parser.add_argument("--sink", choices=["sim", "device"], default="sim")
    parser.add_argument("--target-chars", type=int, default=80)
    parser.add_argument("--min-words", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--clips", nargs="+", default=DEFAULT_CLIPS)
    parser.add_argument("--voice", default="pritam", help="profile name under resona_base/profiles/")
    parser.add_argument("--fake", action="store_true", help="no models, no audio device: sleep-based stand-ins")
    parser.add_argument("--show-text", action="store_true", help="print the transcript heard for each clip (never written to the JSON)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.fake and args.sink != "sim":
        parser.error("--fake works with --sink sim only")
    if args.pools == "both" and args.mode == "both":
        parser.error("--pools both needs a single --mode (sentence or chunk); --mode both with --pools both is not supported")

    if args.early_asr == "both" and (args.mode == "both" or args.pools == "both"):
        parser.error("--early-asr both needs a single --mode and --pools (not both)")

    if args.fake:
        fns, profile, clips = fake_fns(), None, fake_clips()
    else:
        from resona_base import VoiceProfile

        fns, profile, clips = real_fns(), VoiceProfile.load(PROFILES_DIR / f"{args.voice}.pt"), load_clips(args.clips)
    call_fns = fns if args.fake else {}
    modes = ["sentence", "chunk"] if args.mode == "both" else [args.mode]
    kinds = ["separate", "shared"] if args.pools == "both" else [args.pools]
    pools = {k: make_pools(k) for k in kinds}
    earlies = [False, True] if args.early_asr == "both" else [args.early_asr == "on"]
    configs = [(m, k, e) for m in modes for k in kinds for e in earlies]

    def key(cfg):
        if args.pools == "both":
            return f"{cfg[0]}/{cfg[1]}"
        return f"{cfg[0]}/early-{'on' if cfg[2] else 'off'}" if args.early_asr == "both" else cfg[0]

    warmup(fns, profile)
    if not args.fake:
        for mode, kind, early in configs:
            asyncio.run(run_once(mode, clips[:1], pools[kind], {}, profile, args, early))
    rows: dict[str, list[dict]] = {key(c): [] for c in configs}
    for rep in range(args.repeats):
        for mode, kind, early in mode_order(configs, rep):
            new = asyncio.run(run_once(mode, clips, pools[kind], call_fns, profile, args, early))
            rows[key((mode, kind, early))] += [{**r, "rep": rep, "pools": kind, "early": early} for r in new]
            print(f"\rrepeat {rep + 1}/{args.repeats} {key((mode, kind, early))}", end="", flush=True)
    flag_truncated([r for rs in rows.values() for r in rs])
    agg = {m: aggregate(r) for m, r in rows.items()}
    extra = report(agg, rows, args)
    if args.show_text:
        for r in next(iter(rows.values()))[: len(clips)]:
            print(f"clip {r['turn']} heard: {r['heard']}")
    for rs in rows.values():
        for r in rs:
            del r["heard"]

    suffix = "" if args.pools == "separate" else f"_pools-{args.pools}"
    suffix += "" if args.early_asr == "off" else f"_early-{args.early_asr}"
    default = f"{'fake_' if args.fake else ''}run_l1_{args.mode}_{args.sink}{suffix}.json"
    out = args.out or RESULTS_DIR / default
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "aggregate": agg, "comparison": extra, "turns": rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
