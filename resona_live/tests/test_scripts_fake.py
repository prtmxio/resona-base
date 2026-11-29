import argparse
import asyncio
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def run_fake(script, tmp_path, *extra, env=None, stdout=False):
    out = tmp_path / "out.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / script), "--fake", "--out", str(out), *extra],
        capture_output=True, text=True, timeout=60, env={**os.environ, **(env or {})},
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out.read_text())
    return (data, proc.stdout) if stdout else data


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bench_contention_fake(tmp_path):
    data = run_fake("bench_contention.py", tmp_path)
    assert isinstance(data["verdict"], str) and data["verdict"]
    assert data["summary"]["A"]["n"] > 0 and data["summary"]["B"]["n"] > 0
    assert data["summary"]["B"]["llm_sentences_per_call"] > 0


def test_run_l1_fake(tmp_path):
    data = run_fake("run_l1.py", tmp_path, "--repeats", "1", "--target-chars", "30")
    assert set(data["aggregate"]) == {"sentence", "chunk"}
    for mode, turns in data["turns"].items():
        assert turns and all(t["post_turn_ms"] is not None and t["ttfa_ms"] is not None and t["stages_ms"] for t in turns)
        assert all("gaps_ms" in t and "gap_kinds" in t for t in turns)
    assert data["aggregate"]["chunk"]["chunks_per_reply_median"] > data["aggregate"]["sentence"]["chunks_per_reply_median"]
    assert not any(t["capped"] for turns in data["turns"].values() for t in turns)
    assert any(t["gaps_ms"] for turns in data["turns"].values() for t in turns)


def test_run_l1_fake_early_asr_both(tmp_path):
    data = run_fake("run_l1.py", tmp_path, "--mode", "chunk", "--early-asr", "both", "--repeats", "2")
    assert set(data["aggregate"]) == {"chunk/early-on", "chunk/early-off"}
    assert data["args"]["early_asr"] == "both"
    assert set(data["comparison"]["paired_early_on_minus_off"]) == {"ttfa_ms", "wait_ms", "post_turn_ms", "asr_stage_ms"}
    assert sum(t["spec_hits"] for t in data["turns"]["chunk/early-on"]) > 0
    assert sum(t["spec_hits"] + t["spec_misses"] + t["spec_skipped"] for t in data["turns"]["chunk/early-off"]) == 0
    assert data["comparison"]["early_text_differs"]["n"] > 0


def test_run_l1_fake_early_asr_both_rejects_mode_both():
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_l1.py"), "--fake", "--early-asr", "both"], capture_output=True, text=True
    )
    assert proc.returncode != 0


def test_run_l1_fake_rejects_device(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_l1.py"), "--fake", "--sink", "device"], capture_output=True, text=True
    )
    assert proc.returncode != 0


def test_bench_contention_dead_llm_is_invalid(tmp_path):
    data, out = run_fake("bench_contention.py", tmp_path, env={"FAKE_LLM_DIES": "1"}, stdout=True)
    assert data["verdict"].startswith("invalid")
    assert "within noise" not in data["verdict"]
    assert data["summary"]["B"]["invalid"] == 12
    assert "WARNING" in out and "FAKE" in out


def test_bench_contention_slower_b(tmp_path):
    data = run_fake("bench_contention.py", tmp_path, env={"FAKE_B_SLOW": "1"})
    assert data["verdict"].startswith("B slower by")


def test_sentence_starts_skips_empty_sentence():
    m = load_script("run_l1")
    assert m.sentence_starts(["a b", "c", "d"], ["a b", "", "c", "d"]) == {0, 1, 2}
    assert m.sentence_starts(["a", "b"], ["", "a", "b"]) == {0, 1}


def test_turn_row_flags_negative_wait():
    m = load_script("run_l1")
    ev = [(1.0, "speech_end", 0, None), (0.9, "turn_end", 0, None), (1.1, "transcript", 0, "hi there"),
          (1.2, "llm_text", 0, "x"), (1.3, "tts_audio", 0, 5), (1.0, "sentence", 0, "Hello world."),
          (1.0, "render", 0, ("Hello world.", True))]
    row = m.turn_row("sentence", 0, ev, {"first_audio": 1.4, "gaps_ms": [], "n_gaps": 0, "underflows": 0})
    assert row["early_turn_end"] and row["stages_ms"]["wait"] < 0
    assert row["first_sentence_chars"] == 12 and row["first_sentence_words"] == 2 and row["n_sentences"] == 1


def test_ttfa_target_selection():
    m = load_script("run_l1")
    assert m.ttfa_targets((0.557, [0.3, 0.7])) == [2700]
    assert m.ttfa_targets((0.3, [0.2, 0.4])) == [2400]
    assert m.ttfa_targets(None) == [2400, 2700]


def test_paired_diffs_and_order():
    m = load_script("run_l1")
    rows = [{"mode": "sentence", "turn": 0, "rep": 0, "post_turn_ms": 3000.0}, {"mode": "chunk", "turn": 0, "rep": 0, "post_turn_ms": 2000.0},
            {"mode": "sentence", "turn": 0, "rep": 1, "post_turn_ms": 3100.0}, {"mode": "chunk", "turn": 0, "rep": 1, "post_turn_ms": 2300.0},
            {"mode": "sentence", "turn": 1, "rep": 0, "post_turn_ms": 3000.0}]
    assert m.paired_diffs(rows) == [-1000.0, -800.0]
    assert m.bootstrap_median_ci([-1000.0, -800.0]) == m.bootstrap_median_ci([-1000.0, -800.0])
    assert m.mode_order(["sentence", "chunk"], 0) == ["sentence", "chunk"]
    assert m.mode_order(["sentence", "chunk"], 1) == ["chunk", "sentence"]


def test_turn_row_post_turn_and_capped():
    m = load_script("run_l1")
    reply = {"first_audio": 6.0, "gaps_ms": [], "n_gaps": 0, "underflows": 0}

    def ev(t_turn, samples):
        return [(1.0, "speech_end", 0, None), (t_turn, "turn_end", 0, samples), (t_turn + 0.1, "transcript", 0, "hi"),
                (t_turn + 0.2, "llm_text", 0, "x"), (t_turn + 0.3, "tts_audio", 0, 5)]

    row = m.turn_row("chunk", 0, ev(5.0, 3 * 16000), reply)
    assert not row["capped"] and row["post_turn_ms"] == 1000.0 and row["wait_ms"] == 4000.0 and row["ttfa_ms"] == 5000.0
    assert m.turn_row("chunk", 0, ev(5.0, 20 * 16000), reply)["capped"]
    assert m.turn_row("chunk", 0, ev(21.0, None), {**reply, "first_audio": 22.0})["capped"]


def test_aggregate_excludes_capped_from_wait_and_ttfa():
    m = load_script("run_l1")

    def row(capped, wait, post):
        stages = {"wait": wait, "asr": 1.0, "llm": 2.0, "tts": 3.0, "output": 4.0}
        return {"capped": capped, "wait_ms": wait, "post_turn_ms": post, "ttfa_ms": wait + post, "stages_ms": stages,
                "n_chunks": 1, "n_gaps": 0, "gaps_ms": [], "gap_kinds": [], "underflows": 0, "tts_failures": 0}

    agg = m.aggregate([row(False, 1000.0, 3000.0), row(False, 2000.0, 4000.0), row(True, 20000.0, 5000.0)])
    assert agg["capped"] == 1 and agg["uncapped_n"] == 2
    assert agg["post_turn_median"] == 4000.0 and agg["post_turn_min"] == 3000.0 and agg["post_turn_max"] == 5000.0
    assert agg["uncapped_wait_median_ms"] == 1500.0 and agg["uncapped_ttfa_median_ms"] == 5000.0
    assert agg["uncapped_post_turn_median_ms"] == 3500.0
    assert "wait" not in agg["stage_median_ms"]


def test_aggregate_all_capped_does_not_raise():
    m = load_script("run_l1")
    stages = {"wait": 1.0, "asr": 1.0, "llm": 2.0, "tts": 3.0, "output": 4.0}
    capped = {"capped": True, "wait_ms": 20000.0, "post_turn_ms": 5000.0, "ttfa_ms": 25000.0, "stages_ms": stages,
              "n_chunks": 1, "n_gaps": 0, "gaps_ms": [], "gap_kinds": [], "underflows": 0, "tts_failures": 0}
    agg = m.aggregate([capped, dict(capped)])
    assert agg["uncapped_n"] == 0 and agg["capped"] == 2
    assert np.isnan(agg["uncapped_wait_median_ms"]) and np.isnan(agg["uncapped_post_turn_median_ms"])


def test_paired_pools_diffs():
    m = load_script("run_l1")

    def row(pools, turn, rep, post, tts, gaps):
        return {"pools": pools, "turn": turn, "rep": rep, "post_turn_ms": post, "stages_ms": {"tts": tts}, "gaps_ms": gaps}

    rows = [row("separate", 0, 0, 3000.0, 2000.0, [100.0]), row("shared", 0, 0, 2500.0, 1800.0, [150.0, 50.0]),
            row("separate", 0, 1, 3200.0, 2100.0, []), row("shared", 0, 1, 3300.0, 2200.0, []),
            row("separate", 1, 0, 3000.0, 2000.0, []), row("shared", 1, 0, None, None, [])]
    assert m.paired_pools_diffs(rows, "post_turn_ms") == [-500.0, 100.0]
    assert m.paired_pools_diffs(rows, "tts_stage_ms") == [-200.0, 100.0]
    assert m.paired_pools_diffs(rows, "gap_total_ms") == [100.0, 0.0, 0.0]


def test_run_l1_fake_pools_both(tmp_path):
    data, out = run_fake("run_l1.py", tmp_path, "--mode", "sentence", "--pools", "both", "--repeats", "2", stdout=True)
    assert set(data["turns"]) == {"sentence/separate", "sentence/shared"}
    for key, turns in data["turns"].items():
        assert turns and all(t["pools"] == key.split("/")[1] and "heard" not in t for t in turns)
    assert set(data["comparison"]["paired_pools_shared_minus_separate"]) == {"post_turn_ms", "tts_stage_ms", "gap_total_ms"}
    assert "pools experiment: no DoD" in out and "DoD checks" not in out


def test_run_l1_rejects_mode_both_with_pools_both():
    proc = subprocess.run([sys.executable, str(SCRIPTS / "run_l1.py"), "--fake", "--pools", "both", "--mode", "both"],
                          capture_output=True, text=True)
    assert proc.returncode != 0 and "--pools both" in proc.stderr


def test_run_l2_fake_all_clean(tmp_path):
    data = run_fake("run_l2.py", tmp_path, "--trials", "6")
    assert data["summary"]["clean"] == data["summary"]["n"] == 6 and not data["summary"]["failures"]
    assert all("transcript" not in t for t in data["trials"])


def test_run_l2_fake_false_trigger_quiet(tmp_path):
    data = run_fake("run_l2.py", tmp_path, "--false-trigger", "--replies", "1")
    assert data["interrupts"] == 0 and data["pass"] and data["all_replies_ended"] and data["floor_frames"] > 0
    assert data["floor_trace_max_per_100ms"] and not data["stopped_early"]


def test_run_l2_fake_false_trigger_burst_resets_and_stops_early(tmp_path):
    start = time.perf_counter()
    data, out = run_fake("run_l2.py", tmp_path, "--false-trigger", "--replies", "8", stdout=True)
    assert time.perf_counter() - start < 30
    rows = data["rows"]
    assert [r["false_trigger"] for r in rows] == [False, True, False, True, False, True]
    assert data["stopped_early"] and data["replies_run"] == 6 < data["replies"] and "stopped early" in out
    assert data["interrupts"] == 3 and not data["pass"] and not data["all_replies_ended"]
    assert all(r["ended"] for r in rows if not r["false_trigger"]) and all(r["history_ok"] for r in rows)
    for r in rows:
        assert [bool(r["fires"])] == [r["false_trigger"]]
        for f in r["fires"]:
            assert len(f["pre_rms"]) == 40 and f["pre_max"] >= 0.3 and f["playing"] and f["queue_len"] == 1
            assert f["since_first_audio_s"] > 0 and f["onset_to_fire_ms"] > 0 and f["sentences_generated"] >= 1
    assert data["floor_trace_max_per_100ms"] and "transcript" not in json.dumps(data) and "wait a second" not in out


def load_l2(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return load_script("run_l2")


def run_false_trigger_inproc(m, replies, cue):
    args = argparse.Namespace(fake=True, false_trigger=True, trials=None, auto_trials=None, replies=replies)
    result, start = {}, time.perf_counter()
    asyncio.run(m.run_fake(args, random.Random(0), result, cue))
    return result, time.perf_counter() - start


def test_run_l2_fake_false_trigger_tail_fire(monkeypatch):
    m = load_l2(monkeypatch)

    async def tail_burst(rig, i):
        rig.knobs["piece"] = 0.3
        if i == 1:
            turn = rig.mic.turn
            await rig.until(lambda: turn in rig.reply_ends, 20)
            await m.feed(rig, [m.LOUD] * 12 + [m.QUIET] * 40)

    result, elapsed = run_false_trigger_inproc(m, 3, tail_burst)
    rows = result["rows"]
    assert elapsed < 30 and [r["false_trigger"] for r in rows] == [False, True, False]
    assert not rows[1]["ended"] and rows[2]["ended"] and all(r["history_ok"] for r in rows)
    assert len(result["fires"]) == 1 and result["interrupts"] == 1 and not result["pass"]
    fire = result["fires"][0]
    assert fire["playing"] and fire["since_first_audio_s"] > 0.3 and 10 <= len(fire["pre_rms"]) <= 40


def test_run_l2_fake_false_trigger_settle_fire(monkeypatch):
    m = load_l2(monkeypatch)

    def burst(n_loud):
        async def cue(rig, i):
            if i == 1:
                await m.feed(rig, [m.LOUD] * n_loud + [m.QUIET] * 40)

        return cue

    result, elapsed = run_false_trigger_inproc(m, 3, burst(24))
    rows = result["rows"]
    assert elapsed < 30 and len(result["fires"]) == 2 and not result["unsettled"] and len(rows) == 3
    assert rows[1]["interrupts"] == 2 and rows[2]["ended"] and all(r["history_ok"] for r in rows)

    result, elapsed = run_false_trigger_inproc(m, 3, burst(80))
    assert elapsed < 30 and result["unsettled"] and result["stopped_early"] and len(result["rows"]) == 2
    assert result["rows"][-1]["unsettled"] and len(result["fires"]) >= 4


def test_longest_run_rule(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    run_l2 = load_script("run_l2")

    def levels(*parts):
        return [0.05 if loud else 0.0 for loud, n in parts for _ in range(n)]

    assert run_l2.longest_run(levels((1, 12))) == 12 >= run_l2.MIN_FRAMES
    assert run_l2.longest_run(levels((1, 9))) == 9 < run_l2.MIN_FRAMES
    assert run_l2.longest_run(levels((1, 5), (0, 2), (1, 5))) >= run_l2.MIN_FRAMES
    assert run_l2.longest_run(levels((1, 5), (0, 3), (1, 5))) < run_l2.MIN_FRAMES
    assert run_l2.longest_run(levels((1, 12)), 0.04) >= run_l2.MIN_FRAMES
    assert run_l2.longest_run(levels((1, 12)), 0.06) == 0


def test_run_l2_fake_auto_trials(tmp_path):
    data, out = run_fake("run_l2.py", tmp_path, "--auto-trials", "6", stdout=True)
    summary, rows = data["summary"], data["trials"]
    assert summary["clean"] == summary["n"] == 6 - summary["late"] and not summary["failures"] and not summary["unsettled"]
    assert "late" in summary and set(summary["by_kind"]) == {"think", "early", "mid", "boundary", "last", "drain"}
    assert all(v["n"] + v["late"] == 1 for v in summary["by_kind"].values())
    assert all(r["clip"].startswith("fake_") and "late" in r for r in rows)
    assert summary["live_mic_estimate"]["input_latency_ms"] == 25 and summary["live_mic_estimate"]["frame_ms"] == 25
    assert "EXCLUDES mic ADC" in out and "LOWER-BOUND" in out
    assert summary["relisten"]["ok"] == summary["relisten"]["n"] and summary["pass"] and not summary["deadline"]
    assert "transcript" not in json.dumps(data) and "wait a second" not in json.dumps(data)


def test_run_l2_auto_trials_flags(tmp_path):
    proc = subprocess.run([sys.executable, str(SCRIPTS / "run_l2.py"), "--fake", "--auto-trials", "2", "--trials", "2"],
                          capture_output=True, text=True)
    assert proc.returncode != 0 and "choose exactly one" in proc.stderr


def test_speech_frames_starts_at_speech(monkeypatch):
    m = load_l2(monkeypatch)
    hop = m.FRAME
    clip = np.concatenate([np.zeros(5 * hop), 0.3 * np.ones(30 * hop), np.zeros(10 * hop)]).astype(np.float32)
    frames = m.speech_frames(clip, 0.5, 0.25)
    assert len(frames) == 20 + 10 and all(f.shape == (hop,) for f in frames)
    assert all(m.rms(f) >= m.SPEECH_RMS for f in frames[:20]) and not any(f.any() for f in frames[20:])
    blip = np.concatenate([np.zeros(3 * hop), 0.3 * np.ones(2 * hop), np.zeros(30 * hop)]).astype(np.float32)
    with pytest.raises(ValueError):
        m.speech_frames(blip, 0.5, 0.25)


def test_speech_frames_real_clips(monkeypatch):
    m = load_l2(monkeypatch)
    run_l1 = load_script("run_l1")
    names = [n for n in run_l1.DEFAULT_CLIPS if (run_l1.REFS_DIR / f"{n}.wav").exists()]
    if not names:
        pytest.skip("local reference clips missing")
    usable = m.usable_clips(names, run_l1.load_clips(names), m.AUTO_TIMING)
    assert usable
    for name, frames in usable:
        assert m.longest_run([m.rms(f) for f in frames]) >= m.MIN_FRAMES and len(frames) <= 120 + 80


def test_remaining_audio_and_injection_timing(monkeypatch):
    m = load_l2(monkeypatch)
    gate = asyncio.Event()
    spk = m.Speaker(gate)
    assert m.remaining_s(spk) == 0
    spk.queue.extend([[np.zeros(24000, np.float32), 6000], [None, (1, 1)], [np.zeros(12000, np.float32), 0]])
    assert m.remaining_s(spk) == (18000 + 12000) / m.TTS_SR
    sim = m.SimSpeaker(gate, clock=lambda: 10.0)
    assert m.remaining_s(sim) == 0
    sim._play_end = 10.7
    assert abs(m.remaining_s(sim) - 0.7) < 1e-9
    sim._play_end = 9.0
    assert m.remaining_s(sim) == 0
    sim._markers = [(9.0, (1, 1)), (10.5, (1, 2))]
    assert m.heard_now(sim) == 1
    spk._heard = 2
    assert m.heard_now(spk) == 2
    assert not m.injection_ready("drain", False, 0.3, 0.45) and not m.injection_ready("last", False, 5.0, 0.45)
    assert m.injection_ready("last", True, 5.0, 0.45)
    assert not m.injection_ready("drain", True, 0.6, 0.45) and m.injection_ready("drain", True, 0.45, 0.45)


def run_auto_inproc(m, n, seed=7):
    args = argparse.Namespace(fake=True, false_trigger=False, trials=None, auto_trials=n)
    result = {}
    asyncio.run(m.run_fake(args, random.Random(seed), result))
    return result


def test_is_late_needs_evidence_for_any_kind(monkeypatch):
    m = load_l2(monkeypatch)
    assert m.is_late(True, None, True) and m.is_late(False, None, True) and m.is_late(False, 1.0, True)
    assert not m.is_late(True, None, False) and not m.is_late(False, None, False) and not m.is_late(True, 1.0, True)


def test_speech_frames_ends_at_natural_pause(monkeypatch):
    m = load_l2(monkeypatch)
    hop = m.FRAME
    clip = np.concatenate([np.zeros(3 * hop), 0.3 * np.ones(30 * hop), np.zeros(15 * hop), 0.3 * np.ones(20 * hop)]).astype(np.float32)
    frames = m.speech_frames(clip, 0.5, 0.25, 2.0)
    assert len(frames) == 30 + 10 and all(m.rms(f) >= m.SPEECH_RMS for f in frames[:30])
    assert len(m.speech_frames(clip, 0.5, 0.25)) == 20 + 10


def test_run_l2_auto_never_cut_is_fail_not_late(monkeypatch):
    m = load_l2(monkeypatch)
    monkeypatch.setattr(m.SimSpeaker, "cut_dac", property(lambda self: None, lambda self, v: None), raising=False)
    summary = run_auto_inproc(m, 6)["summary"]
    assert summary["late"] == 0 and not summary["pass"] and "yield failures" in summary["problems"]
    assert summary["clean"] == 1 and summary["n"] == 6
    assert [k for _, k, reasons in summary["failures"] if reasons != ["no cut recorded"]] == []


def test_run_l2_auto_drain_with_evidence_is_late(monkeypatch):
    m = load_l2(monkeypatch)
    monkeypatch.setitem(m.FAKE_AUTO_TIMING, "drain", 0.0)
    result = run_auto_inproc(m, 6)
    rows, summary = result["trials"], result["summary"]
    late = [r["kind"] for r in rows if r["late"]]
    assert late == ["drain"] and summary["late"] == 1 and summary["by_kind"]["drain"]["late"] == 1
    assert summary["clean"] == summary["n"] == 5 and summary["pass"]


def test_run_l2_auto_relisten_failure_keeps_yield_clean(monkeypatch):
    m = load_l2(monkeypatch)
    orig = m.fake_fns
    monkeypatch.setattr(m, "fake_fns", lambda knobs: {**orig(knobs), "asr": lambda audio, sr, lang: ""})
    monkeypatch.setattr(m, "NEW_CALL_TIMEOUT_S", 1.0)
    summary = run_auto_inproc(m, 3)["summary"]
    assert summary["clean"] == summary["n"] == 3 and summary["pass"]
    assert summary["relisten"]["ok"] == 0 and summary["relisten"]["n"] == 3
    assert all("no new generate call" in r[2][0] for r in summary["relisten"]["failures"])


def test_run_l2_auto_deadline_stops_with_partial_results(monkeypatch):
    m = load_l2(monkeypatch)
    monkeypatch.setattr(m, "AUTO_DEADLINE_S", 3)
    start = time.perf_counter()
    result = run_auto_inproc(m, 12)
    summary = result["summary"]
    assert time.perf_counter() - start < 15 and 0 < len(result["trials"]) < 12
    assert summary["deadline"] and not summary["pass"] and "deadline hit, run incomplete" in summary["problems"]


def test_run_l2_auto_trial_timeout_is_a_failure(monkeypatch):
    m = load_l2(monkeypatch)
    monkeypatch.setattr(m, "TRIAL_TIMEOUT_S", 0.5)
    result = run_auto_inproc(m, 2)
    assert len(result["trials"]) == 2 and not result["summary"]["unsettled"]
    assert all(r["reasons"] == ["trial exceeded 0.5 s"] and not r["clean"] for r in result["trials"])


def test_run_l2_auto_no_first_audio_is_a_failure(monkeypatch):
    m = load_l2(monkeypatch)
    orig = m.fake_fns

    def silent(knobs):
        def synth(text, profile, language="en-us"):
            return iter(())

        return {**orig(knobs), "tts": synth}

    monkeypatch.setattr(m, "fake_fns", silent)
    monkeypatch.setattr(m, "FIRST_AUDIO_TIMEOUT_S", 0.3)
    result = run_auto_inproc(m, 3)
    rows = [r for r in result["trials"] if r["kind"] != "think"]
    assert rows and all(r["reasons"] == ["no first audio within 0.3 s"] and not r["clean"] for r in rows)


def slow_stale_llm(monkeypatch, m, close_s):
    orig = m.fake_fns

    def patched(knobs):
        base = orig(knobs)
        gen_fn = base["llm"]

        def llm(messages):
            try:
                yield from gen_fn(messages)
            except GeneratorExit:
                time.sleep(close_s)
                raise

        return {**base, "llm": llm}

    monkeypatch.setattr(m, "fake_fns", patched)


def test_run_l2_auto_waits_for_slow_stale_generate(monkeypatch):
    m = load_l2(monkeypatch)
    slow_stale_llm(monkeypatch, m, 1.5)
    result = run_auto_inproc(m, 6)
    summary = result["summary"]
    assert summary["clean"] == summary["n"] == 6 - summary["late"] and summary["pass"] and not summary["failures"]


def test_run_l2_auto_stuck_generate_fails_trial_with_reason(monkeypatch):
    m = load_l2(monkeypatch)
    slow_stale_llm(monkeypatch, m, 3.0)
    monkeypatch.setattr(m, "WORKERS_IDLE_TIMEOUT_S", 0.5)
    result = run_auto_inproc(m, 3)
    reasons = [r["reasons"] for r in result["trials"] if not r["clean"]]
    assert ["previous reply still running after 0.5 s"] in reasons and not result["summary"]["pass"]


def test_run_l2_auto_live_estimate_must_also_pass(monkeypatch):
    m = load_l2(monkeypatch)
    monkeypatch.setattr(m, "INPUT_LATENCY_MS", 400)
    summary = run_auto_inproc(m, 2)["summary"]
    assert summary["stop_pass"] and not summary["live_mic_estimate"]["stop_pass"] and not summary["pass"]
    assert any("live-mic lower-bound" in p for p in summary["problems"])


def test_workers_idle_waits_for_llm_and_tts(monkeypatch):
    m = load_l2(monkeypatch)

    async def go():
        knobs = {"think": 0.0}
        rig = m.Rig(m.fake_fns(knobs), None, True, knobs=knobs)
        rig.llm_inflight = 1
        asyncio.get_running_loop().call_later(0.3, lambda: setattr(rig, "llm_inflight", 0))
        assert not await rig.workers_idle(0.1)
        assert await rig.workers_idle(1.0)
        rig.tts.pool.submit(time.sleep, 0.5)
        assert not await rig.workers_idle(0.1)
        assert await rig.workers_idle(2.0)

    asyncio.run(go())


def test_run_l2_auto_judge_error_fails_one_trial_and_continues(monkeypatch):
    m = load_l2(monkeypatch)
    orig, calls = m.judge_auto, []

    async def flaky(*a, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("secret story text")
        return await orig(*a, **kw)

    monkeypatch.setattr(m, "judge_auto", flaky)
    result = run_auto_inproc(m, 3)
    rows, summary = result["trials"], result["summary"]
    assert len(rows) == 3 and rows[0]["reasons"] == ["unexpected error: ValueError"] and not rows[0]["clean"]
    assert all(r["clean"] or r["late"] for r in rows[1:]) and not summary["pass"]
    assert "secret" not in json.dumps(result)
