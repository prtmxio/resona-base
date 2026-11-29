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
    args = argparse.Namespace(fake=True, false_trigger=True, trials=None, replies=replies)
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
